import copy
import os
import time
import torch
import torch.nn as nn
from torch import distributed
from torch.distributed.distributed_c10d import ReduceOp
from collections import defaultdict, deque
from datetime import timedelta
from pytorch_lightning.utilities import rank_zero_info
from util.flatten_util import flatten_sequential_data, reformat_pred_dict
from util.flatten_util import unflatten_sequential_data
from util.flatten_util import flatten_calibration
from util.flatten_util import select_calibration
from util.dump_util import dump_html, dump_dict
from util.visualize_util import visualize_pr_curve
from util.html_util import format_html_table, html_to_img_tensor
from util.struct_util import EvaluationStepOutput
from torch.quantization import DeQuantStub
from model.base_bev_net import BaseBevNet
from model.base_bev_net import process_head_inputs
from model.base_bev_net import process_eval_inputs
from model.base_bev_net import collect_recurrent_output
from model.base_bev_net import concat_reccurent_output
from model.base_bev_net import get_last_decoder_layer_output
from model.base_bev_net import get_data_for_eval
from model.base_bev_net import get_data_for_infer


class BevNet(BaseBevNet):
    def __init__(self, config, compile_model=False):
        super().__init__(config, compile_model)

        # for temporal pack infer
        if self.phase == 'pack_infer' and 'temporal' in self.model:
            self.register_buffer('last_frame_egopose', None)
            self.register_buffer('prev_h', None)
            self.register_buffer('prev_c', None)
        self.hs_dequant = DeQuantStub()
        self.hc_dequant = DeQuantStub()
        if self.phase == 'pack_infer':
            self.ego_motions = []

    def forward(self, batch):
        image = batch['image']  # {'cam_id': [b,t,c,h,w]}
        calibration = batch['adjusted_calibration']  # {'cam_id': {'intrinsic': bs,t,3x3}, 'ego_id': [bs,t]}
        ego_pose = batch['ego_pose']  # bs,ts,matrix
        label = batch['label']
        mask = batch['mask']
        valid = batch['valid']
        gt_dict = flatten_sequential_data(label)
        mask_dict = flatten_sequential_data(mask)
        valid_dict = flatten_sequential_data(valid)
        image = flatten_sequential_data(image)  # {'cam_id': [b*t,c,h,w]}
        calibration = flatten_calibration(calibration)  # [{'cam_id': {'intrinsic': 3x3}, 'ego_id': string}], len=bs*t

        # forward backbone+fpn
        multiview_feature_dict = {}
        for cam_id, image_data in image.items():
            group_name = self.camera_to_group[cam_id]
            backbone_out = self.model['backbone_' + group_name](image_data)
            neck_out = self.model['neck_' + group_name](backbone_out)
            multiview_feature_dict[cam_id] = neck_out

        # forward view transformation
        if 'view_transformation' in self.model:
            bev_feature = self.model['view_transformation'](multiview_feature_dict, calibration)  # bs*ts,c,h,w
        else:
            bev_feature = None

        # forward temporal module
        if bev_feature is not None and 'temporal' in self.model:
            bs = bev_feature.shape[0] // self.temporal_len
            bev_feature = unflatten_sequential_data(bev_feature, bs, self.temporal_len)  # bs,ts,c,h,w
            bev_feature = self.model['temporal'](bev_feature, prev_hs=None, prev_cs=None,
                                                 ego_pose=ego_pose)  # bs,ts,c,h,w
            bev_feature = flatten_sequential_data(bev_feature)  # bs*ts,c,h,w

        # forward bev_upsample module
        bev_feature = self.model['bev_upsample'](bev_feature)

        # forward head
        head_inputs_dict = {'bev_feature': bev_feature,
                            'pv_feature': multiview_feature_dict,
                            'calibration': calibration,
                            'input_size': self.input_size,
                            'batch_size': self.train_batch_size,
                            'ego_pose': ego_pose}
        process_head_inputs(batch, head_inputs_dict)

        # forward bev encoder module
        if 'bev_encoder' in self.model:
            bev_encoded_feature = self.model['bev_encoder'](bev_feature)
            head_inputs_dict.update({'bev_encoded_feature': bev_encoded_feature})

        if "radar" in batch:
            head_inputs_dict.update({"radar": flatten_sequential_data(batch["radar"])})
        if 'map_prior' in batch:
            head_inputs_dict.update({'map_prior': flatten_sequential_data(batch["map_prior"])})
        if 'map_prior_pts' in batch:
            head_inputs_dict.update({'map_prior_pts': flatten_sequential_data(batch["map_prior_pts"])})
        pred_dict = self.task.forward(head_inputs_dict, self.compile_model)
        return image, calibration, gt_dict, valid_dict, mask_dict, pred_dict

    def recurrent_forward(self, batch):
        image = batch['image']  # {'cam_id': [b,t,c,h,w]}
        calibration = batch['adjusted_calibration']  # {'cam_id': {'intrinsic': bs,t,3x3}, 'ego_id': [bs,t]}
        ego_pose = batch['ego_pose']  # bs,ts,matrix
        temporal_len = ego_pose.shape[1]

        # collecting and aggregating sequential outputs
        task_list = self.config['Task'].keys()
        recurrent_output = {task_name: defaultdict(lambda: defaultdict(list)) for task_name in task_list}
        output_dict = {task_name: defaultdict(lambda: defaultdict(dict)) for task_name in task_list}

        # initialize state
        prev_h, prev_c = None, None
        if hasattr(self, 'prev_h') and hasattr(self, 'prev_c'):
            prev_h, prev_c = self.prev_h, self.prev_c

        for t_idx in range(temporal_len):
            # forward backbone+fpn
            multiview_feature_dict = {}
            for cam_id, image_data in image.items():
                group_name = self.camera_to_group[cam_id]
                backbone_out = self.model['backbone_' + group_name](image_data[:, t_idx, ...])  # b,c,h,w
                neck_out = self.model['neck_' + group_name](backbone_out)
                multiview_feature_dict[cam_id] = neck_out

            # forward view transformation
            selected_calibration = select_calibration(calibration, t_idx)
            if 'view_transformation' in self.model:
                bev_feature = self.model['view_transformation'](multiview_feature_dict,
                                                                selected_calibration)  # bs*ts,c,h,w
            else:
                bev_feature = None

            # forward temporal module
            if bev_feature is not None and 'temporal' in self.model:
                if t_idx > 0:
                    cur_ego_pose = ego_pose[:, t_idx - 1: t_idx + 1, ...]
                elif hasattr(self, 'last_frame_egopose'):
                    if self.last_frame_egopose is not None:
                        cur_ego_pose = torch.cat([self.last_frame_egopose, ego_pose[:, :1]], dim=1)
                    else:
                        cur_ego_pose = None
                    self.last_frame_egopose = ego_pose[:, -1:]
                else:
                    cur_ego_pose = None

                prev_h, prev_c = self.model['temporal'](bev_feature, prev_h, prev_c, cur_ego_pose)
                bev_feature = prev_h

            # forward bev_upsample module
            bev_feature = self.model['bev_upsample'](bev_feature)

            # forward head
            head_inputs_dict = {'bev_feature': bev_feature,
                                'pv_feature': multiview_feature_dict,
                                'calibration': selected_calibration,
                                'input_size': self.input_size,
                                'batch_size': self.eval_batch_size,
                                'ego_pose': ego_pose[:, t_idx:t_idx + 1, ...],
                                't_idx': t_idx}
            process_head_inputs(batch, head_inputs_dict, is_recurent_forward=True)

            # forward bev encoder module
            if 'bev_encoder' in self.model:
                bev_encoded_feature = self.model['bev_encoder'](bev_feature)
                head_inputs_dict.update({'bev_encoded_feature': bev_encoded_feature})

            if "radar" in batch:
                head_inputs_dict.update({"radar": batch["radar"][:, t_idx, ...]})
            if 'map_prior' in batch:
                head_inputs_dict.update({'map_prior': batch['map_prior'][:, t_idx, ...]})
            if 'map_prior_pts' in batch:
                head_inputs_dict.update({'map_prior_pts': batch['map_prior_pts'][:, t_idx, ...]})
            current_output = self.task.forward(head_inputs_dict, compile_model=False)  # bev feature: bs,c,h,w
            collect_recurrent_output(current_output, recurrent_output)

        if hasattr(self, 'prev_h') and hasattr(self, 'prev_c'):
            self.prev_h, self.prev_c = prev_h, prev_c

        concat_reccurent_output(output_dict, recurrent_output)
        return output_dict

    def training_step(self, batch, batch_idx):
        if self.stage == "calib":
            with torch.no_grad():
                if 'map_head' in self.model:
                    self.model['map_head'].sparse_head.training = True
                if 'obstacle_head' in self.model:
                    self.model['obstacle_head'].training = True
                if 'planning_head' in self.model:
                    self.model['planning_head'].training = True
                if 'logic_head' in self.model:
                    self.model['logic_head'].training = True
                self.forward(batch)
                rank_zero_info(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())} "
                               f"current_step: {batch_idx}/{len(self.train_dataloader())}")
                return None

        batch_total_loss = 0
        opt = self.optimizers()
        opt.zero_grad()
        image, calibration, gt_dict, valid_dict, mask_dict, pred_dict = self.forward(batch)
        extra_args={'temporal_len': self.temporal_len}
        if 'navi_info' in batch:
            extra_args['navi_info'] = batch['navi_info']
        losses = self.task.loss(pred_dict, gt_dict, valid_dict, mask_dict,
                                extra_args=extra_args)
        total_loss = losses.pop("total_loss")
        self.manual_backward(total_loss)
        batch_total_loss += total_loss
        if self.should_log(self.config['Train']['log_every_step']):
            metadata = batch['metadata']  # [{frame_metadata:[]},{frame_metadata:[]},{frame_metadata:[]}]
            self.logger.experiment.add_scalar("training_total_loss", total_loss,
                                              self.global_step)
            for loss_name, loss_value in losses.items():
                self.logger.experiment.add_scalar("training_{0}".format(loss_name), loss_value,
                                                  self.global_step)
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    self.logger.experiment.add_histogram(f'{name}/weights', param.data, self.global_step)
                    self.logger.experiment.add_histogram(f'{name}/grads', param.grad, self.global_step)
            eval_pred_dict, eval_gt_dict, eval_valid_dict, eval_mask_dict = get_data_for_eval(pred_dict, gt_dict,
                                                                                              valid_dict,
                                                                                              mask_dict)
            extra_args = {}
            process_eval_inputs(batch, extra_args)
            self.log_visualization(image, eval_pred_dict, eval_gt_dict, eval_valid_dict, eval_mask_dict, metadata,
                                   calibration, extra_args)
        self.clip_gradients(opt, gradient_clip_val=self.config['Train']['gradient_clip_val'],
                            gradient_clip_algorithm=self.config['Train']['gradient_clip_algorithm'])
        opt.step()
        # single scheduler
        sch = self.lr_schedulers()
        sch.step()
        cur_lr = sch.get_last_lr()
        max_epoch = self.config['Train']['max_epoch']
        epoch_info = f"{self.current_epoch}/{max_epoch}"
        step_info = f"{self.global_step}/{self.total_steps}"
        lr_info = f"lr:{round(cur_lr[0], 8)}, "
        for idx, name in enumerate(self.config['Train']['lr_ratio'].keys()):
            lr_info += f"{name}_lr:{round(cur_lr[idx + 1], 8)}, "
        # time statistics
        self.time_records.append(time.time())
        if 'print_every_step' in self.config['Train'] and self.should_log(self.config['Train']['print_every_step']):
            start_time = self.time_records[0]
            current_time = self.time_records[-1]
            elapsed_time = current_time - start_time
            avg_time_per_step = elapsed_time / (len(self.time_records) - 1)
            elapsed_timedelta = timedelta(seconds=elapsed_time)
            elapsed_days, elapsed_seconds = (
                elapsed_timedelta.days,
                elapsed_timedelta.seconds,
            )
            elapsed_hours = elapsed_seconds // 3600
            elapsed_minutes = (elapsed_seconds % 3600) // 60

            remaining_time = (self.total_steps - self.global_step) * avg_time_per_step
            remaining_timedelta = timedelta(seconds=remaining_time)
            remaining_days, remaining_seconds = (
                remaining_timedelta.days,
                remaining_timedelta.seconds,
            )
            remaining_hours = remaining_seconds // 3600
            remaining_minutes = (remaining_seconds % 3600) // 60
            # print
            msg_info = (
                f"[train] current_epoch:{epoch_info}, "
                f"current_step:{step_info}, "
                f"total_loss:{round(batch_total_loss.item(), 3)}, "
                f"{lr_info}"
                f"avg_time:{avg_time_per_step:.2f}s/step, "
                f"elapsed_time:{elapsed_days}d{elapsed_hours}h{elapsed_minutes}m, "
                f"remaining_time:{remaining_days}d{remaining_hours}h{remaining_minutes}m"
            )
            rank_zero_info(msg_info)
        return {"loss": batch_total_loss}

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        bs = batch['ego_pose'].shape[0]
        image = batch['image']
        metadata = batch['metadata']
        gt_dict = flatten_sequential_data(batch['label'])
        valid_dict = flatten_sequential_data(batch['valid'])
        mask_dict = flatten_sequential_data(batch['mask'])
        calibration = copy.deepcopy(batch['adjusted_calibration'])
        calib_flatten = flatten_calibration(calibration)

        pred_dict = self.recurrent_forward(batch)
        losses = self.task.loss(pred_dict, gt_dict, valid_dict, mask_dict,
                                extra_args={'temporal_len': self.eval_temporal_len})
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):
                losses[loss_name] = loss_value.item()

        eval_pred_dict, eval_gt_dict, _, eval_mask_dict = get_data_for_eval(pred_dict, gt_dict, valid_dict, mask_dict)
        eval_pred_dict = get_last_decoder_layer_output(eval_pred_dict)
        eval_pred_dict = unflatten_sequential_data(eval_pred_dict, bs, self.eval_temporal_len)
        eval_gt_dict = unflatten_sequential_data(eval_gt_dict, bs, self.eval_temporal_len)
        eval_mask_dict = unflatten_sequential_data(eval_mask_dict, bs, self.eval_temporal_len)

        extra_args = {}
        process_eval_inputs(batch, extra_args)
        extra_args = unflatten_sequential_data(extra_args, bs, self.eval_temporal_len)
        matched_instances = self.task.eval_or_infer(
            image, eval_pred_dict, eval_gt_dict, eval_mask_dict,
            metadata, bs, self.eval_temporal_len, calib_flatten,
            extra_args_vis=extra_args
        )
        evaluation_step_output = EvaluationStepOutput(losses, matched_instances)
        self.evaluation_step_outputs.append(evaluation_step_output)
        rank_zero_info(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())} "
                       f"[eval] batch_idx: {batch_idx}")

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        if batch:  # when packer infer, batch maybe {}
            bs, self.eval_temporal_len = batch['ego_pose'].shape[:2]
            image = batch['image']
            mask_dict = batch['mask']
            metadata = batch['metadata']
            calibration = copy.deepcopy(batch['adjusted_calibration'])
            pred_dict = self.recurrent_forward(batch)

            trajectory = []
            if self.phase == 'pack_infer':
                ego_pose = batch['ego_pose'][0][0]
                if len(self.ego_motions) >= 50:
                    self.ego_motions.pop(0)
                self.ego_motions.append(ego_pose)

                cur_pose = ego_pose
                for f_idx in range(0, len(self.ego_motions)):
                    fur_pose = self.ego_motions[f_idx]
                    fur_cur = torch.linalg.inv(cur_pose) @ fur_pose
                    trajectory.append(fur_cur[:2, -1])

            extra_args = {}
            process_eval_inputs(batch, extra_args)
            extra_args = unflatten_sequential_data(extra_args, bs, self.eval_temporal_len)
            eval_pred_dict, _, _, eval_mask_dict = get_data_for_eval(pred_dict, None, None, mask_dict)
            eval_pred_dict = get_last_decoder_layer_output(eval_pred_dict)
            eval_pred_dict = unflatten_sequential_data(eval_pred_dict, bs, self.eval_temporal_len)
            self.task.eval_or_infer(image, eval_pred_dict, None, eval_mask_dict, metadata, bs, self.eval_temporal_len,
                                    calibration, trajectory, extra_args_vis=extra_args)
        return {}

    def on_train_epoch_start(self):
        self.time_records = deque(maxlen=100)
        self.time_records.append(time.time())
        self.task.train_dataset.set_epoch(self.current_epoch)

    def on_validation_model_eval(self):
        if not self.config['Train']['sync_batchnorm']:
            sync_mode = 'avg'
            world_size = distributed.get_world_size()
            rank_zero_info("sync bn_running_stats from %d ranks, mode=%s" % (world_size, sync_mode))

            for _, sub_model in self.model.items():
                for _, layer in sub_model.named_modules():
                    if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                        if sync_mode == 'avg':
                            distributed.all_reduce(layer.running_mean, op=ReduceOp.SUM)
                            layer.running_mean /= world_size
                            distributed.all_reduce(layer.running_var, op=ReduceOp.SUM)
                            layer.running_var /= world_size
                        else:
                            # use bn_running_stats of rank0
                            distributed.broadcast(layer.running_mean, src=0)
                            distributed.broadcast(layer.running_var, src=0)
        super().on_validation_model_eval()

    def on_validation_epoch_end(self):
        rank_zero_info(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())} "
                       "[on_validation_epoch_end] start")
        world_size = distributed.get_world_size()
        all_gathered_outputs = ["" for _ in range(world_size)]
        distributed.all_gather_object(all_gathered_outputs, self.evaluation_step_outputs)
        self.evaluation_step_outputs.clear()
        if distributed.get_rank() != 0:
            return

        # gather loss
        rank_zero_info(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())} "
                       f"[on_validation_epoch_end] collecting losses from {len(all_gathered_outputs)} ranks")
        gathered_losses = defaultdict(list)
        for rank_idx, rank_outputs in enumerate(all_gathered_outputs):
            for step_output in rank_outputs:
                for loss_name, loss_val in step_output.losses.items():
                    gathered_losses[loss_name].append(loss_val)

        # the gathered mean loss value may be different from different node/gpu setup
        # as there is no dedup operation for loss.
        # we don't dedup it because there is no effect and these values are only for showing.
        for loss_name, loss_values in gathered_losses.items():
            if len(loss_values) != 0:
                cur_mean_loss = sum(loss_values) / len(loss_values)
            else:
                cur_mean_loss = 0
            rank_zero_info(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())} "
                           f"[eval] loss_name: {loss_name}, "
                           f"loss_value: {round(cur_mean_loss, 3)}"
                           )
            self.logger.experiment.add_scalar("evaluation_{0}".format(loss_name),
                                              cur_mean_loss, self.current_epoch)

        # gather matched instance
        rank_zero_info(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())} "
                       f"[on_validation_epoch_end] collecting matched instance from {len(all_gathered_outputs)} ranks")
        gathered_matched_instance = defaultdict(list)
        for rank_idx, rank_outputs in enumerate(all_gathered_outputs):
            for step_output in rank_outputs:
                cur_step_matched_instances = step_output.matched_instances
                for task_name in cur_step_matched_instances.get_task_names():
                    gathered_matched_instance[task_name].extend(
                        cur_step_matched_instances.get_matched_instance(task_name))

        # dedup
        dedup_gathered_matched_pred_instance = defaultdict(list)
        dedup_gathered_matched_gt_instance = defaultdict(list)
        dedup_gathered_metric_instance = defaultdict(list)
        for task_name, task_matched_instances in gathered_matched_instance.items():
            if task_name == 'obstacle' and 'extra_task' in self.config['Task'][task_name]:
                dedup_gathered_matched_gt_instance['static_obj'] = []
                dedup_gathered_matched_pred_instance['static_obj'] = []
            processed_uuids = set()
            for task_matched_instance in task_matched_instances:
                if task_matched_instance.uuid in processed_uuids:
                    continue
                processed_uuids.add(task_matched_instance.uuid)
                if task_name == 'freespace':
                    dedup_gathered_metric_instance[task_name].extend([task_matched_instance.cur_metric])
                else:
                    matched_pred = task_matched_instance.matched_pred
                    matched_gt = task_matched_instance.matched_gt
                    if task_name == 'obstacle' and 'extra_task' in self.config['Task'][task_name]:
                        for id_p in range(len(matched_pred) - 1, -1, -1):
                            for key, value in self.config['Task'][task_name]['extra_task'].items():
                                if matched_pred[id_p]['category'] in value['class_id']:
                                    dedup_gathered_matched_pred_instance['static_obj'].append(matched_pred.pop(id_p))
                                    break
                        for id_t in range(len(matched_gt) - 1, -1, -1):
                            for key, value in self.config['Task'][task_name]['extra_task'].items():
                                if matched_gt[id_t]['category'] in value['class_id']:
                                    dedup_gathered_matched_gt_instance['static_obj'].append(matched_gt.pop(id_t))
                                    break
                    dedup_gathered_matched_pred_instance[task_name].extend(matched_pred)
                    dedup_gathered_matched_gt_instance[task_name].extend(matched_gt)

        # generate kpi
        if self.phase == 'training':
            if self.stage == 'float':
                kpi_file_name = f'kpi_training_float_epoch_{self.current_epoch}'
                pr_dir = f'pr_training_float_epoch_{self.current_epoch}'
            elif self.stage == 'qat':
                kpi_file_name = f'kpi_training_qat_step_{self._trainer.global_step}'
                pr_dir = f'pr_training_qat_step_{self._trainer.global_step}'
            elif self.stage == 'calib':
                step = self._trainer.fit_loop.epoch_loop.batch_progress.current.ready - 1
                kpi_file_name = f'kpi_training_calib_step_{step}'
                pr_dir = f'pr_training_calib_step_{step}'
            else:
                assert False
        elif self.phase == 'validation':
            kpi_file_name = 'kpi_eval'
            pr_dir = 'pr_eval'
        else:
            assert False
        kpi_html_path = os.path.join(self.config['Global']['save_path'], kpi_file_name + '.html')
        kpi_img_path = os.path.join(self.config['Global']['save_path'], kpi_file_name + '.png')
        pr_path = os.path.join(self.config['Global']['save_path'], pr_dir)

        all_task_kpi_html_div = ''
        for task_name, task_evaluator in self.task.evaluators.items():
            pr_dict_static = None
            if task_name == 'freespace':
                kpi_dict, pr_dict = task_evaluator.generate_kpi(
                    metric_instance=dedup_gathered_metric_instance[task_name])
            elif task_name == 'obstacle':
                kpi_dict, pr_dict = task_evaluator.generate_kpi(
                    pred_instance=dedup_gathered_matched_pred_instance[task_name],
                    gt_instance=dedup_gathered_matched_gt_instance[task_name])
                if 'extra_task' in self.config['Task'][task_name]:
                    kpi_dict_static, pr_dict_static = task_evaluator.generate_kpi(
                        pred_instance=dedup_gathered_matched_pred_instance['static_obj'],
                        gt_instance=dedup_gathered_matched_gt_instance['static_obj'],
                        is_extra_task=True)
            else:
                kpi_dict, pr_dict = task_evaluator.generate_kpi(
                    pred_instance=dedup_gathered_matched_pred_instance[task_name],
                    gt_instance=dedup_gathered_matched_gt_instance[task_name])
            if pr_dict is not None and len(pr_dict) > 0:
                os.makedirs(pr_path, exist_ok=True)
                dump_dict(os.path.join(pr_path, f'pr_{task_name}.json'), pr_dict)
                visualize_pr_curve(task_name, pr_dict, pr_path)
            if pr_dict_static is not None and len(pr_dict_static) > 0:
                os.makedirs(pr_path, exist_ok=True)
                dump_dict(os.path.join(pr_path, f'pr_static_obj.json'), pr_dict_static)
                visualize_pr_curve('static_obj', pr_dict_static, pr_path)
            all_task_kpi_html_div += task_evaluator.format(kpi_dict)
            if task_name == 'obstacle' and 'extra_task' in self.config['Task'][task_name]:
                all_task_kpi_html_div += task_evaluator.format(kpi_dict_static, is_extra_task=True)
        dump_html(kpi_html_path, format_html_table(all_task_kpi_html_div))
        kpi_img_tensor = html_to_img_tensor(kpi_html_path, kpi_img_path)
        self.logger.experiment.add_image(f'metrics/{kpi_file_name}', kpi_img_tensor)
        rank_zero_info(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())} "
                       "[on_validation_epoch_end] end")

    def onnx_export(self, data_dict, ref_points, export_onnx=False):
        image = data_dict['image']

        # forward backbone+fpn
        feature_dict = {}
        for cam_id, image_data in image.items():
            group_name = self.camera_to_group[cam_id]
            out = self.model['backbone_' + group_name](image_data)
            out = self.model['neck_' + group_name](out)
            feature_dict[cam_id] = out

        # forward view transformation
        if 'view_transformation' in self.model:
            bev_feature = self.model['view_transformation'](feature_dict, ref_points)  # 1,c,h,w
        else:
            bev_feature = None

        head_inputs_dict = {}
        # forward temporal module
        if 'temporal' in self.model:
            if export_onnx:
                warp_prev_h = data_dict['warp_prev_h']
                warp_prev_c = data_dict['warp_prev_c']
                prev_h, prev_c = self.model['temporal'](bev_feature, warp_prev_h, warp_prev_c)
            else:
                prev_h = data_dict['prev_h']
                grid = data_dict.get('grid', None)
                ego0_to_ego1 = data_dict.get('ego0_to_ego1')
                if ego0_to_ego1 is not None:
                    prev_h = self.model['temporal'](bev_feature, prev_h, ego0_to_ego1=ego0_to_ego1)
                elif grid is not None:
                    prev_c = data_dict['prev_c']
                    prev_h, prev_c = self.model['temporal'](bev_feature, prev_h, prev_c, grid=grid)
                else:
                    assert NotImplementedError
            bev_feature = prev_h

        # forward bev_upsample module
        bev_feature = self.model['bev_upsample'](bev_feature)
        head_inputs_dict['bev_feature'] = bev_feature

        if 'bev_encoder' in self.model:
            bev_encoded_feature = self.model['bev_encoder'](bev_feature)
            head_inputs_dict.update({'bev_encoded_feature': bev_encoded_feature})
        if "navi_info" in data_dict:
            head_inputs_dict.update({'navi_info': data_dict['navi_info']})
        if "navi_info_resample" in data_dict:
            head_inputs_dict.update({'navi_info_resample': data_dict['navi_info_resample']})
        if "radar" in data_dict:
            head_inputs_dict.update({"radar": data_dict["radar"]})
            head_inputs_dict.update({"radar_prior_mask": data_dict["radar_prior_mask"]})
            head_inputs_dict.update({"obstacle_weight": data_dict["obstacle_weight"]})
        if 'map_prior' in data_dict:
            head_inputs_dict.update({'map_prior': data_dict["map_prior"]})
            head_inputs_dict.update({"map_prior_mask": data_dict["map_prior_mask"]})
            head_inputs_dict.update({"map_weight": data_dict["map_weight"]})

        # forward head
        pred_dict = self.task.forward(head_inputs_dict, self.compile_model)  # bev feature: bs,c,h,w
        if export_onnx:
            pred_dict = get_data_for_infer(pred_dict)
        if 'map' in self.config['Task'] and self.config['Task']['map']['head'].get('output_seg', None) is not None:
            map_seg_list = pred_dict['map'][1]['map_seg']
        else:
            map_seg_list = None
        pred_dict['map'] = pred_dict['map'][0]
        pred_dict = get_last_decoder_layer_output(pred_dict)
        if map_seg_list is not None:
            pred_dict['map'].append(map_seg_list)
        if 'temporal' in self.model:
            if export_onnx:
                return pred_dict, prev_h, prev_c
            else:
                prev_h = self.hs_dequant(prev_h)
                prev_c = self.hc_dequant(prev_c)
                if ego0_to_ego1 is not None:
                    return pred_dict, prev_h
                elif grid is not None:
                    return pred_dict, prev_h, prev_c
                else:
                    assert NotImplementedError

        else:
            return pred_dict

    def onnx_export_badcase(self, batch):
        image = batch['image']  # {'cam_id': [b,t,c,h,w]}
        calibration = batch['adjusted_calibration']  # {'cam_id': {'intrinsic': bs,t,3x3}, 'ego_id': [bs,t]}
        ego_pose = batch['ego_pose']
        image = flatten_sequential_data(image)  # {'cam_id': [b*t,c,h,w]}
        calibration = flatten_calibration(calibration)  # [{'cam_id': {'intrinsic': 3x3}, 'ego_id': string}], len=bs*t

        # forward backbone+fpn
        multiview_feature_dict = {}
        for cam_id, image_data in image.items():
            group_name = self.camera_to_group[cam_id]
            backbone_out = self.model['backbone_' + group_name](image_data)
            neck_out = self.model['neck_' + group_name](backbone_out)
            multiview_feature_dict[cam_id] = neck_out

        # forward view transformation
        bev_feature = self.model['view_transformation'](multiview_feature_dict, calibration)  # bs*ts,c,h,w

        # forward temporal module
        if 'temporal' in self.model:
            bs = bev_feature.shape[0] // self.temporal_len
            bev_feature = unflatten_sequential_data(bev_feature, bs, self.temporal_len)  # bs,ts,c,h,w
            bev_feature = self.model['temporal'](bev_feature, prev_hs=None, prev_cs=None,
                                                 ego_pose=ego_pose)  # bs,ts,c,h,w
            bev_feature = flatten_sequential_data(bev_feature)  # bs*ts,c,h,w

        # forward bev_upsample module
        bev_feature = self.model['bev_upsample'](bev_feature)

        # forward head
        head_inputs_dict = {'bev_feature': bev_feature,
                            'pv_feature': multiview_feature_dict,
                            'batch_size': self.train_batch_size}

        process_head_inputs(batch, head_inputs_dict)

        if 'bev_encoder' in self.model:
            bev_encoded_feature = self.model['bev_encoder'](bev_feature)
            head_inputs_dict.update({'bev_encoded_feature': bev_encoded_feature})

        if "radar" in batch:
            head_inputs_dict.update({"radar": flatten_sequential_data(batch["radar"])})
        if 'map_prior' in batch:
            head_inputs_dict.update({'map_prior': flatten_sequential_data(batch["map_prior"])})
        pred_dict = self.task.forward(head_inputs_dict, compile_model=self.compile_model)  # bev feature: bs,c,h,w
        if 'map' in self.config['Task'] and self.config['Task']['map']['head'].get('output_seg', None) is not None:
            map_seg_list = pred_dict['map'][1]['map_seg']
        else:
            map_seg_list = None
        pred_dict['map'] = pred_dict['map'][0]
        pred_dict = get_last_decoder_layer_output(pred_dict)
        if map_seg_list is not None:
            pred_dict['map_seg'] = map_seg_list
        assert self.analysis_calib is True, "analysis_calib must be True when use onnx_export_badcase"
        return reformat_pred_dict(pred_dict, self.config)

    def sparse_export_forward(self, batch):
        image = batch["image"]
        calibration = batch["formatted_calibration"]
        # forward backbone+fpn
        feature_dict = {}
        for cam_id, image_data in image.items():
            group_name = self.camera_to_group[cam_id]
            out = self.model['backbone_' + group_name](image_data)
            out = self.model['neck_' + group_name](out)
            feature_dict[cam_id] = out
        head_inputs_dict = {'calibration': calibration,
                            'pv_feature': feature_dict,
                            'input_size': self.input_size}

        if self.model["obstacle_head"].is_temporal:  # todo: sparse map
            head_inputs_dict.update({"ego_pose": batch["ego_pose"]})
            if self.compile:
                # todo: distinguish obstacle and map
                head_inputs_dict.update({"history_anchor": batch["history_anchor"]})
                head_inputs_dict.update({"history_instance_feature": batch["history_instance_feature"]})
        pred_dict = self.task.forward(head_inputs_dict, self.compile_model)  # bev feature: bs,c,h,w
        output = []
        for task_name in pred_dict:
            output.append(pred_dict[task_name])
        return output

    def find_badcase_forward(self, batch):
        image = batch['image']  # {'cam_id': [b,t,c,h,w]}
        calibration = batch['adjusted_calibration']  # {'cam_id': {'intrinsic': bs,t,3x3}, 'ego_id': [bs,t]}
        ego_pose = batch['ego_pose']  # bs,ts,matrix
        label = batch['label']
        gt_dict = flatten_sequential_data(label)
        image = flatten_sequential_data(image)  # {'cam_id': [b*t,c,h,w]}
        calibration = flatten_calibration(calibration)  # [{'cam_id': {'intrinsic': 3x3}, 'ego_id': string}], len=bs*t

        # forward backbone+fpn
        multiview_feature_dict = {}
        for cam_id, image_data in image.items():
            group_name = self.camera_to_group[cam_id]
            backbone_out = self.model['backbone_' + group_name](image_data)
            neck_out = self.model['neck_' + group_name](backbone_out)
            multiview_feature_dict[cam_id] = neck_out

        # forward view transformation
        if 'view_transformation' in self.model:
            bev_feature = self.model['view_transformation'](multiview_feature_dict, calibration)  # bs*ts,c,h,w
        else:
            bev_feature = None

        # forward temporal module
        if bev_feature is not None and 'temporal' in self.model:
            bs = bev_feature.shape[0] // self.temporal_len
            bev_feature = unflatten_sequential_data(bev_feature, bs, self.temporal_len)  # bs,ts,c,h,w
            bev_feature = self.model['temporal'](bev_feature, prev_hs=None, prev_cs=None,
                                                 ego_pose=ego_pose)  # bs,ts,c,h,w
            bev_feature = flatten_sequential_data(bev_feature)  # bs*ts,c,h,w

        # forward bev_upsample module
        bev_feature = self.model['bev_upsample'](bev_feature)

        # forward head
        head_inputs_dict = {'bev_feature': bev_feature,
                            'pv_feature': multiview_feature_dict,
                            'calibration': calibration,
                            'input_size': self.input_size,
                            'batch_size': self.train_batch_size,
                            'ego_pose': ego_pose}
        pred_dict = self.task.forward(head_inputs_dict, self.compile_model)
        output = []
        for task_name in pred_dict:
            output.append(pred_dict[task_name])
        return output
