import copy
import os
import torch
from collections import OrderedDict, defaultdict
from task.base.builder import build_attribute
from task.base.builder import build_head
from task.base.builder import build_loss
from task.base.builder import build_preprocessor
from task.base.builder import build_postprocessor
from task.base.builder import build_evaluator
from dataset.bev_concat_dataset import BevConcatDataset
from infra.pack_infer.dataset.pack_dataset import PackDataset
from util.dump_util import dump_image
from util.dump_util import dump_dict
from util.flatten_util import flatten_calibration
from util.flatten_util import select_calib_by_idx
from util.struct_util import MultiTaskMatchedInstance
from util.visualize_util import BevVisualizer


class BevTask:
    def __init__(self, config):
        self.config = config
        self.phase = config['Global']['phase']
        self.stage = config['Global']['stage']

        self.task_config = config['Task']
        self.global_config = config['Global']
        self.infer_debug = config.get('debug_infer', False)
        self.pnp_debug = self.global_config.get('pnp_debug', False)

        grid_conf = self.global_config['grid_conf']
        left, right = grid_conf['ybound'][1], grid_conf['ybound'][0]
        back, front = grid_conf['xbound'][0], grid_conf['xbound'][1]
        bev_w_resolution, bev_h_resolution = grid_conf['ybound'][2], grid_conf['xbound'][2]
        self.vcs_range = [left, front, right, back]
        camera_front_size = self.global_config['input_size']['camera_front']
        enable_visibility = 'map' in self.task_config and 'MapExtraVisibility' in self.task_config['map']['attribute']
        freespace_roi = self.task_config.get('freespace', {}).get('head', {}).get('roi', None)
        self.visualizer = BevVisualizer(left, right, back, front, bev_w_resolution, bev_h_resolution, camera_front_size, enable_visibility,
                                        freespace_roi=freespace_roi)
        self.category_id_to_name_all_tasks = defaultdict(dict)
        for task in self.task_config:
            cur_task_category_dict = self.task_config[task]['category_dict']
            for category_id, category_name in cur_task_category_dict.items():
                self.category_id_to_name_all_tasks[task][category_id] = category_name[0] if isinstance(category_name,
                                                                                                       list) else category_name

        if 'map' in self.task_config and 'output_seg' in self.task_config['map']['head']:
            seg_config = self.task_config['map']['head']['output_seg']
            cls_range = range(0, seg_config['seg_classes'])
            seg_config['cls_range'] = cls_range
            offsets_dim = 0
            if seg_config['predict_offsets']:
                offsets_dim = 2
            offset_range = range(seg_config['seg_classes'], seg_config['seg_classes'] + offsets_dim)
            instance_range = range(seg_config['seg_classes'] + offsets_dim,
                                   seg_config['seg_classes'] + offsets_dim + seg_config['instance_embed'])
            seg_config['offset_range'] = offset_range
            seg_config['instance_range'] = instance_range
            seg_config['gt_c'] = seg_config['seg_classes'] + len(offset_range) + (
                1 if seg_config['instance_embed'] > 0 else 0)
            seg_config['out_c'] = seg_config['seg_classes'] + len(offset_range) + len(instance_range)
            self.task_config['map']['head']['output_seg'] = seg_config

        # don't modify the order of building
        self._build_attribute()
        self._build_preprocessor()
        self._build_postprocessor()
        self._build_dataset()
        self._build_loss()
        self._build_head()
        self._build_evaluator()

    def _build_attribute(self):
        self.attributes = {}
        for task_name in self.task_config:
            per_task_attr = OrderedDict()
            total_hm_number = 0
            for attr_name, attr_config in self.task_config[task_name]['attribute'].items():
                cur_hm_number = attr_config['hm_number']
                cur_hm_range = range(total_hm_number, total_hm_number + cur_hm_number)
                total_hm_number += cur_hm_number
                # update attr config
                attr_config['hm_range'] = cur_hm_range
                attr_config['vcs_range'] = self.vcs_range
            for attr_name, attr_config in self.task_config[task_name]['attribute'].items():
                per_task_attr[attr_name] = build_attribute(attr_name, attr_config, self.config)
            self.attributes[task_name] = per_task_attr

    def _build_preprocessor(self):
        self.preprocessors = {}
        for task_name in self.task_config:
            preprocessor_obj = build_preprocessor(self.attributes[task_name],
                                                  self.config,
                                                  task_name)
            self.preprocessors[task_name] = preprocessor_obj

    def _build_postprocessor(self):
        self.postprocessors = {}
        for task_name in self.task_config:
            postprocessor_obj = build_postprocessor(self.attributes[task_name],
                                                    self.config,
                                                    task_name)
            self.postprocessors[task_name] = postprocessor_obj
            if task_name == 'map' and 'output_seg' in self.task_config['map']['head']:
                postprocessor_obj = build_postprocessor(None, self.config, 'map_seg')
                self.postprocessors['map_seg'] = postprocessor_obj

    def _build_dataset(self):
        dataset_config = self.config['Dataset']
        train_transform_config = dataset_config.pop('train_transform')
        eval_transform_config = dataset_config.pop('eval_transform')

        if self.phase == 'training':
            dataset_config['train_dataset']['transform'] = copy.deepcopy(train_transform_config)
            dataset_config['eval_dataset']['transform'] = copy.deepcopy(eval_transform_config)
            self.train_dataset = BevConcatDataset('train_dataset', self.config, self.preprocessors,
                                                  shuffle=True)
            self.val_dataset = BevConcatDataset('eval_dataset', self.config, self.preprocessors,
                                                shuffle=False)
        elif self.phase == 'validation':
            if self.stage in ["calib", "qat"]:
                dataset_config['train_dataset']['transform'] = copy.deepcopy(eval_transform_config)
                self.train_dataset = BevConcatDataset('train_dataset', self.config, self.preprocessors,
                                                      shuffle=True)
            dataset_config['eval_dataset']['transform'] = copy.deepcopy(eval_transform_config)
            self.val_dataset = BevConcatDataset('eval_dataset', self.config, self.preprocessors,
                                                shuffle=False)
        elif self.phase == 'inference':
            if self.stage in ["calib", "qat"]:
                dataset_config['train_dataset']['transform'] = copy.deepcopy(eval_transform_config)
                self.train_dataset = BevConcatDataset('train_dataset', self.config, self.preprocessors,
                                                      shuffle=True)
            dataset_config['infer_dataset']['transform'] = copy.deepcopy(eval_transform_config)
            self.infer_dataset = BevConcatDataset('infer_dataset', self.config, self.preprocessors,
                                                  shuffle=False)
        elif self.phase == 'pack_infer':
            if self.stage in ["calib", "qat"]:
                dataset_config['train_dataset']['transform'] = copy.deepcopy(eval_transform_config)
                self.train_dataset = BevConcatDataset('train_dataset', self.config, self.preprocessors,
                                                      shuffle=True)
            dataset_config['pack_infer_dataset']['transform'] = copy.deepcopy(eval_transform_config)
            dataset_config['pack_infer_dataset']['task_name_list'] = list(self.config["Task"].keys())
            self.infer_dataset = PackDataset(**dataset_config['pack_infer_dataset'])

    def _build_loss(self):
        self.losses = {}
        for task_name in self.task_config:
            head_config = self.config["Task"][task_name]["head"]
            if not head_config.get("freeze", False):
                loss_obj = build_loss(
                    self.attributes[task_name], self.config, task_name
                )
                self.losses[task_name] = loss_obj

    def _build_head(self):
        self.heads = {}
        for task_name in self.task_config:
            head_type = self.task_config[task_name]['head']['type']
            head_obj = build_head(self.vcs_range, self.attributes[task_name], self.config, head_type)
            self.heads[task_name] = head_obj

    def _build_evaluator(self):
        self.evaluators = {}
        for task_name in self.task_config:
            evaluator_obj = build_evaluator(self.config, task_name)
            self.evaluators[task_name] = evaluator_obj

    def postprocess(self, vector_dict, mask_dict, is_gt):
        postprocess_dict = {}
        for task_name in vector_dict:
            if task_name == 'map_seg':
                results = self.postprocessors[task_name].process(vector_dict[task_name], None, is_gt, extra_args=None)
            else:
                results = self.postprocessors[task_name].process(vector_dict[task_name], mask_dict[task_name], is_gt,
                                                                 extra_args=None)
            postprocess_dict[task_name] = results
        return postprocess_dict

    def forward(self, data_dict, compile_model):
        outputs = {}
        for task_name, task_head in self.heads.items():
            if compile_model:
                if self.use_map_in_panning_head and task_name == 'map':
                    data_dict['map'] = defaultdict()
                    outputs[task_name] = task_head(data_dict, compile_model)
                    data_dict['map'].update(outputs[task_name][0])
                    outputs[task_name] = outputs[task_name][1:]
                else:
                    outputs[task_name] = task_head(data_dict, compile_model)
            else:
                query, y, extra_dict = task_head(data_dict, compile_model)
                outputs[task_name] = {"preds": y, "extra_outs_dict": extra_dict}
                data_dict[task_name] = {
                    "query": query,
                    "preds": y,
                    "extra_outs_dict": extra_dict,
                }
        return outputs

    def get_total_loss(self, loss_dict, ignore_prefix='auxiliary_'):
        # ignore some loss
        final_loss = {}
        for key, value in loss_dict.items():
            if not key.startswith(ignore_prefix):
                final_loss.update({key : value})
        total_loss = sum(final_loss.values())
        return total_loss

    def loss(self, pred_dict, gt_dict, valid_dict, mask_dict, extra_args):
        loss_dict = {}
        for task_name in self.losses:
            task_loss_dict = self.losses[task_name](pred_dict[task_name],
                                                    gt_dict[task_name],
                                                    valid_dict[task_name],
                                                    mask_dict[task_name],
                                                    extra_args=extra_args)
            loss_dict.update(task_loss_dict)
        total_loss = self.get_total_loss(loss_dict)
        loss_dict.update({"total_loss": total_loss})
        return loss_dict

    def select_data_dict(self, data_dict, b_idx, t_idx):
        result = {}
        for k, v in data_dict.items():
            if isinstance(v, dict):
                result[k] = self.select_data_dict(v, b_idx, t_idx)
            else:
                result[k] = v[b_idx, t_idx, ...].detach().cpu().numpy()
        return result

    def eval_or_infer(self, image, pred_dict, gt_dict, mask_dict, metadata, bs, ts, adjusted_calibration=None,
                      trajectory=None, extra_args_vis={}):
        is_infer = gt_dict is None
        task_names = list(pred_dict.keys())
        matched_instance = MultiTaskMatchedInstance(task_names)
        for b_idx in range(bs):
            for t_idx in range(ts):
                cur_image = self.select_data_dict(image, b_idx, t_idx)
                cur_pred_dict = self.select_data_dict(pred_dict, b_idx, t_idx)
                cur_mask_dict = self.select_data_dict(mask_dict, b_idx, t_idx)
                cur_extra_args_vis = self.select_data_dict(extra_args_vis, b_idx, t_idx)
                cur_metadata = metadata[b_idx]['frame_metadata'][t_idx]
                cur_pred_result = self.postprocess(cur_pred_dict, cur_mask_dict, is_gt=False)
                if not is_infer:
                    cur_gt_dict = self.select_data_dict(gt_dict, b_idx, t_idx)
                    cur_gt_result = self.postprocess(cur_gt_dict, cur_mask_dict, is_gt=True)
                    extra_args = {'frame_id': cur_metadata['frame_id']}
                    for task_name in task_names:
                        if task_name == 'freespace':
                            cur_freespace_metric = self.evaluators[
                                task_name].compute_single_frame(cur_pred_result[task_name],
                                                                cur_gt_result[task_name])
                            matched_instance.add_metric_element(task_name, extra_args['frame_id'],
                                                                cur_freespace_metric)
                        elif task_name == 'map_seg':
                            continue
                        else:
                            cur_matched_pred_instance, cur_matched_gt_instance = self.evaluators[
                                task_name].process_single_frame(
                                cur_pred_result[task_name], cur_gt_result[task_name],
                                extra_args=extra_args)
                            if task_name=='logic' and cur_mask_dict[task_name].any()==0:
                                continue
                            matched_instance.add_element(task_name, extra_args['frame_id'],
                                                         cur_matched_pred_instance, cur_matched_gt_instance)
                else:
                    cur_gt_result = {}

                if self.global_config['dump_evaluation']:
                    adjusted_calibration2 = copy.deepcopy(adjusted_calibration)
                    clip_id = cur_metadata['clip_id']
                    frame_id = cur_metadata['frame_id']
                    timestamp = cur_metadata['timestamp']
                    root_dump_path = os.path.join(self.global_config['save_path'], 'eval')
                    os.makedirs(root_dump_path, exist_ok=True)
                    # dump image
                    image_dump_path = os.path.join(root_dump_path, 'image', clip_id)
                    os.makedirs(image_dump_path, exist_ok=True)
                    if self.phase == 'pack_infer' and self.infer_debug:
                        cur_metadata['model_version'] = self.global_config['load_from']
                        for task_name in self.task_config:
                            cur_metadata[task_name + '_conf'] = self.task_config[task_name]['postprocessor'][
                                'conf_threshold']
                        cur_vis_image = self.visualizer.pack_infer_visualize(cur_image, cur_pred_result, cur_gt_result,
                                                                             None, cur_metadata,
                                                                             self.category_id_to_name_all_tasks,
                                                                             b_idx, t_idx, adjusted_calibration2,
                                                                             self.phase, trajectory, extra_args=cur_extra_args_vis)
                    elif self.pnp_debug:
                        cur_vis_image = self.visualizer.pnp_visualize(
                            images = cur_image,
                            pred_result = cur_pred_result,
                            gt_result = cur_gt_result,
                            category_id_to_name_all_tasks = self.category_id_to_name_all_tasks,
                            extra_args=cur_extra_args_vis
                        )
                    else:
                        cur_calib = adjusted_calibration2[t_idx]
                        for key, value in cur_calib.items():
                            if key in ['ego_id']:
                                continue
                            for key2, value2 in value.items():
                                if isinstance(value2, torch.Tensor):
                                    value2 = value2.detach().cpu().numpy()
                                    value[key2] = value2
                        cur_vis_image = self.visualizer.visualize(cur_image, cur_pred_result, cur_gt_result, None,
                                                                  cur_metadata, self.category_id_to_name_all_tasks,
                                                                  cur_calib=cur_calib, extra_args=cur_extra_args_vis)
                    image_dump_name = "{0}_{1}.png".format(timestamp, frame_id)
                    if self.pnp_debug:
                        cur_vis_image.savefig(
                            os.path.join(image_dump_path, image_dump_name),
                            dpi=500, bbox_inches="tight", pad_inches=0.02
                        )
                        import matplotlib.pyplot as plt
                        plt.close(cur_vis_image)
                    else:
                        dump_image(os.path.join(image_dump_path, image_dump_name), cur_vis_image)
                    # dump pred json
                    pred_json_dump_path = os.path.join(root_dump_path, 'pred_json', clip_id)
                    os.makedirs(pred_json_dump_path, exist_ok=True)
                    dump_dict(os.path.join(pred_json_dump_path, frame_id + '.json'), cur_pred_result)
                    # dump gt json
                    if not is_infer:
                        gt_json_dump_path = os.path.join(root_dump_path, 'gt_json', clip_id)
                        os.makedirs(gt_json_dump_path, exist_ok=True)
                        dump_dict(os.path.join(gt_json_dump_path, frame_id + '.json'), cur_gt_result)
        return matched_instance
