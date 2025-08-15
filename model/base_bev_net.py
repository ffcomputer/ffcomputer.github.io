import numpy as np
import time
from typing import Dict, List, Any
import torch
import torch.nn as nn
from torch import distributed
from torch.utils.data.dataloader import DataLoader
from functools import partial
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_info
from dataset.util.collate import collate_3d
from task.bev_task import BevTask
from model.builder import build_backbone
from model.builder import build_neck
from model.builder import build_view_transformation
from model.builder import build_temporal
from model.builder import build_bev_upsample
from model.builder import build_bev_encoder
from optimizer.builder import build_optimizer
from optimizer.builder import build_lr_scheduler
from util.flatten_util import flatten_sequential_data
from util.flatten_util import select_calib_by_idx
from dataset.util.sampler import RankSplitDistributedSampler


class BaseBevNet(pl.LightningModule):
    def __init__(self, config, compile_model=False):
        super().__init__()

        self.config = config
        self.phase = config['Global']['phase']
        self.stage = config['Global']['stage']
        self.compile_model = compile_model

        self._freeze_module_dict = {}
        self._load_module_dict = {}
        self.camera_to_group = {}
        self.model = nn.ModuleDict()

        self.input_size = config['Global']['input_size']
        self.temporal_len = self.config['Global']['temporal_len']
        self.eval_temporal_len = self.config['Global']['eval_temporal_len']
        image_per_gpu = self.config['Train']['image_per_gpu']
        assert image_per_gpu >= self.temporal_len
        assert image_per_gpu % self.temporal_len == 0
        self.train_batch_size = image_per_gpu // self.temporal_len
        self.eval_batch_size = 1  # eval temporal data only
        self.evaluation_step_outputs = []
        self.train_dataloader_obj = None
        # Important: This property activates manual optimization.
        self.automatic_optimization = False
        self.analysis_calib = False

        self.task = BevTask(config)
        self._build_backbone()
        self._build_neck()
        self._build_view_transformation()
        self._build_temporal()
        self._build_bev_upsample()
        self._build_bev_encoder()
        self._build_head()

    def _build_backbone(self):
        module_name = 'backbone_'
        backbone_config = self.config['Backbone']
        for group in backbone_config:
            group_config = backbone_config[group]
            for input_camera in group_config['input_cameras']:
                self.camera_to_group[input_camera] = group

            self._freeze_module_dict[module_name + group] = group_config.get('freeze', False)
            self._load_module_dict[module_name + group] = group_config.get('load', False)
            self.model[module_name + group] = build_backbone(self.config, group)

    def _build_neck(self):
        module_name = 'neck_'
        neck_config = self.config['Neck']
        for group in neck_config:
            group_config = neck_config[group]
            self._freeze_module_dict[module_name + group] = group_config.get('freeze', False)
            self._load_module_dict[module_name + group] = group_config.get('load', False)
            self.model[module_name + group] = build_neck(self.config, group)

    def _build_view_transformation(self):
        if 'ViewTransformation' in self.config:
            module_name = 'view_transformation'
            view_transformation_config = self.config['ViewTransformation']
            self._freeze_module_dict[module_name] = view_transformation_config.get('freeze', False)
            self._load_module_dict[module_name] = view_transformation_config.get('load', False)
            view_transformation_obj = build_view_transformation(self.config)
            self.model[module_name] = view_transformation_obj

    def _build_temporal(self):
        if 'Temporal' in self.config:
            module_name = 'temporal'
            temporal_config = self.config['Temporal']
            self._freeze_module_dict[module_name] = temporal_config.get('freeze', False)
            self._load_module_dict[module_name] = temporal_config.get('load', False)
            temporal_obj = build_temporal(self.config)
            self.model[module_name] = temporal_obj

    def _build_bev_upsample(self):
        module_name = 'bev_upsample'
        bev_upsample_config = self.config['BevUpsample']
        self._freeze_module_dict[module_name] = bev_upsample_config.get('freeze', False)
        self._load_module_dict[module_name] = bev_upsample_config.get('load', False)
        bev_upsample_obj = build_bev_upsample(self.config)
        self.model[module_name] = bev_upsample_obj

    def _build_bev_encoder(self):
        if 'BevEncoder' in self.config:
            module_name = 'bev_encoder'
            bev_encoder_config = self.config['BevEncoder']
            self._freeze_module_dict[module_name] = bev_encoder_config.get('freeze', False)
            self._load_module_dict[module_name] = bev_encoder_config.get('load', False)
            bev_encoder_obj = build_bev_encoder(self.config)
            self.model[module_name] = bev_encoder_obj

    def _build_head(self):
        for task_name in self.task.heads:
            module_name = task_name + '_head'
            head_config = self.config['Task'][task_name]['head']
            self._freeze_module_dict[module_name] = head_config.get('freeze', False)
            self._load_module_dict[module_name] = head_config.get('load', False)
            self.model[module_name] = self.task.heads[task_name]

    def should_freeze(self, module_name):
        res = self._freeze_module_dict.get(module_name, False)
        assert isinstance(res, bool)
        return res

    def should_load(self, module_name):
        res = self._load_module_dict.get(module_name, False)
        assert isinstance(res, bool)
        return res

    def should_log(self, log_interval):
        if self.global_rank != 0:
            return False

        step = self.global_step
        if step <= 0:
            return False
        if step % log_interval != 0:
            return False
        return True

    def log_visualization(self, image, pred_dict, gt_dict, valid_dict, mask_dict, metadata, calib_flatten, extra_args):
        vis_num = 4
        bs = len(metadata)
        bs_ts = bs * self.temporal_len
        if bs_ts <= vis_num:
            selected_idx = np.arange(bs_ts)
        else:
            selected_idx = np.random.choice(np.arange(bs_ts), size=vis_num, replace=False)

        show_idx = 0
        for idx in selected_idx:
            cur_calib = select_calib_by_idx(calib_flatten, idx)
            cur_image = select_data_dict_by_idx(image, idx)
            cur_pred_dict = select_data_dict_by_idx(pred_dict, idx)
            cur_gt_dict = select_data_dict_by_idx(gt_dict, idx)
            cur_valid_dict = select_data_dict_by_idx(valid_dict, idx)
            cur_mask_dict = select_data_dict_by_idx(mask_dict, idx)
            cur_metadata = metadata[idx // self.temporal_len]['frame_metadata'][idx % self.temporal_len]
            cur_pred_result = self.task.postprocess(cur_pred_dict, cur_mask_dict, is_gt=False)
            cur_gt_result = self.task.postprocess(cur_gt_dict, cur_mask_dict, is_gt=True)
            cur_extra_args = select_data_dict_by_idx(extra_args, idx)
            vis_img = self.task.visualizer.visualize(cur_image, cur_pred_result, cur_gt_result, cur_valid_dict,
                                                     cur_metadata,
                                                     self.task.category_id_to_name_all_tasks,
                                                     cur_calib,
                                                     cur_extra_args)
            self.logger.experiment.add_image("training_step={0}/vis_idx={1}/pack_path={2}/ts={3}".format(
                self.global_step, show_idx, cur_metadata["pack_dir"], cur_metadata["timestamp"]),
                vis_img, self.global_step)
            show_idx += 1

    def configure_optimizers(self):
        train_config = self.config['Train']
        lr = train_config['optimizer']['lr']
        weight_decay = train_config['optimizer']['weight_decay']
        params = {"other": {'params': [], 'lr': lr, 'weight_decay': weight_decay}}
        for name, lr_ratio in train_config['lr_ratio'].items():
            params[name] = {'params': [], 'lr': lr * lr_ratio, 'weight_decay': weight_decay}
        for module_name in self.model:
            cur_params = self.model[module_name].parameters()
            assign = False
            for name in train_config['lr_ratio']:
                if module_name.startswith(name):
                    params[name]['params'] += cur_params
                    assign = True
                    break
            if not assign:
                params['other']['params'] += cur_params

        optimizer_type = train_config['optimizer']['type']
        optimizer = build_optimizer(optimizer_type, params=list(params.values()))
        max_epoch = train_config['max_epoch']

        # num_gpus_per_machine = int(os.getenv('NUM_GPUS_PER_MACHINE'))
        # num_machines = int(os.getenv('NUM_MACHINES'))
        # the len of train_dataloader(split rank) has divided
        # self.train_batch_size & num_gpus_per_machine & num_machines
        steps_per_epoch = len(iter(self.train_dataloader()))
        rank_zero_info(f"********** [steps_per_epoch]: {steps_per_epoch} **********")
        self.total_steps = max_epoch * int(steps_per_epoch)
        if 'T_max' not in train_config['lr_scheduler']:
            train_config['lr_scheduler']['T_max'] = self.total_steps
        lr_scheduler = build_lr_scheduler(train_config['lr_scheduler'], optimizer)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": lr_scheduler}}

    def train_dataloader(self):
        # both of function configure_optimizers and pytorch-lightning framework will call train_dataloader,
        # so the self.train_dataloader_obj can guarantee that we only have one dataloader instance.
        # NOTICE:
        # we have set reload_dataloaders_every_n_epochs to 0 by default in Trainer,
        # so this dataloader will not be reloaded.
        if self.train_dataloader_obj is None:
            world_size = distributed.get_world_size()
            sampler = RankSplitDistributedSampler(self.task.train_dataset,
                                                  num_replicas=world_size,
                                                  rank=self.global_rank,
                                                  shuffle=True, drop_last=True)
            self.train_dataloader_obj = DataLoader(
                collate_fn=partial(
                    collate_3d,
                    ignore_keys=['metadata', 'frames', 'start_end_frames', 'frame_idxes', 'future_frames']
                ),
                dataset=self.task.train_dataset,
                batch_size=self.train_batch_size,
                num_workers=self.config['Train']['worker_per_gpu'],
                sampler=sampler,
                shuffle=False,  # shuffle is implemented in sampler and dataset
                pin_memory=True,
                drop_last=True,
            )

            rank_zero_info(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())} "
                           "[train_dataloader] done")
        return self.train_dataloader_obj

    def _init_val_predict_dataloader(self, dataset, name):
        dataloader = DataLoader(
            collate_fn=partial(
                collate_3d,
                ignore_keys=['metadata', 'frames', 'start_end_frames', 'frame_idxes', 'future_frames']
            ),
            dataset=dataset,
            batch_size=self.eval_batch_size,
            num_workers=1,
            shuffle=False,
            pin_memory=True
        )
        rank_zero_info(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())} init {name} done")
        return dataloader

    def val_dataloader(self):
        return self._init_val_predict_dataloader(self.task.val_dataset, 'val_dataloader')

    def predict_dataloader(self):
        return self._init_val_predict_dataloader(self.task.infer_dataset, 'predict_dataloader')

def process_head_inputs(batch, head_inputs_dict, is_recurent_forward=False):
    if 'ego_info' in batch:
        if is_recurent_forward:
            t_idx = head_inputs_dict['t_idx']
            head_inputs_dict['ego_info'] = batch['ego_info'][:, t_idx]
        else:
            head_inputs_dict['ego_info'] = flatten_sequential_data(batch['ego_info'])
    if 'navi_info' in batch:
        if is_recurent_forward:
            t_idx = head_inputs_dict['t_idx']
            head_inputs_dict['navi_info'] = batch['navi_info'][:, t_idx]
        else:
            head_inputs_dict['navi_info'] = flatten_sequential_data(batch['navi_info'])

    if 'navi_info_resample' in batch:
        if is_recurent_forward:
            t_idx = head_inputs_dict['t_idx']
            head_inputs_dict['navi_info_resample'] = batch['navi_info_resample'][:, t_idx]
            navi_resample = process_coordinates(head_inputs_dict['navi_info_resample'] * 100)
            head_inputs_dict['navi_anchor'] = offset_and_enhance(navi_resample, num_intervals=5)
        else:
            head_inputs_dict['navi_info_resample'] = flatten_sequential_data(batch['navi_info_resample'])
            head_inputs_dict['navi_anchor'] = flatten_sequential_data(batch['navi_anchor'])
    elif 'navi_info' in batch:
        head_inputs_dict['navi_info_resample'] = head_inputs_dict['navi_info']

def process_coordinates(input_data):
    batch_size = input_data.shape[0]
    output_data = torch.zeros((batch_size, 60, 2), device=input_data.device)
    
    for batch_idx in range(batch_size):
        # 获取当前批次的坐标数据
        coords = input_data[batch_idx]
        
        # 1. 过滤无效点：xy都为0的点，x>120的点，y>50或y<-50的点
        valid_mask = ~((coords[:, 0] == 0) & (coords[:, 1] == 0)) & \
                    (coords[:, 0] <= 120) & \
                    (coords[:, 1] <= 50) & \
                    (coords[:, 1] >= -50)
        valid_coords = coords[valid_mask]
        
        # 2. 对剩余点进行插值处理（如果有足够的点）
        if len(valid_coords) > 1:  # 至少需要两个点进行插值
            # 按x坐标排序
            sorted_indices = torch.argsort(valid_coords[:, 0])
            valid_coords = valid_coords[sorted_indices]
            
            # 提取x和y坐标
            x = valid_coords[:, 0]
            y = valid_coords[:, 1]
            
            # 3. 确保有x=0或计算x=0处的插值
            if 0 in x:
                # 如果已经有x=0的点，找到它的索引
                zero_idx = torch.where(x == 0)[0][0]
                y_zero = y[zero_idx]
            else:
                # 找到最接近0的两个点进行线性插值
                closest_idx = torch.argmin(torch.abs(x))
                
                if closest_idx > 0 and closest_idx < len(x):
                    # 0在两个点之间，可以进行线性插值
                    x0, x1 = x[closest_idx-1], x[closest_idx]
                    y0, y1 = y[closest_idx-1], y[closest_idx]
                    slope = (y1 - y0) / (x1 - x0)
                    y_zero = y0 + slope * (0 - x0)
                elif closest_idx == 0:
                    # 所有点都在0的右侧，使用最接近的点
                    y_zero = y[closest_idx]
                else:
                    # 所有点都在0的左侧，使用最接近的点
                    y_zero = y[closest_idx]
            
            # 4. 构建插值函数，确保包含x=0的点
            interp_x = torch.cat([torch.tensor([0.0], device=input_data.device), x])
            interp_y = torch.cat([torch.tensor([y_zero], device=input_data.device), y])
            
            # 5. 确定插值范围
            x_min = 0.0  # 第一个点必须是x=0
            x_max = torch.max(interp_x)
            
            # 限制最大x为120
            x_max = min(x_max, 120.0)
            
            # 6. 在[0, x_max]范围内生成60个等间距的点
            if x_max > x_min:
                x_target = torch.linspace(x_min, x_max, 60, device=input_data.device)
                
                # 使用PyTorch实现线性插值
                y_target = torch.zeros_like(x_target)
                
                # 找到每个目标点在插值点中的位置
                indices = torch.searchsorted(interp_x, x_target)
                
                # 处理边界情况
                indices = torch.clamp(indices, 1, len(interp_x) - 1)
                
                # 线性插值
                x0 = interp_x[indices - 1]
                x1 = interp_x[indices]
                y0 = interp_y[indices - 1]
                y1 = interp_y[indices]
                
                # 计算权重
                weights = (x_target - x0) / (x1 - x0)
                y_target = y0 + weights * (y1 - y0)
                
                # 过滤插值后的结果，确保没有超出范围的点
                # 但由于是线性插值，只要原始点符合条件，插值结果也会符合条件
                
                # 组合成输出格式
                output_data[batch_idx] = torch.stack([x_target, y_target], dim=1)
            else:
                # 如果x_max <= x_min，生成60个x=0的点
                output_data[batch_idx, :, 0] = 0.0
                output_data[batch_idx, :, 1] = y_zero
        else:
            # 点数量不足时，生成60个x=0的点，y值设为0
            output_data[batch_idx, :, 0] = 0.0
    
    return output_data


def offset_and_enhance(points: torch.Tensor, y_min: float = -3.5, y_max: float = 3.5, num_intervals: int = 10) -> torch.Tensor:
    """
    对点进行偏移和增强处理
    
    Args:
        points: 输入点，形状为[bs, 60, 2]
        y_min: y轴最小值，默认为-3.5m
        y_max: y轴最大值，默认为3.5m
        num_intervals: y轴切分的间隔数，默认为10
    
    Returns:
        处理后的点，形状为[bs, 10, 60, 2]
    """
    # 获取批次大小
    bs = points.shape[0]
    
    # 1. 减去第一个点的y坐标，使第一个点的y=0
    first_y = points[:, 0:1, 1:2]  # 形状为[bs, 1, 1]
    points_shifted = points.clone()
    points_shifted[:, :, 1] -= first_y.squeeze(1)  # 减去第一个点的y值
    
    # 2. 生成y轴偏移量
    y_offsets = torch.linspace(y_min, y_max, num_intervals, device=points.device)  # 形状为[10]
    
    # 3. 对每条线应用y轴偏移
    # 扩展维度以便广播
    points_expanded = points_shifted.unsqueeze(1)  # 形状为[bs, 1, 60, 2]
    
    # 调整y_offsets的维度以匹配points_expanded
    y_offsets_expanded = y_offsets.reshape(1, num_intervals, 1)  # 形状为[1, 10, 1, 1]
    
    # 复制points_expanded以生成10条线
    output = points_expanded.repeat(1, num_intervals, 1, 1)  # 形状为[bs, 10, 60, 2]
    
    # 对y坐标应用偏移
    output[:, :, :, 1] = output[:, :, :, 1] + y_offsets_expanded  # 现在维度匹配
    
    return output

def process_eval_inputs(batch, extra_args):
    extra_args['ego_pose'] = flatten_sequential_data(batch['ego_pose'])
    if 'navi_info' in batch:
        extra_args['navi_info'] = flatten_sequential_data(batch['navi_info'])

    if 'navi_info_resample' in batch:
        extra_args['navi_info_resample'] = flatten_sequential_data(batch['navi_info_resample'])

def process_loss_inputs():
    pass

def collect_recurrent_output(current_output: Dict[str, Dict[str, Dict[str, Any]]],
                             recurrent_output: Dict[str, Dict[str, Dict[str, List]]]):
    """
        cur_output: {'task_name': {"preds": {k1:v1, ...}, "extra_outputs": {k1:v1, ...}}}
        recurrent_output: {'task_name': {"preds": {k1:[v1,...], ...}, "extra_outputs": {k1: [v1,...], ...}}}
    """
    for task_name, task_output in current_output.items():
        for sub_name, sub_output in task_output.items():
            if sub_name == 'query':
                continue
            for out_name, out_value in sub_output.items():
                if isinstance(out_value, dict):
                    if len(recurrent_output[task_name][sub_name][out_name]) == 0:
                        recurrent_output[task_name][sub_name][out_name] = {}
                    for layer_name, layer_value in out_value.items():
                        if layer_name not in recurrent_output[task_name][sub_name][out_name]:
                            recurrent_output[task_name][sub_name][out_name][layer_name] = []
                        recurrent_output[task_name][sub_name][out_name][layer_name].append(layer_value)
                else:
                    recurrent_output[task_name][sub_name][out_name].append(out_value)


def concat_reccurent_output(output_dict: Dict[str, Dict[str, Dict[str, Any]]],
                            recurrent_output: Dict[str, Dict[str, Dict[str, List]]]):
    for task_name, task_output in recurrent_output.items():
        for sub_name, sub_output in task_output.items():
            for out_name, out_value in sub_output.items():
                if isinstance(out_value, dict):
                    for layer_name, layer_value in out_value.items():
                        out_stack = torch.stack(layer_value, dim=1)
                        out_stack = flatten_sequential_data(out_stack)
                        output_dict[task_name][sub_name][out_name][layer_name] = out_stack
                else:
                    out_stack = torch.stack(out_value, dim=1)
                    out_stack = flatten_sequential_data(out_stack)
                    output_dict[task_name][sub_name][out_name] = out_stack


def get_last_decoder_layer_output(pred_dict):
    new_pred_dict = {}
    for task_name, task_output in pred_dict.items():
        if isinstance(task_output, list):
            # we only use output of the last decoder layer
            new_pred_dict[task_name] = task_output[-1]
        elif isinstance(task_output, dict):
            new_pred_dict[task_name] = task_output[list(task_output.keys())[-1]]
        else:
            new_pred_dict[task_name] = task_output
    return new_pred_dict


def get_data_for_eval(pred_dict, gt_dict, valid_dict, mask_dict):
    eval_pred_dict = {}
    eval_gt_dict = {}
    eval_valid_dict = {}
    eval_mask_dict = {}
    for task_name in pred_dict:
        eval_pred_dict[task_name] = list(pred_dict[task_name]['preds'].values())
        if task_name == 'map' and 'map_seg' in pred_dict['map']['extra_outs_dict']:
            eval_pred_dict['map_seg'] = pred_dict[task_name]['extra_outs_dict']['map_seg']
        if gt_dict is not None:
            if task_name == 'freespace':
                eval_gt_dict[task_name] = {}
                for key_name in gt_dict[task_name].keys():
                    eval_gt_dict[task_name][key_name] = gt_dict[task_name][key_name]
            else:
                eval_gt_dict[task_name] = gt_dict[task_name]['label']
                if task_name == 'map' and 'gt_output_seg' in gt_dict[task_name]:
                    eval_gt_dict['map_seg'] = gt_dict[task_name]['gt_output_seg']
        if valid_dict is not None:
            eval_valid_dict[task_name] = valid_dict[task_name]['valid']
        eval_mask_dict[task_name] = mask_dict[task_name]['mask']
    return eval_pred_dict, eval_gt_dict, eval_valid_dict, eval_mask_dict


def get_data_for_infer(pred_dict):
    infer_pred_dict = {}
    for task_name in pred_dict:
        infer_pred_dict[task_name] = list(pred_dict[task_name]['preds'].values())
    return infer_pred_dict


def select_data_dict_by_idx(data_dict, idx):
    result = {}
    for name, data in data_dict.items():
        if isinstance(data, dict):  # for freespace_gt
            result[name] = select_data_dict_by_idx(data, idx)
        else:
            if isinstance(data, list):
                cur_data = data[-1]  # for multi decoder layers
            else:
                cur_data = data
            result[name] = cur_data[idx, ...].detach().cpu().numpy()
    return result
