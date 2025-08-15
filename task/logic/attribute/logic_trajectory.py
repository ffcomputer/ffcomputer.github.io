import torch
import torch.nn.functional as F
import numpy as np
from task.base.base_attribute import BaseAttribute
from task.base.builder import ATTRIBUTE
from task.base.builder import LOSS
from task.map.loss.map_loss_util import GeometricLoss
from scipy.stats import norm
from task.base.util.head_util import img_to_vcs, vcs_to_img

import matplotlib.pyplot as plt


@ATTRIBUTE.register()
class LogicWaypointAttribute(BaseAttribute):
    def __init__(self, task_config, attr_config):
        super().__init__(task_config, attr_config)
        self.num_future_frames = attr_config['num_future_frames']
        self.num_trajectories = attr_config['num_logic_trajectories']
        self.alpha_class = attr_config['alpha_class'] if 'alpha_class' in attr_config else 1.0
        self.loss_names = ['logic_waypoint_loss']

        loss_class_name = attr_config['loss_class']
        loss_class = LOSS.get(loss_class_name)
        self.loss_func = loss_class(self.num_trajectories, self.num_future_frames, self.alpha_class, attr_config)


    def set_points(self, states, frame_id, vector, mask, valid=1.):
        vector[self.hm_range[2 * frame_id]] = states[0]  # X
        vector[self.hm_range[2 * frame_id + 1]] = states[1]  # Y
        mask[self.hm_range[2 * frame_id]] = valid
        mask[self.hm_range[2 * frame_id + 1]] = valid

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        if is_gt:
            mask = extra_args['mask']
            gt_states = vector
            output['trajectory_X'] = []
            output['trajectory_Y'] = []
            for i in range(self.num_future_frames):
                x = gt_states[i, 0] if mask[0, i, 0] else -999
                y = gt_states[i, 1] if mask[0, i, 0] else -999
                output['trajectory_X'].append(float(x))
                output['trajectory_Y'].append(float(y))
        else:
            pred_outs = vector[:, self.hm_range]
            pred_outs = np.reshape(pred_outs, newshape=(self.num_trajectories, self.num_future_frames * 4 + 1))
            conf = pred_outs[:, -1]
            output['trajectory_conf'] = softmax(np.array(conf))
            output['num_trajectories'] = self.num_trajectories
            pred_states = pred_outs[:, :2 * self.num_future_frames*2].reshape(-1, 2 * self.num_future_frames, 2)[:, 1::2,:]
            # pred_states = img_to_vcs(pred_states, self.vcs_range)
            for traj_idx in range(self.num_trajectories):
                output['trajectory_X_%d' % traj_idx] = []
                output['trajectory_Y_%d' % traj_idx] = []
                for j in range(self.num_future_frames):
                    x = pred_states[traj_idx, j][0]
                    y = pred_states[traj_idx, j][1]
                    output['trajectory_X_%d' % traj_idx].append(float(x))
                    output['trajectory_Y_%d' % traj_idx].append(float(y))

    def loss(self, preds, trues, masks, extra_args=None):
        # outputs
        prediction_outputs = preds.reshape(preds.shape[0], self.num_trajectories, -1)  # N,m,(1+pred_frames*4)

        # loss
        loss_dict = self.loss_func(prediction_outputs, trues, masks, extra_args)
        loss_dict_final = {"logic_waypoint_loss": self.loss_weight * loss_dict['loss']}
        loss_dict.pop('loss')
        loss_dict_final.update(loss_dict)
        return loss_dict_final

def softmax(x):
    if x.ndim == 1:
        x = x - np.max(x)
        x = np.exp(x)
        x = x / np.sum(x)
    elif x.ndim == 2:
        x = x - np.max(x, axis=1, keepdims=True)
        x = np.exp(x)
        x = x / np.sum(x, axis=1, keepdims=True)
    else:
        assert False
    return x

def generate_increasing_left_gaussian(n=60, min_val=0.001, max_val=1.0, std=0.3):
    x = np.linspace(-3*std, 0, n)
    cdf_values = norm.cdf(x, loc=0, scale=std)

    normalized = min_val + (max_val - min_val) * (cdf_values / 0.5)

    for i in range(1, n):
        if normalized[i] <= normalized[i-1]:
            normalized[i] = normalized[i-1] + 1e-10 
    return normalized

@LOSS.register()
class LogicDistanceLoss:
    def __init__(self, modes=6, prediction_steps=60, alpha_class=0.1, config=None):
        self.modes = modes
        self.prediction_steps = prediction_steps
        self.alpha_class = alpha_class
        self.cos_loss_weight = 1
        self.vcs_range = config['vcs_range']

        geo_loss_param = config['geo_loss_param']
        self.geo_loss_func = GeometricLoss(
            loss_weight=geo_loss_param['geo_loss_weight'],
            intra_loss_weight=geo_loss_param['intra_loss_weight'],
            inter_loss_weight=geo_loss_param['inter_loss_weight'],
            temporal_loss_weight=geo_loss_param.get('temporal_loss_weight', None)
        )

    def __call__(self, prediction_outputs, targets, masks, extra_args=None):
        prediction_masks = torch.clamp(masks, min=0, max=1)

        # decode gt trajectory
        gt_states = targets
        # decode prediction trajectory
        probs = prediction_outputs[:, :, -1]  # N,m
        xyyawspeed = prediction_outputs[:, :, :self.prediction_steps * 4]  # N,m,4*pred_frames
        x = xyyawspeed[:, :, 0::4]  # N,m,pred_frames
        y = xyyawspeed[:, :, 1::4]  # N,m,pred_frames
        pred_states = torch.stack([x, y], dim=-1)  # N,m,pred_frames,4

        # Compute distances between predictions and ground truth
        avails = prediction_masks.squeeze(-1)  # N,pred_frames --> N,1,pred_frames
        gt_xy = gt_states.unsqueeze(1)
        pred_xy = pred_states[..., :2]  # N,1,pred_frames,2
        prediction_distance = torch.norm(pred_xy - gt_xy, dim=-1) * avails # N, m, pred_frames
        prediction_distance = torch.sum(prediction_distance, dim=-1) # N, m
        best_mode = torch.argmin(prediction_distance, dim=1) # N

        # Compute log probability for the best mode
        prob_contrib = F.cross_entropy(probs, best_mode, reduction='none') # N

        # Compute the norm contribution
        best_mode_prediction = torch.stack([pred_states[i, m] for i, m in enumerate(best_mode)]) # N,pred_frames,2

        norm_contrib = F.smooth_l1_loss(best_mode_prediction, gt_states, reduction='none').sum(-1)

        prob_contrib = prob_contrib.unsqueeze(-1).repeat(1, self.prediction_steps)

        cos_loss = self.pts_cos_loss(best_mode_prediction, gt_states, mask=prediction_masks)

        indices = [[[0], [0]] for _ in range(best_mode_prediction.shape[0])]
        geo_loss = self.geo_loss_func(best_mode_prediction, gt_states, indices, extra_args['temporal_len'], reduction_override='none')
        geo_loss = geo_loss * prediction_masks.flatten()
        l1_loss = ((self.alpha_class * prob_contrib + norm_contrib * 0.5) * prediction_masks[..., 0,:].squeeze(-1))
        mask_valid_num = torch.count_nonzero(prediction_masks) + 1e-8
        result = l1_loss.sum()/mask_valid_num + cos_loss.sum()/mask_valid_num * 0.002 + geo_loss.sum()/mask_valid_num * 0.02
        loss_dict = {
            'loss' : result, #result.sum(),
            'auxiliary_class_loss' : prob_contrib.sum()/mask_valid_num,
            'auxiliary_reg_loss' : norm_contrib.sum()/mask_valid_num * 0.1,
            'auxiliary_geo_loss': geo_loss.sum()/mask_valid_num*0.025,
            'auxiliary_cos_loss': cos_loss.sum()/mask_valid_num* 0.002,
        }
        return loss_dict

    def pts_cos_loss(self, src_polyline, target_polyline, dir_interval=1, mask=None):
        src_polyline_dir = src_polyline[:, dir_interval:, :] - src_polyline[:, :-dir_interval, :]
        taget_polyline_dir = target_polyline[:, dir_interval:, :] - target_polyline[:, :-dir_interval, :]

        N, num_dir, _ = src_polyline_dir.shape
        tgt_param = target_polyline.new_ones((N, num_dir))
        tgt_param = tgt_param.flatten(0)
        loss = F.cosine_embedding_loss(src_polyline_dir.flatten(0, 1),
                                       taget_polyline_dir.flatten(0, 1),
                                       tgt_param, reduction='none')
        loss = loss.view(N, num_dir) * mask[..., 0,:].squeeze(-1)
        return self.cos_loss_weight * (loss.sum() / taget_polyline_dir.shape[0])