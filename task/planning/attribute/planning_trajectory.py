import torch
import logging
import torch.nn.functional as F
import numpy as np
from task.base.base_attribute import BaseAttribute
from task.base.builder import ATTRIBUTE
from task.base.builder import LOSS


@ATTRIBUTE.register()
class PlanningWaypointAttribute(BaseAttribute):
    def __init__(self, task_config, attr_config):
        super().__init__(task_config, attr_config)
        self.num_future_frames = attr_config['num_future_frames']
        self.num_trajectories = attr_config['num_planning_trajectories']
        self.alpha_class = attr_config['alpha_class'] if 'alpha_class' in attr_config else 1.0
        assert self.hm_number == (1 + self.num_future_frames * 4)
        self.loss_names = ['planning_waypoint_loss']
        if 'loss_class' in attr_config:
            loss_class_name = attr_config['loss_class']
            loss_class = LOSS.get(loss_class_name)
            self.loss_func = loss_class(self.num_trajectories, self.num_future_frames, self.alpha_class)
        else:
            self.loss_func = MTPLoss(self.num_trajectories, self.num_future_frames, self.alpha_class)
        if 'with_speed' in attr_config:
            self.with_speed = attr_config['with_speed']
        else:
            self.with_speed = False

    def set_points(self, states, frame_id, vector, mask, valid=1.):
        vector[self.hm_range[4 * frame_id]] = states[0]  # X
        vector[self.hm_range[4 * frame_id + 1]] = states[1]  # Y
        vector[self.hm_range[4 * frame_id + 2]] = states[2]  # yaw
        vector[self.hm_range[4 * frame_id + 3]] = states[3]  # speed
        mask[self.hm_range[4 * frame_id]] = valid
        mask[self.hm_range[4 * frame_id + 1]] = valid
        mask[self.hm_range[4 * frame_id + 2]] = valid
        mask[self.hm_range[4 * frame_id + 3]] = valid

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        if is_gt:
            mask = extra_args['mask'][self.hm_range[:4 * self.num_future_frames]]
            gt_states = vector[self.hm_range[:4 * self.num_future_frames]]
            output['trajectory_X'] = []
            output['trajectory_Y'] = []
            for i in range(self.num_future_frames):
                x = gt_states[4 * i] if mask[4 * i] else -999
                y = gt_states[4 * i + 1] if mask[4 * i + 1] else -999
                output['trajectory_X'].append(float(x))
                output['trajectory_Y'].append(float(y))
        else:
            pred_outs = vector[:, self.hm_range]
            pred_outs = np.reshape(pred_outs, newshape=(self.num_trajectories, self.num_future_frames * 4 + 1))
            conf = pred_outs[:, -1]
            output['trajectory_conf'] = softmax(np.array(conf))
            output['num_trajectories'] = self.num_trajectories
            pred_states = pred_outs[:, :4 * self.num_future_frames]
            for traj_idx in range(self.num_trajectories):
                output['trajectory_X_%d' % traj_idx] = []
                output['trajectory_Y_%d' % traj_idx] = []
                for j in range(self.num_future_frames):
                    x = pred_states[traj_idx, 4 * j]
                    y = pred_states[traj_idx, 4 * j + 1]
                    output['trajectory_X_%d' % traj_idx].append(float(x))
                    output['trajectory_Y_%d' % traj_idx].append(float(y))

    def loss(self, preds, trues, masks, valids, extra_args):
        gt_hm_range = self.hm_range[:4 * self.num_future_frames]

        # gt
        target_prediction = trues[:, gt_hm_range]  # N,pred_frames,2
        prediction_masks = masks[:, gt_hm_range]  # N,pred_frames
        prediction_masks = prediction_masks[:, 0::4]  # N,pred_frames

        # outputs
        prediction_outputs = preds.reshape(preds.shape[0], self.num_trajectories, -1)  # N,m,(1+pred_frames*4)

        # loss
        loss_dict = self.loss_func(prediction_outputs, target_prediction, prediction_masks, valids, extra_args)
        loss_dict_final = {"planning_waypoint_loss": self.loss_weight * loss_dict['loss']}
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

@LOSS.register()
class TrajectoryDistanceWithSpeedLoss:
    def __init__(self, modes=6, prediction_steps=60, alpha_class=0.1):
        self.modes = modes
        self.prediction_steps = prediction_steps
        self.alpha_class = alpha_class
        self.alpha_speed = 1.0
        self.alpha_points = 1.0

    def __call__(self, prediction_outputs, targets, prediction_masks, valids=None, extra_args={}):
        """
        Compute the loss between predicted and expected data.
        :param prediction_outputs: Tensor of shape (N, M, 4*pred_frames+1) containing predicted states and mode probabilities,
                                 where N is batch size, M is number of modes, last dim contains x,y,yaw,speed and mode probability
        :param targets: Tensor of shape (N, pred_frames*4) containing ground truth trajectories,
                       where each row alternates between x,y,yaw,speed
        :param prediction_masks: Tensor of shape (N, pred_frames) containing binary masks for valid prediction steps
        :return: Scalar loss value combining classification and regression losses
        """

        # decode gt trajectory
        gt_x = targets[:, 0::4]  # N,pred_frames
        gt_y = targets[:, 1::4]  # N,pred_frames
        gt_speed = targets[:, 3::4]  # N,pred_frames
        gt_states = torch.stack([gt_x, gt_y], dim=-1)  # N,pred_frames,2

        # decode prediction trajectory
        probs = prediction_outputs[:, :, -1]  # N,m
        xyyawspeed = prediction_outputs[:, :, :self.prediction_steps * 4]  # N,m,4*pred_frames
        x = xyyawspeed[:, :, 0::4]  # N,m,pred_frames
        y = xyyawspeed[:, :, 1::4]  # N,m,pred_frames
        # yaw = xyyawspeed[:, :, 2::4]  # N,m,pred_frames
        pred_speed = xyyawspeed[:, :, 3::4]  # N,m,pred_frames
        pred_states = torch.stack([x, y], dim=-1)  # N,m,pred_frames,4

        # Compute distances between predictions and ground truth
        avails = prediction_masks.unsqueeze(1)  # N,pred_frames --> N,1,pred_frames
        gt_xy = gt_states[..., :2].unsqueeze(1)  # N,1,pred_frames,2
        pred_xy = pred_states[..., :2]  # N,1,pred_frames,2
        prediction_distance = torch.norm(pred_xy - gt_xy, dim=-1) * avails # N, m, pred_frames
        prediction_distance = torch.sum(prediction_distance, dim=-1) # N, m
        best_mode = torch.argmin(prediction_distance, dim=1) # N

        # Compute log probability for the best mode
        # scores = F.softmax(probs, dim=-1) # N,m
        prob_contrib = F.cross_entropy(probs, best_mode, reduction='none') # N

        # Compute the norm contribution
        best_mode_prediction = torch.stack([pred_states[i, m] for i, m in enumerate(best_mode)]) # N,pred_frames,2
        norm_contrib = F.smooth_l1_loss(best_mode_prediction, gt_states, reduction='none').sum(-1)

        # speed loss
        best_mode_prediction_speed = torch.stack([pred_speed[i, m] for i, m in enumerate(best_mode)]) # N,pred_frames,2
        speed_loss = F.smooth_l1_loss(best_mode_prediction_speed, gt_speed, reduction='none').sum(-1)

        # Final loss
        prob_contrib = prob_contrib.unsqueeze(-1).repeat(1, self.prediction_steps)
        speed_loss = speed_loss.unsqueeze(-1).repeat(1, self.prediction_steps)
        result = (self.alpha_class * prob_contrib + \
                      self.alpha_points * norm_contrib + \
                      self.alpha_speed * speed_loss) * prediction_masks
        # startswith auxiliary_ not backword
        loss_dict = {
            'loss' : result.mean(), #result.sum(),
            'auxiliary_class_loss' : prob_contrib.mean(),
            'auxiliary_reg_loss' : norm_contrib.mean(),
            'auxiliary_speed_loss' : speed_loss.mean()
        }
        return loss_dict

@LOSS.register()
class TrajectoryDistanceLoss:
    def __init__(self, modes=6, prediction_steps=60, alpha_class=0.1):
        self.modes = modes
        self.prediction_steps = prediction_steps
        self.alpha_class = alpha_class
        self.alpha_navi_direction = 0.1
        self.use_navi_direction_loss = False
        self.use_navi_mask = True

    def get_direction_loss(self, best_mode_prediction, navi_info, navi_valids):
        bs, num_point, dim = best_mode_prediction.shape
        navi_mask = (navi_info[:, :, 2] == 1)
        direction_loss = [torch.tensor(0.0, device=best_mode_prediction.device)]
        for i in range(bs):
            if navi_valids[i] != 1:
                continue
            prediction_traj = best_mode_prediction[i]
            pred_vec = prediction_traj[-1, :] - prediction_traj[-2, :]
            navi_traj = navi_info[i][:, :2][navi_mask[i]] * 100
            if len(navi_traj) == 0:
                continue
            navi_vec = navi_traj[-1, :] - navi_traj[-2, :]
            pred_norm = pred_vec / (pred_vec.norm(dim=-1, keepdim=True) + 1e-6)
            navi_norm = navi_vec / (navi_vec.norm(dim=-1, keepdim=True) + 1e-6)
            cos_sim = (pred_norm * navi_norm.unsqueeze(0)).sum(dim=-1)
            loss = 1 - cos_sim.mean()
            direction_loss.append(loss)
        mean_loss = torch.mean(torch.stack(direction_loss))
        return mean_loss

    def __call__(self, prediction_outputs, targets, prediction_masks, valids=None, extra_args={}):
        """
        Compute the loss between predicted and expected data.
        :param prediction_outputs: Tensor of shape (N, M, 4*pred_frames+1) containing predicted states and mode probabilities,
                                 where N is batch size, M is number of modes, last dim contains x,y,yaw,speed and mode probability
        :param targets: Tensor of shape (N, pred_frames*4) containing ground truth trajectories,
                       where each row alternates between x,y,yaw,speed
        :param prediction_masks: Tensor of shape (N, pred_frames) containing binary masks for valid prediction steps
        :return: Scalar loss value combining classification and regression losses
        """
        # decode gt trajectory
        gt_x = targets[:, 0::4]  # N,pred_frames
        gt_y = targets[:, 1::4]  # N,pred_frames
        gt_states = torch.stack([gt_x, gt_y], dim=-1)  # N,pred_frames,2

        # decode prediction trajectory
        probs = prediction_outputs[:, :, -1]  # N,m
        xyyawspeed = prediction_outputs[:, :, :self.prediction_steps * 4]  # N,m,4*pred_frames
        x = xyyawspeed[:, :, 0::4]  # N,m,pred_frames
        y = xyyawspeed[:, :, 1::4]  # N,m,pred_frames
        # yaw = xyyawspeed[:, :, 2::4]  # N,m,pred_frames
        # speed = xyyawspeed[:, :, 3::4]  # N,m,pred_frames
        pred_states = torch.stack([x, y], dim=-1)  # N,m,pred_frames,4

        # Compute distances between predictions and ground truth
        avails = prediction_masks.unsqueeze(1)  # N,pred_frames --> N,1,pred_frames
        gt_xy = gt_states[..., :2].unsqueeze(1)  # N,1,pred_frames,2
        pred_xy = pred_states[..., :2]  # N,1,pred_frames,2
        prediction_distance = torch.norm(pred_xy - gt_xy, dim=-1) * avails # N, m, pred_frames
        prediction_distance = torch.sum(prediction_distance, dim=-1) # N, m
        best_mode = torch.argmin(prediction_distance, dim=1) # N

        # Compute log probability for the best mode
        # scores = F.softmax(probs, dim=-1) # N,m
        prob_contrib = F.cross_entropy(probs, best_mode, reduction='none') # N

        # Compute the norm contribution
        best_mode_prediction = torch.stack([pred_states[i, m] for i, m in enumerate(best_mode)]) # N,pred_frames,2
        norm_contrib = F.smooth_l1_loss(best_mode_prediction, gt_states, reduction='none').sum(-1)

        # Final loss
        prob_contrib = prob_contrib.unsqueeze(-1).repeat(1, self.prediction_steps)
        result = (self.alpha_class * prob_contrib + norm_contrib) * prediction_masks
        # startswith auxiliary_ not backword
        if valids is not None and self.use_navi_mask:
            result = result.mean(dim=1)
            result = result * valids
        batch_size = result.shape[0]
        valid_num = torch.sum(valids).item()
        if 0 < valid_num < batch_size:
            loss = result.sum() / valid_num
        loss = result.mean()
        if 'navi_info' in extra_args and self.use_navi_direction_loss:
            navi_info = extra_args['navi_info']
            if navi_info.ndim == 4:
                b, t, p, dim = navi_info.shape
                navi_info = navi_info.reshape(b*t, p, dim)
            direction_loss = self.get_direction_loss(best_mode_prediction, navi_info, valids)
            loss = loss + self.alpha_navi_direction * direction_loss
        loss_dict = {
            'loss' : loss,
            'auxiliary_class_loss' : prob_contrib.mean(),
            'auxiliary_reg_loss' : norm_contrib.mean()
        }
        return loss_dict

# Multimodal Trajectory Predictions for Autonomous Driving using Deep Convolutional Networks
# https://arxiv.org/pdf/1809.10732
@LOSS.register()
class MTPLoss:
    def __init__(self, modes=6, prediction_steps=60, alpha_class=1.0):
        self.modes = modes
        self.prediction_steps = prediction_steps
        self.alpha_class = alpha_class

    def __call__(self, prediction_outputs, targets, prediction_masks, valids=None, extra_args={}):
        """
        Compute the loss between predicted and expected data.
        :param prediction_outputs: Tensor of shape (N, M, 4*pred_frames+1) containing predicted states and mode probabilities,
                                 where N is batch size, M is number of modes, last dim contains x,y,yaw,speed and mode probability
        :param targets: Tensor of shape (N, pred_frames*4) containing ground truth trajectories,
                       where each row alternates between x,y,yaw,speed
        :param prediction_masks: Tensor of shape (N, pred_frames) containing binary masks for valid prediction steps
        :return: Scalar loss value combining classification and regression losses
        """

        # decode gt trajectory
        gt_x = targets[:, 0::4]  # N,pred_frames
        gt_y = targets[:, 1::4]  # N,pred_frames
        gt_yaw = targets[:, 2::4]  # N,pred_frames
        gt_speed = targets[:, 3::4]  # N,pred_frames
        gt_yaw_sin = torch.sin(gt_yaw)
        gt_yaw_cos = torch.cos(gt_yaw)
        gt_states = torch.stack([gt_x, gt_y, gt_yaw_sin, gt_yaw_cos, gt_speed], dim=-1)  # N,pred_frames,5

        # decode prediction trajectory
        probs = prediction_outputs[:, :, -1]  # N,m
        xyyawspeed = prediction_outputs[:, :, :self.prediction_steps * 4]  # N,m,4*pred_frames
        x = xyyawspeed[:, :, 0::4]  # N,m,pred_frames
        y = xyyawspeed[:, :, 1::4]  # N,m,pred_frames
        yaw = xyyawspeed[:, :, 2::4]  # N,m,pred_frames
        pred_yaw_sin = torch.sin(yaw)
        pred_yaw_cos = torch.cos(yaw)
        speed = xyyawspeed[:, :, 3::4]  # N,m,pred_frames
        pred_states = torch.stack([x, y, pred_yaw_sin, pred_yaw_cos, speed], dim=-1)  # N,m,pred_frames,5

        # Compute distances between predictions and ground truth
        avails = prediction_masks.unsqueeze(1)  # N,pred_frames --> N,1,pred_frames
        gt_xy = gt_states[..., :2].unsqueeze(1)  # N,1,pred_frames,2
        pred_xy = pred_states[..., :2]  # N,1,pred_frames,2
        prediction_distance = torch.norm(pred_xy - gt_xy, dim=-1) * avails # N, m, pred_frames
        prediction_distance = torch.sum(prediction_distance, dim=-1) # N, m
        best_mode = torch.argmin(prediction_distance, dim=1) # N

        # Compute log probability for the best mode
        scores = F.softmax(probs, dim=-1) # N,m
        prob_contrib = F.cross_entropy(scores, best_mode, reduction='none') # N

        # Compute the norm contribution
        best_mode_prediction = torch.stack([pred_states[i, m] for i, m in enumerate(best_mode)]) # N,pred_frames,2
        norm_contrib = F.smooth_l1_loss(best_mode_prediction, gt_states, reduction='none').sum(-1) # N,pred_frames

        # Final loss
        prob_contrib = prob_contrib.unsqueeze(-1).repeat(1, self.prediction_steps)
        result = (self.alpha_class * prob_contrib + norm_contrib) * prediction_masks # N,pred_frames
        loss_dict = {
            'loss' : result.mean(), #result.sum(),
            'auxiliary_class_loss' : prob_contrib.mean(),
            'auxiliary_reg_loss' : norm_contrib.mean()
        }
        return loss_dict