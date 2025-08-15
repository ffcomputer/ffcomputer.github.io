import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from task.base.base_attribute import BaseAttribute
from task.base.builder import ATTRIBUTE


@ATTRIBUTE.register()
class ObstacleTrajectoryAttribute(BaseAttribute):
    def __init__(self, task_config, attr_config):
        super().__init__(task_config, attr_config)
        self.num_future_frames = attr_config['num_future_frames']
        self.num_trajectories = attr_config['num_trajectories']
        assert self.hm_number == (1 + self.num_future_frames * 8) # (x, y, yaw, speed, s_x, s_y, s_yaw, s_speed)*T + prob
        hm_range_s = self.hm_range[0]
        pred_hm_range_e = hm_range_s + self.hm_number * self.num_trajectories
        self.pred_hm_range = range(hm_range_s, pred_hm_range_e)
        self.loss_names = ['prediction_loss']
        self.loss_func = MixtureOfGaussianNLLLoss(self.num_trajectories, self.num_future_frames)

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        X, Y, Z = label['location']
        track_id = label['track_id']
        track_id_dict = extra_args['track_id_dict']
        track_id_dict[track_id] = {
            'trajectory_pts': np.array([X, Y, Z]),
            'obj_idx': obj_idx
        }

    def set_state(self, xyyawspeed, frame_id, vector, mask, obj_idx):
        vector[obj_idx][self.hm_range[4 * frame_id]] = xyyawspeed[0]  # X
        vector[obj_idx][self.hm_range[4 * frame_id + 1]] = xyyawspeed[1]  # Y
        vector[obj_idx][self.hm_range[4 * frame_id + 2]] = xyyawspeed[2]  # yaw
        vector[obj_idx][self.hm_range[4 * frame_id + 3]] = xyyawspeed[3]  # speed
        mask[obj_idx][self.hm_range[4 * frame_id]] = 1.0
        mask[obj_idx][self.hm_range[4 * frame_id + 1]] = 1.0
        mask[obj_idx][self.hm_range[4 * frame_id + 2]] = 1.0
        mask[obj_idx][self.hm_range[4 * frame_id + 3]] = 1.0

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        if is_gt:
            mask = extra_args['mask'][self.hm_range[:4 * self.num_future_frames]]
            xyyawspeed = vector[self.hm_range[:4 * self.num_future_frames]]
            output['trajectory_X'] = []
            output['trajectory_Y'] = []
            for i in range(self.num_future_frames):
                x = xyyawspeed[4 * i] if mask[4 * i] else -999
                y = xyyawspeed[4 * i + 1] if mask[4 * i + 1] else -999
                output['trajectory_X'].append(float(x))
                output['trajectory_Y'].append(float(y))
        else:
            pred_state = vector[self.pred_hm_range]
            pred_state = np.reshape(pred_state, newshape=(self.num_trajectories, self.num_future_frames * 8 + 1))
            conf = pred_state[:, -1]
            output['trajectory_conf'] = softmax(np.array(conf))
            output['num_trajectories'] = self.num_trajectories
            pred_xyyawspeed = pred_state[:, :8 * self.num_future_frames]
            for traj_idx in range(self.num_trajectories):
                output['trajectory_X_%d' % traj_idx] = []
                output['trajectory_Y_%d' % traj_idx] = []
                for j in range(self.num_future_frames):
                    x = pred_xyyawspeed[traj_idx, 8 * j]
                    y = pred_xyyawspeed[traj_idx, 8 * j + 1]
                    output['trajectory_X_%d' % traj_idx].append(float(x))
                    output['trajectory_Y_%d' % traj_idx].append(float(y))

    def loss(self, preds, trues, masks, indices, num_instance, extra_args: dict):
        if num_instance == 0:
            loss_dict = {self.loss_names[0]: preds.sum() * 0.0}
            return loss_dict

        gt_hm_range = self.hm_range[:4 * self.num_future_frames]
        target_prediction = torch.cat([t[i][:, gt_hm_range] for t, (_, i) in zip(trues, indices)],
                                      dim=0)  # N,pred_frames*4
        prediction_masks = torch.cat([m[i][:, gt_hm_range] for m, (_, i) in zip(masks, indices)],
                                     dim=0)  # N,pred_frames*4
        prediction_masks = prediction_masks[:, 0::4]  # N,pred_frames

        # outputs
        src_permutation_idx = extra_args['src_permutation_idx']
        src_prediction = preds[..., self.pred_hm_range][src_permutation_idx]  # N,(1+c)*m
        prediction_outputs = src_prediction.reshape(src_prediction.shape[0], self.num_trajectories, -1) # # N,m,(1+c)

        # loss
        loss = self.loss_func(prediction_outputs, target_prediction, prediction_masks)
        loss_dict = {self.loss_names[0]: self.loss_weight * loss / num_instance}
        return loss_dict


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


# Multimodal Trajectory Predictions for Autonomous Driving using Deep Convolutional Networks
# https://arxiv.org/pdf/1809.10732
class MTPLoss:
    def __init__(self, modes=6, prediction_steps=60, alpha_class=0.1):
        self.modes = modes
        self.prediction_steps = prediction_steps
        self.alpha_class = alpha_class

    def __call__(self, prediction_outputs, targets, prediction_masks):
        """
        Compute the loss between predicted and expected data.
        :param prediction_outputs: Tensor of shape (N, M, 2*pred_frames+1) containing predicted trajectories and mode probabilities,
                                 where N is batch size, M is number of modes, last dim contains x,y coords and mode probability
        :param targets: Tensor of shape (N, pred_frames*2) containing ground truth trajectories,
                       where each row alternates between x,y coordinates
        :param prediction_masks: Tensor of shape (N, pred_frames) containing binary masks for valid prediction steps
        :return: Scalar loss value combining classification and regression losses
        """

        # decode gt trajectory
        gt_x = targets[:, 0::2]  # N,pred_frames
        gt_y = targets[:, 1::2]  # N,pred_frames
        gt_xy = torch.stack([gt_x, gt_y], dim=-1)  # N,pred_frames,2

        # decode prediction trajectory
        probs = prediction_outputs[:, :, -1]  # N,m
        xy = prediction_outputs[:, :, :self.prediction_steps * 2]  # N,m,2*pred_frames
        x = xy[:, :, 0::2]  # N,m,pred_frames
        y = xy[:, :, 1::2]  # N,m,pred_frames
        pred_xy = torch.stack([x, y], dim=-1)  # N,m,pred_frames,2

        # Compute distances between predictions and ground truth
        avails = prediction_masks.unsqueeze(1)  # N,pred_frames --> N,1,pred_frames
        gt_xy_ = gt_xy.unsqueeze(1)  # N,1,pred_frames,2
        prediction_distance = torch.norm(pred_xy - gt_xy_, dim=-1) * avails # N, m, pred_frames
        prediction_distance = torch.sum(prediction_distance, dim=-1) # N, m
        best_mode = torch.argmin(prediction_distance, dim=1) # N

        # Compute log probability for the best mode
        scores = F.softmax(probs, dim=-1) # N,m
        prob_contrib = F.cross_entropy(scores, best_mode, reduction='none') # N

        # Compute the norm contribution
        best_mode_prediction = torch.stack([pred_xy[i, m] for i, m in enumerate(best_mode)]) # N,pred_frames,2
        norm_contrib = F.smooth_l1_loss(best_mode_prediction, gt_xy, reduction='none').sum([1,2])

        # Final loss
        result = self.alpha_class * prob_contrib + norm_contrib
        return result.sum()


class MixtureOfGaussianNLLLoss(nn.Module):

    def __init__(self,
                 mode=6,
                 prediction_steps=60,
                 eps: float = 1e-6) -> None:
        super(MixtureOfGaussianNLLLoss, self).__init__()
        self.prediction_steps = prediction_steps
        self.eps = eps

    def forward(self,
                prediction_outputs,
                targets,
                prediction_masks) -> torch.Tensor:
        
        probs = prediction_outputs[:, :, -1]  # N,m

        means = prediction_outputs[:, :, :self.prediction_steps * 8]  # N,m,8*pred_frames
        loc_x = means[:, :, 0::8]  # N,m,pred_frames
        loc_y = means[:, :, 1::8]  # N,m,pred_frames
        loc_yaw = means[:, :, 2::8]  # N,m,pred_frames
        loc_speed = means[:, :, 3::8]  # N,m,pred_frames
        scale_x = means[:, :, 4::8]  # N,m,pred_frames
        scale_y = means[:, :, 5::8]  # N,m,pred_frames
        scale_yaw = means[:, :, 5::8]  # N,m,pred_frames
        scale_speed = means[:, :, 7::8]  # N,m,pred_frames

        loc = torch.stack([loc_x, loc_y, loc_yaw, loc_speed], dim=-1)  # N,m,pred_frames,4
        scale = torch.stack([scale_x, scale_y, scale_yaw, scale_speed], dim=-1)  # N,m,pred_frames,4
        scale = torch.exp(scale)  # non-negtive value

        # decode gt trajectory
        gt_x = targets[:, 0::4]  # N,pred_frames
        gt_y = targets[:, 1::4]  # N,pred_frames
        gt_yaw = targets[:, 2::4]  # N,pred_frames
        gt_speed = targets[:, 3::4]  # N,pred_frames
        gt_xyyawspeed = torch.stack([gt_x, gt_y, gt_yaw, gt_speed], dim=-1)  # N,pred_frames,4
        gt_state = torch.unsqueeze(gt_xyyawspeed, 1)  # N,pred_frames,4 --> N,1,pred_frames,4

        # https://github.com/ZikangZhou/QCNet/blob/main/losses/mixture_of_gaussian_nll_loss.py#L24
        nll = F.gaussian_nll_loss(input=loc, target=gt_state, var=scale, full=False, eps=self.eps,
                                   reduction='none')

        avails = prediction_masks[:, None, :, None]  # N,pred_frames --> N,1,pred_frames,1
        nll = (nll * avails).sum(dim=(-2, -1))

        log_pi = F.log_softmax(probs, dim=-1)
        loss = -torch.logsumexp(log_pi - nll, dim=-1)
        return loss.sum()