import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleLoss(nn.Module):
    def __init__(self, pos_weight, loss_weight):
        super().__init__()
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.Tensor([pos_weight]))
        self.loss_weight = loss_weight

    def forward(self, pred, target):
        loss = self.loss_fn.to(pred.device)(pred, target)
        return self.loss_weight * loss


class SegmentationLoss(nn.Module):
    def __init__(self, task_config):
        super().__init__()
        self.aux_seg = task_config['head'].get('aux_seg', None)
        self.output_seg = task_config['head'].get('output_seg', None)
        assert self.aux_seg is not None or self.output_seg is not None
        if 'bev_seg' in self.aux_seg:
            bev_seg_loss_config = self.aux_seg['bev_seg']['loss']
            self.seg_loss = SimpleLoss(**bev_seg_loss_config)

        if 'pv_seg' in self.aux_seg:
            pv_seg_loss_config = self.aux_seg['pv_seg']['loss']
            self.pv_seg_loss = SimpleLoss(**pv_seg_loss_config)

        if self.output_seg is not None:
            self.map_loss = InstanceSegmentationLoss(self.output_seg)

    def forward(self, preds_dict, gt_dict, valid_dict):
        losses = {}
        valid = valid_dict['valid'].type(torch.bool)
        if 'bev_seg' in self.aux_seg:
            bev_seg_output = preds_dict['bev_seg_output']
            gt_bev_seg_mask = gt_dict['gt_bev_seg_mask']
            losses['bev_seg_loss'] = self.seg_loss(bev_seg_output[valid], gt_bev_seg_mask[valid]) if torch.any(
                valid) else bev_seg_output.sum() * 0

        if 'pv_seg' in self.aux_seg:
            gt_pv_seg_mask = gt_dict['gt_pv_seg_mask']
            pv_seg_loss = {}
            for extra_args_key, extra_args_value in preds_dict.items():
                if extra_args_key.startswith('pv_seg_output_'):
                    camera_name = extra_args_key.replace('pv_seg_output_', '')
                    pv_seg_loss[camera_name] = self.pv_seg_loss(extra_args_value[valid],
                                                                gt_pv_seg_mask[camera_name][valid]) if torch.any(
                        valid) else extra_args_value.sum() * 0
            losses['pv_seg_loss'] = torch.stack(list(pv_seg_loss.values())).mean()

        if self.output_seg is not None:
            map_losses = self.map_loss(preds_dict['map_seg'], gt_dict['gt_output_seg'], valid_dict)
            losses.update(map_losses)

        return losses


class InstanceSegmentationLoss(nn.Module):
    def __init__(self, seg_config):
        super().__init__()
        self.seg_config = seg_config
        self.cls_range = seg_config['cls_range']
        self.offset_range = seg_config['offset_range']
        self.instance_range = seg_config['instance_range']
        self.segmentation_loss = SimpleLoss(pos_weight=seg_config['loss']['pos_weight'],
                                            loss_weight=seg_config['loss']['cls_weight'])
        if len(self.offset_range) > 0:
            self.offset_loss = nn.L1Loss(reduction='mean')
            self.offset_weight = seg_config['loss']['offset_weight']
        if len(self.instance_range) > 0:
            self.instance_loss = DiscriminativeLoss()
            self.ins_weight = seg_config['loss']['ins_weight']

    def forward(self, pred, gt, valid_dict):
        losses = {}
        valid = valid_dict['valid'].type(torch.bool)
        seg_loss = self.segmentation_loss(pred[valid][:, self.cls_range, ...],
                                          gt[valid][:, self.cls_range, ...]) if torch.any(
            valid) else pred[:, self.cls_range, ...].sum() * 0
        losses['fs_map_seg_loss'] = seg_loss

        if len(self.offset_range) > 0:
            cls_mask = gt[valid][:, self.cls_range, ...] == 1
            if cls_mask.any():
                bs, _, h, w = cls_mask.shape
                cls_mask, _ = torch.max(cls_mask, dim=1)
                cls_mask = cls_mask.unsqueeze(1).expand(-1, 2, -1, -1).reshape(bs, len(self.offset_range), h, w)
                offset_loss = self.offset_loss(pred[valid][:, self.offset_range, ...][cls_mask],
                                               gt[valid][:, self.offset_range, ...][cls_mask])
            else:
                offset_loss = pred[:, self.offset_range, ...].sum() * 0
            losses['fs_map_offset_loss'] = offset_loss * self.offset_weight

        if len(self.instance_range) > 0:
            if torch.any(valid):
                instance_embed = pred[valid][:, self.instance_range, ...]  # bs,embed_dim,h,w
                instance_embed = instance_embed.permute(0, 2, 3, 1).contiguous()  # bs,h,w,embed_dim
                ins_loss = self.instance_loss(instance_embed, gt[:, -1:, ...][valid])
            else:
                ins_loss = pred[:, self.instance_range, ...].sum() * 0
            losses['fs_map_ins_loss'] = ins_loss * self.ins_weight
        return losses


class DiscriminativeLoss(nn.Module):
    def __init__(
            self,
            delta_var=0.5,
            delta_dist=1.5,
            weight_var=1.0,
            weight_dist=1.0,
            weight_reg=0.001
    ):
        super().__init__()
        self.delta_var = delta_var
        self.delta_dist = delta_dist
        self.weight_var = weight_var
        self.weight_dist = weight_dist
        self.weight_reg = weight_reg

    def forward(self, embeddings: torch.Tensor, instance_ids: torch.Tensor):
        device = embeddings.device
        B, H, W, C = embeddings.shape
        pull_loss = 0.0
        push_loss = 0.0
        reg_loss = 0.0
        num_valid_images = 0

        for b in range(B):
            embed_b = embeddings[b].view(-1, C)
            ids_b = instance_ids[b].view(-1)
            unique_ids = ids_b.unique()
            unique_ids = unique_ids[unique_ids != 0]  # 0 is background
            if len(unique_ids) < 1:
                continue

            # compute centers for each instance
            centers = []
            valid_inst = 0
            for inst_id in unique_ids:
                mask = (ids_b == inst_id)
                if mask.any():
                    inst_embed = embed_b[mask]  # [N_inst, C]
                    centers.append(inst_embed.mean(dim=0))  # [C]
                    valid_inst += 1
            if valid_inst < 1:
                continue
            centers = torch.stack(centers, dim=0)  # [num_inst, C]
            num_inst = centers.size(0)

            # pull loss
            pull = 0.0
            for i, inst_id in enumerate(unique_ids):
                mask = (ids_b == inst_id)
                dist = (embed_b[mask] - centers[i]).norm(dim=1)  # [N_inst]
                pull += torch.mean(F.relu(dist - self.delta_var) ** 2)
            pull /= num_inst
            pull_loss += pull

            # push loss
            if num_inst > 1:
                # pairwise distance
                c1 = centers.unsqueeze(1)  # [num_inst, 1, C]
                c2 = centers.unsqueeze(0)  # [1, num_inst, C]
                dist_centers = (c1 - c2).norm(dim=2)  # [num_inst, num_inst]
                mask_diag = torch.eye(num_inst, device=device).bool()
                dist_centers = dist_centers + mask_diag * 999.0  # set diag to large value
                push_term = F.relu(self.delta_dist - dist_centers) ** 2
                push_loss += torch.sum(push_term) / (num_inst * (num_inst - 1))

            # reg loss
            reg_loss += torch.mean(centers.norm(dim=1))

            num_valid_images += 1

        if num_valid_images < 1:
            return torch.tensor(0.0, device=device, requires_grad=True)

        pull_loss /= num_valid_images
        push_loss /= num_valid_images
        reg_loss /= num_valid_images

        total_loss = (self.weight_var * pull_loss
                      + self.weight_dist * push_loss
                      + self.weight_reg * reg_loss)
        return total_loss
