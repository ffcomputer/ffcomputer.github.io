from task.base.builder import LOSS
from task.base.base_loss import BaseLoss
from task.map.loss.map_sparse_loss import SparseLoss
from task.map.loss.map_seg_loss import SegmentationLoss


@LOSS.register()
class MapLoss(BaseLoss):
    def __init__(self, attributes, config):
        super().__init__(attributes, config)

        self.task_config = config['Task']['map']
        self.sync_num_instance = self.task_config['sync_num_instance']
        seg_head_type = self.task_config['head'].get('seg_head_type', 'None')
        self.use_seg_head = seg_head_type.lower() != 'none'
        self.num_polyline = self.task_config['head']['num_polyline']

        self.sparse_loss = SparseLoss(attributes, self.sync_num_instance, config)
        if self.use_seg_head:
            self.seg_loss = SegmentationLoss(self.task_config)

    def loss(self, preds_dict, gt_dict, valid_dict, mask_dict, extra_args):
        losses = {}
        sparse_losses = self.sparse_loss(preds_dict, gt_dict, valid_dict, mask_dict, extra_args)
        losses.update(sparse_losses)
        if self.use_seg_head:
            seg_preds = preds_dict['extra_outs_dict']
            seg_losses = self.seg_loss(seg_preds, gt_dict, valid_dict)
            losses.update(seg_losses)
        return losses

    def forward(self, preds_dict, gt_dict, valid_dict, mask_dict, extra_args: dict):
        return self.loss(preds_dict, gt_dict, valid_dict, mask_dict, extra_args)
