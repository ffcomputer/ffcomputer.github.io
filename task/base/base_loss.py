import torch.nn as nn


class BaseLoss(nn.Module):
    def __init__(self, attributes, config):
        super().__init__()
        self.attributes = attributes
        self.config = config

    def loss(self, preds, trues, valids, masks, extra_args: dict):
        raise NotImplementedError

    def forward(self, preds_dict, gt_dict, valid_dict, mask_dict, extra_args: dict):
        preds, trues, valids, masks = preds_dict['preds'], gt_dict['label'], valid_dict['valid'], mask_dict['mask']
        return self.loss(preds, trues, valids, masks, extra_args)
