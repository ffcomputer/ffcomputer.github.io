import torch.nn.functional as F
from task.base.base_loss import BaseLoss
from task.base.builder import LOSS


@LOSS.register()
class PlanningLoss(BaseLoss):
    def __init__(self, attributes, config):
        super().__init__(attributes, config)
        self.task_config = config['Task']['planning']
        self.sync_num_instance = self.task_config['sync_num_instance']

    def loss(self, preds, trues, valids, masks, extra_args):
        losses = {}
        num_decoder_layers = len(preds)
        for lvl in range(num_decoder_layers):
            for _, attr_obj in self.attributes.items():
                layer_key = 'layer_%d' % lvl
                attr_loss = attr_obj.loss(preds[layer_key], trues, masks, valids, extra_args)
                for attr_loss_k, attr_loss_v in attr_loss.items():
                    losses[attr_loss_k + '_decoder' + str(lvl)] = attr_loss_v
        return losses
