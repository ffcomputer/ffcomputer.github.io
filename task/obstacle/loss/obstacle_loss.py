import torch
from task.base.base_loss import BaseLoss
from task.obstacle.loss.obstacle_matcher import ObstacleHungarianMatcher
from task.base.util.loss_util import get_src_permutation_idx
from task.base.util.loss_util import get_num_of_real_obj
from task.base.util.loss_util import reduce_mean
from task.base.builder import LOSS


@LOSS.register()
class ObstacleLoss(BaseLoss):
    def __init__(self, attributes, config):
        super().__init__(attributes, config)

        self.task_config = config['Task']['obstacle']
        self.sync_num_instance = self.task_config['sync_num_instance']
        self.loss_matcher = ObstacleHungarianMatcher(attributes)
        self.num_classes = len(self.task_config["category_dict"])
        self.hm_range_dict = {}
        for attr_name, attr_obj in self.attributes.items():
            self.hm_range_dict[attr_name] = attr_obj.hm_range

    def loss(self, preds, trues, valids, masks, extra_args):
        targets, target_sizes, num_boxes = self.preprocess_targets(trues)
        if self.sync_num_instance:
            sync_num_boxes = reduce_mean(trues.new_tensor([num_boxes]))
        else:
            sync_num_boxes = num_boxes

        losses = {}
        num_decoder_layers = len(preds)
        for lvl in range(num_decoder_layers):
            layer_key = 'layer_%d' % lvl
            indices = self.loss_matcher(preds[layer_key], targets, target_sizes)
            if num_boxes == 0:
                for _, attr_obj in self.attributes.items():
                    for attr_loss_k in attr_obj.loss_names:
                        losses[attr_loss_k + '_decoder' + str(lvl)] = (
                                preds[layer_key].sum() * 0.0
                        )
                continue

            src_permutation_idx = get_src_permutation_idx(indices)
            attr_extra_args = {'src_permutation_idx': src_permutation_idx, 'hm_range_dict': self.hm_range_dict}
            for _, attr_obj in self.attributes.items():
                attr_loss = attr_obj.loss(
                    preds[layer_key],
                    trues,
                    masks,
                    indices,
                    sync_num_boxes,
                    attr_extra_args
                )
                for attr_loss_k, attr_loss_v in attr_loss.items():
                    losses[attr_loss_k + '_decoder' + str(lvl)] = attr_loss_v

        return losses

    @staticmethod
    def preprocess_targets(trues):
        target_sizes = []
        target_list = []
        for labels_per_img in trues:
            num_of_real_obj = get_num_of_real_obj(labels_per_img)
            target_sizes.append(num_of_real_obj)
            if num_of_real_obj == 0:
                continue
            real_labels_per_img = labels_per_img[:num_of_real_obj]
            target_list.append(real_labels_per_img)

        num_boxes = sum(target_sizes)
        if num_boxes == 0:
            return None, target_sizes, num_boxes
        targets = torch.cat(target_list, dim=0)
        return targets, target_sizes, num_boxes
