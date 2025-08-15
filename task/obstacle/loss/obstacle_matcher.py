import torch
from torch import nn
from scipy.optimize import linear_sum_assignment


class ObstacleHungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network

    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    def __init__(self, attributes):
        super().__init__()
        self.cls_range = attributes['ObstacleCategory'].hm_range
        self.ctr_range = attributes['ObstacleCtr'].hm_range

        self.cls_weight = attributes['ObstacleCategory'].loss_weight
        self.ctr_weight = attributes['ObstacleCtr'].loss_weight

        self.match_size = False
        if self.match_size:
            self.size_range = attributes['ObstacleSize'].hm_range
            self.size_weight = attributes['ObstacleSize'].loss_weight

    @torch.no_grad()
    def forward(self, outputs, targets, target_sizes):
        num_boxes = sum(target_sizes)
        if num_boxes == 0:
            return None

        bs, num_queries = outputs.shape[:2]  # bs,nq,c
        # We flatten to compute the cost matrices in a batch
        outputs_flatten = outputs.flatten(0, 1)  # bs*nq, c
        outputs_cls_prob = outputs_flatten[:, self.cls_range].sigmoid()
        outputs_ctr = outputs_flatten[:, self.ctr_range]

        class_onehot = targets[:, self.cls_range]
        target_class_ids = torch.argmax(class_onehot, dim=1)
        target_ctr = targets[:, self.ctr_range]

        # Compute the classification cost by focal loss
        alpha = 0.25
        gamma = 2.0
        neg_cost_class = (1 - alpha) * (outputs_cls_prob ** gamma) * (-(1 - outputs_cls_prob + 1e-8).log())
        pos_cost_class = alpha * ((1 - outputs_cls_prob) ** gamma) * (-(outputs_cls_prob + 1e-8).log())
        cost_cls = pos_cost_class[:, target_class_ids] - neg_cost_class[:, target_class_ids]

        # Compute the L1 cost
        cost_ctr = torch.cdist(outputs_ctr, target_ctr, p=1)

        # Final cost matrix
        cost_matrix = self.cls_weight * cost_cls + self.ctr_weight * cost_ctr
        if self.match_size:
            outputs_size = outputs_flatten[:, self.size_range]
            target_size = targets[:, self.size_range]
            cost_size = torch.cdist(outputs_size, target_size, p=1)
            cost_matrix += self.size_weight * cost_size
        cost_matrix = cost_matrix.view(bs, num_queries, -1).cpu()

        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(cost_matrix.split(target_sizes, -1))]
        indices = [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]
        return indices
