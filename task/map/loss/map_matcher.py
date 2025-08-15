import torch
from torch import nn
from task.base.util.head_util import vcs_to_img, img_to_vcs
from scipy.optimize import linear_sum_assignment
from task.map.loss.map_loss_util import RenderedMaskDiceCost, nms


class MapHungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network

    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    def __init__(self, attributes, inv_smoothness, config):
        super().__init__()
        self.cls_range = attributes['MapCategory'].hm_range
        self.pts_range = attributes['MapPts'].hm_range

        self.cls_weight = attributes['MapCategory'].loss_weight
        pts_total_weight = attributes['MapPts'].loss_weight
        pts_l1_loss_weight = attributes['MapPts'].l1_loss_weight
        self.pts_weight = pts_total_weight * pts_l1_loss_weight

        self.vcs_range = attributes['MapPts'].vcs_range

        if attributes['MapPts'].render_loss_func is not None:
            polygon_class_ids = attributes['MapPts'].polygon_class_ids
            self.render_layer_idxs = attributes['MapPts'].render_layer_idxs
            bev_size = attributes['MapPts'].bev_size
            render_downsample = attributes['MapPts'].render_downsample
            cost_weight = attributes['MapPts'].render_cost_weight
            self.category_dict = attributes['MapPts'].category_dict
            self.render_cost_func = RenderedMaskDiceCost(
                size=[bev_size[0] // render_downsample, bev_size[1] // render_downsample],
                polygon_class_ids=polygon_class_ids, weight=cost_weight,
                inv_smoothness=inv_smoothness, category_dict=self.category_dict
            )
        else:
            self.render_cost_func = None
        self.crosswalk_wide_hm_range = attributes['MapPts'].crosswalk_wide_hm_range
        self.num_polyline = config['Task']['map']['head']['num_polyline']
        if 'distinct_thresh' in config['Task']['map']['head']:
            self.distinct_thresh = torch.tensor(config['Task']['map']['head']['distinct_thresh'])
        else:
            self.distinct_thresh = None

    @staticmethod
    def ordered_pts_l1_cost(gt, pred):
        num_gt, num_orders, num_pts_gt, num_coords_gt = gt.shape
        num_pred, num_pts_pred, num_coords_pred = pred.shape
        assert num_pts_gt == num_pts_pred and num_coords_gt == num_coords_pred

        pred = pred.view(num_pred, -1)  # num_pred, num_pts*num_coords
        gt = gt.flatten(2).view(num_gt * num_orders, -1)  # num_gt*num_orders, num_pts*num_coords

        # if p=1 is too slow, we can use p=2
        cost = torch.cdist(pred, gt, p=1)
        cost = cost.view(num_pred, num_gt, num_orders)
        return cost

    @torch.no_grad()
    def forward(self, outputs, permuted_target_list, target_sizes, extra_args):
        layer_idx = extra_args['layer_idx']

        map_prior_query_mask = extra_args.get('map_prior_query_mask', None)
        if map_prior_query_mask is not None:
            map_prior_query_nums = torch.sum(map_prior_query_mask, dim=1).to(torch.int64)
        num_instances = sum(target_sizes)
        if num_instances == 0:
            return None, None, None

        bs, num_query = outputs.shape[:2]

        indices = []
        permute_orders = []
        keeps = []
        for b in range(bs):
            target_size = target_sizes[b]

            # Process predictions
            if map_prior_query_mask is not None:
                num_prior_query = map_prior_query_nums[b]
            else:
                num_prior_query = 0
            outputs_cls_prob = outputs[b, : self.num_polyline + num_prior_query, 0,
                               self.cls_range].sigmoid()  # num_query, num_classes
            outputs_pts = outputs[b, : self.num_polyline + num_prior_query, :, self.pts_range]  # num_query, pts, 2

            if self.distinct_thresh is not None:
                with torch.no_grad():
                    vcs_pts = img_to_vcs(outputs_pts, self.vcs_range)
                    keep = nms(outputs_cls_prob, vcs_pts, thre=self.distinct_thresh.to(outputs.device))
            else:
                keep = torch.ones(num_query, dtype=torch.bool, device=outputs.device)

            if target_size == 0:
                indices.append((torch.tensor([], dtype=torch.int64), torch.tensor([], dtype=torch.int64)))
                permute_orders.append(torch.tensor([], dtype=torch.int64, device=outputs.device))
                keeps.append(keep)
                continue

            outputs_crosswalk_wide = outputs[b, : self.num_polyline + num_prior_query, :, self.crosswalk_wide_hm_range]
            # Process ground truths
            permuted_target_pts = permuted_target_list[b][:, :, :, self.pts_range]  # num_targets, permute, pts, 2
            class_onehot = permuted_target_list[b][:, 0, 0, self.cls_range]  # num_targets, num_classes
            target_class_ids = torch.argmax(class_onehot, dim=1)  # num_targets

            permuted_target_pts = vcs_to_img(permuted_target_pts, self.vcs_range)
            permuted_target_crosswalk = permuted_target_list[b][:, :, :, self.crosswalk_wide_hm_range]
            # Compute the classification cost by focal loss
            alpha = 0.25
            gamma = 2.0
            neg_cost_class = (1 - alpha) * (outputs_cls_prob ** gamma) * (
                -(1 - outputs_cls_prob + 1e-8).log())
            pos_cost_class = alpha * ((1 - outputs_cls_prob) ** gamma) * (
                -(outputs_cls_prob + 1e-8).log())
            cost_cls = pos_cost_class[:, target_class_ids] - neg_cost_class[:,
                                                             target_class_ids]  # num_query, num_targets

            # Compute the points cost
            cost_pts_ordered = self.ordered_pts_l1_cost(permuted_target_pts,
                                                        outputs_pts)  # num_query, num_targets, num_permute
            cost_pts, permute_order = torch.min(cost_pts_ordered, dim=2)  # num_query, num_targets

            # Final cost matrix
            cost_matrix = self.cls_weight * cost_cls + self.pts_weight * cost_pts

            if self.render_cost_func is not None and layer_idx in self.render_layer_idxs:
                render_cost = self.render_cost_func(outputs_cls_prob, outputs_pts, target_class_ids,
                                                    permuted_target_pts[:, 0], outputs_crosswalk_wide,
                                                    permuted_target_crosswalk[:, 0])
                cost_matrix += render_cost

            cost_matrix = cost_matrix.masked_fill(~keep.unsqueeze(-1), 1e10)
            cost_matrix = cost_matrix.cpu()

            pred_indices, target_indices = linear_sum_assignment(cost_matrix)
            indices.append((torch.as_tensor(pred_indices, dtype=torch.int64),
                            torch.as_tensor(target_indices, dtype=torch.int64)))
            permute_orders.append(permute_order[pred_indices, target_indices])
            keeps.append(keep)

        permute_order = torch.cat(permute_orders) if permute_orders else None
        keeps = torch.stack(keeps, dim=0)

        return indices, permute_order, keeps
