import copy
import torch
import torch.nn as nn
from task.map.loss.map_matcher import MapHungarianMatcher
from task.base.util.loss_util import get_src_permutation_idx
from task.base.util.loss_util import get_num_of_real_obj
from task.base.util.loss_util import reduce_mean
from task.map.loss.map_loss_util import generate_permuted_gt_and_mask_v2
from task.map.loss.map_loss_util import generate_permuted_gt_and_mask_v3


class SparseLoss(nn.Module):
    def __init__(self, attributes, sync_num_instance, config):
        super().__init__()
        self.loss_matcher = []
        self.attributes = attributes
        self.cls_hm_range = self.attributes['MapCategory'].hm_range
        self.pts_hm_range = self.attributes['MapPts'].hm_range
        self.only_polyline = self.attributes['MapPts'].only_polyline
        self.only_one_order_ids = self.attributes['MapPts'].only_one_order_ids
        self.sync_num_instance = sync_num_instance
        self.per_layer_idx = []
        self.num_pts_per_polyline = self.attributes['MapPts'].num_pts_per_polyline
        self.num_decoder_layers = self.attributes['MapPts'].num_decoder_layers
        if hasattr(self.attributes['MapPts'], 'inv_smoothness'):
            self.inv_smoothness = self.attributes['MapPts'].inv_smoothness
        else:
            self.inv_smoothness = None
        self.pos_constraint = self.attributes['MapPts'].pos_loss_func is not None

        for lid in range(self.num_decoder_layers):
            if lid == 0:
                idxs = torch.arange(0, self.num_pts_per_polyline[-1],
                                    (self.num_pts_per_polyline[-1] - 1) // (self.num_pts_per_polyline[0] - 1))
                self.per_layer_idx.append(idxs)
            else:
                last_layer_idx = self.per_layer_idx[-1]
                if self.num_pts_per_polyline[lid] == self.num_pts_per_polyline[lid - 1]:
                    self.per_layer_idx.append(last_layer_idx)
                else:
                    new_idxs = ((last_layer_idx[:-1] + last_layer_idx[1:]) / 2).long()
                    idxs = torch.sort(torch.cat((last_layer_idx, new_idxs)))[0]
                    self.per_layer_idx.append(idxs)
            if self.inv_smoothness is not None:
                self.loss_matcher.append(MapHungarianMatcher(attributes, self.inv_smoothness[lid], config))
            else:
                self.loss_matcher.append(MapHungarianMatcher(attributes, None, config))

    def forward(self, preds_dict, gt_dict, valid_dict, mask_dict, extra_args: dict):
        preds, trues, valids, masks = preds_dict['preds'], gt_dict['label'], valid_dict['valid'], mask_dict['mask']
        if 'query_feat' in preds_dict['extra_outs_dict'].keys():
            extra_args['query_feat'] = preds_dict['extra_outs_dict']['query_feat']
        extra_args.update({'map_prior_query_mask': gt_dict.get('map_prior_query_mask', None)})
        return self.loss(preds, trues, valids, masks, extra_args)

    def loss(self, preds, trues, valids, masks, extra_args):
        valids = valids.type(torch.bool)
        trues = trues[valids]
        masks = masks[valids]
        preds = copy.copy(preds)
        for key, value in preds.items():
            preds[key] = value[valids]
        permuted_target, permuted_masks, permuted_target_list, \
            permuted_target_mask_list, target_sizes, num_polys = self.preprocess_targets(trues, masks)
        if self.sync_num_instance:
            sync_num_polys = reduce_mean(trues.new_tensor([num_polys]))
        else:
            sync_num_polys = num_polys
        if self.pos_constraint:
            query_feat = extra_args.pop('query_feat')
        else:
            query_feat = None

        losses = {}
        num_decoder_layers = len(preds)
        for lvl in range(num_decoder_layers):
            layer_key = 'layer_%d' % lvl
            cur_layer_idx = self.per_layer_idx[lvl]
            match_extra_args = {'layer_idx': lvl, 'map_prior_query_mask': extra_args.get('map_prior_query_mask', None)}

            if permuted_target is None:
                indices, permute_order, keeps = self.loss_matcher[lvl](preds[layer_key], permuted_target_list, target_sizes,
                                                                match_extra_args)
            else:
                cur_permuted_target_list = [target[..., cur_layer_idx, :] for target in permuted_target_list]
                indices, permute_order, keeps = self.loss_matcher[lvl].forward(preds[layer_key], cur_permuted_target_list,
                                                                        target_sizes, match_extra_args)
            if num_polys == 0:
                for _, attr_obj in self.attributes.items():
                    for attr_loss_k in attr_obj.loss_names:
                        if attr_loss_k == 'map_pts_pos_loss':
                            losses[attr_loss_k + '_decoder' + str(lvl)] = preds[layer_key].sum() * 0.0 + query_feat[
                                layer_key].sum() * 0.0
                        else:
                            losses[attr_loss_k + '_decoder' + str(lvl)] = preds[layer_key].sum() * 0.0
                continue

            src_permutation_idx = get_src_permutation_idx(indices)
            # re-order gt by match result
            permuted_target_tensor = torch.cat(
                [cur_target[i][..., cur_layer_idx, :] for (_, i), cur_target in zip(indices, permuted_target_list)],
                dim=0)  # N,permute,20,c
            permuted_masks = torch.cat(
                [cur_target_masks[i][..., cur_layer_idx, :] for (_, i), cur_target_masks in
                 zip(indices, permuted_target_mask_list)],
                dim=0)  # N,permute,20,c

            # select order by advanced indexing
            N = permute_order.shape[0]
            selected_indices = (torch.arange(N), permute_order)
            selected_target = permuted_target_tensor[selected_indices]  # N,20,c
            selected_masks = permuted_masks[selected_indices]  # N,20,c

            # only generate once for all attr to save training time
            attr_extra_args = copy.deepcopy(extra_args)
            attr_extra_args.update({'src_permutation_idx': src_permutation_idx,
                                    'selected_target': selected_target,
                                    'selected_masks': selected_masks,
                                    'keeps': keeps,
                                    'layer_idx': lvl})
            if query_feat is not None:
                attr_extra_args.update({'query_feat': query_feat[layer_key]})
            for _, attr_obj in self.attributes.items():
                attr_loss = attr_obj.loss(preds[layer_key], trues, masks, indices, sync_num_polys,
                                          attr_extra_args)
                for attr_loss_k, attr_loss_v in attr_loss.items():
                    losses[attr_loss_k + '_decoder' + str(lvl)] = attr_loss_v
        return losses

    def preprocess_targets(self, trues, masks):
        target_sizes = []
        total_num_of_real_obj = 0
        num_of_real_objs_list = []
        for labels_per_img in trues:
            num_of_real_obj = get_num_of_real_obj(labels_per_img)
            target_sizes.append(num_of_real_obj)
            num_of_real_objs_list.append(num_of_real_obj)
            total_num_of_real_obj += num_of_real_obj

        num_polys = total_num_of_real_obj
        if num_polys == 0:
            return None, None, None, None, target_sizes, num_polys

        sample_labels = trues[0]
        pts = sample_labels.size(1)
        c = sample_labels.size(2)
        device = sample_labels.device

        target = torch.zeros((num_polys, pts, c), device=device)
        target_masks = torch.zeros((num_polys, pts, c), device=device)
        target_classes = torch.zeros(num_polys, device=device, dtype=torch.long)

        idx = 0
        for labels_per_img, mask_per_img, num_of_real_obj in zip(trues, masks, num_of_real_objs_list):
            if num_of_real_obj == 0:
                continue
            real_labels_per_img = labels_per_img[:num_of_real_obj]
            real_masks_per_img = mask_per_img[:num_of_real_obj]
            target[idx:idx + num_of_real_obj] = real_labels_per_img
            target_masks[idx:idx + num_of_real_obj] = real_masks_per_img
            target_classes[idx:idx + num_of_real_obj] = torch.argmax(real_labels_per_img[:, 0, self.cls_hm_range],
                                                                     dim=1)
            idx += num_of_real_obj

        only_one_order_ids = torch.tensor(self.only_one_order_ids, device=target.device)
        only_one_order_mask = torch.isin(target_classes, only_one_order_ids)
        if self.only_polyline:
            permuted_target, permuted_masks = generate_permuted_gt_and_mask_v3(target, only_one_order_mask,
                                                                               poly_gt_mask=target_masks)
        else:
            permuted_target, permuted_masks = generate_permuted_gt_and_mask_v2(target,
                                                                               only_one_order_mask,
                                                                               pts_hm_range=self.pts_hm_range,
                                                                               poly_gt_mask=target_masks)

        permuted_target_list = permuted_target.split(target_sizes, 0)
        permuted_target_mask_list = permuted_masks.split(target_sizes, 0)
        return (permuted_target, permuted_masks, permuted_target_list, \
                permuted_target_mask_list, target_sizes, num_polys)
