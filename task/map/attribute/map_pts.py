import torch
import torch.nn.functional as F
import math
import numpy as np
from model.base_module import BaseModule
from task.base.util.head_util import img_to_vcs, vcs_to_img
from task.map.loss.map_loss_util import RenderedMaskDiceLoss
from task.map.loss.map_loss_util import GeometricLoss
from task.base.base_attribute import BaseAttribute
from task.base.builder import ATTRIBUTE


@ATTRIBUTE.register()
class MapPtsAttribute(BaseAttribute):
    def __init__(self, config, attr_config):
        super().__init__(config, attr_config)

        self.task_config = config['Task']['map']
        self.l1_loss_weight = attr_config['l1_loss_weight']
        self.cos_loss_weight = attr_config['cos_loss_weight']
        self.num_pts_per_polyline = self.task_config['head']['num_pts_per_polyline']
        key_point_config = self.task_config['head'].get('key_point_config', {})
        if len(key_point_config) > 0:
            assert len(set(self.num_pts_per_polyline)) == 1
        self.n_class = len(self.task_config['category_dict'])
        self.weight = self._get_weight(key_point_config)
        self.only_polyline = attr_config.get('only_polyline', False)
        self.only_one_order_ids = attr_config.get('only_one_order_ids', [])
        self.cls_hm_range = self.task_config['attribute']['MapCategory']['hm_range']
        self.crosswalk_wide_hm_range = self.task_config['attribute']['MapExtraCrosswalkWide']['hm_range']
        self.loss_names = ['map_pts_l1_loss', 'map_pts_cos_loss']

        if 'geo_loss_param' in attr_config:
            geo_loss_param = attr_config['geo_loss_param']
            self.geo_loss_func = GeometricLoss(
                loss_weight=geo_loss_param['geo_loss_weight'],
                intra_loss_weight=geo_loss_param['intra_loss_weight'],
                inter_loss_weight=geo_loss_param['inter_loss_weight'],
                temporal_loss_weight=geo_loss_param.get('temporal_loss_weight', None)
            )
            self.loss_names.append('map_pts_geo_loss')
        else:
            self.geo_loss_func = None

        if 'render_loss_param' in attr_config:
            render_loss_param = attr_config['render_loss_param']
            self.render_loss_weight = render_loss_param['render_loss_weight']
            self.render_cost_weight = render_loss_param['render_cost_weight']
            self.render_layer_idxs = render_loss_param['render_layer_idxs']
            self.polygon_class_ids = render_loss_param['polygon_class_ids']
            self.inv_smoothness = render_loss_param['inv_smoothness']
            self.bev_size = config['Global']['bev_size']
            self.render_downsample = render_loss_param['render_downsample']
            self.category_dict = self.task_config['category_dict']
            self.render_loss_func = []
            for inv_smoothness in self.inv_smoothness:
                self.render_loss_func.append(RenderedMaskDiceLoss(size=[self.bev_size[0] // self.render_downsample,
                                                                        self.bev_size[1] // self.render_downsample],
                                                                  polygon_class_ids=self.polygon_class_ids,
                                                                  weight=self.render_loss_weight,
                                                                  inv_smoothness=inv_smoothness,
                                                                  category_dict=self.category_dict))
            self.loss_names.append('map_pts_render_loss')
        else:
            self.render_loss_func = None

        if 'pos_constraint_param' in attr_config:
            assert self.render_loss_func is not None, "pos constraint loss relies on render loss to generate rendered_gt"
            pos_loss_param = attr_config['pos_constraint_param']
            self.pos_loss_weight = pos_loss_param['pos_loss_weight']
            self.positive_pairs_only = pos_loss_param['positive_pairs_only']
            self.decoder_positional_encoding = SinePositionalEncoding(
                num_feats=self.task_config['head']['d_model'] // 2, normalize=True)
            if self.positive_pairs_only:
                self.pos_loss_func = torch.nn.BCEWithLogitsLoss()
            else:
                self.pos_loss_func = torch.nn.BCEWithLogitsLoss(reduction='none')
            self.loss_names.append('map_pts_pos_loss')
        else:
            self.pos_loss_func = None

        self.num_decoder_layers = self.task_config['head']['num_decoder_layers']

    def label_to_vector(self, label, vector, mask, obj_idx, extra_args: dict):
        pts = label['pts']  # num_pts_per_polyline, 2
        for pts_idx in range(self.num_pts_per_polyline[-1]):
            vector[obj_idx, pts_idx, self.hm_range] = pts[pts_idx]
            mask[obj_idx, pts_idx, self.hm_range] = 1.0

    def vector_to_output(self, vector, output, is_gt, extra_args: dict):
        polyline_xy = vector[:, self.hm_range]
        points = []
        for pts_idx in range(self.num_pts_per_polyline[-1]):
            x = polyline_xy[pts_idx, 0]
            y = polyline_xy[pts_idx, 1]
            points.append((float(x), float(y)))

        np_points = np.array(points)
        if not is_gt:
            np_points = img_to_vcs(np_points, self.vcs_range)
        output['pts'] = np_points

    def pts_cos_loss(self, src_polyline, target_polyline, num_polys, dir_interval=1):
        src_polyline_dir = src_polyline[:, dir_interval:, :] - src_polyline[:, :-dir_interval, :]
        taget_polyline_dir = target_polyline[:, dir_interval:, :] - target_polyline[:, :-dir_interval, :]

        N, num_dir, _ = src_polyline_dir.shape
        tgt_param = target_polyline.new_ones((N, num_dir))
        tgt_param = tgt_param.flatten(0)
        loss = F.cosine_embedding_loss(src_polyline_dir.flatten(0, 1),
                                       taget_polyline_dir.flatten(0, 1),
                                       tgt_param, reduction='none')
        loss = loss.view(N, num_dir)
        return self.loss_weight * self.cos_loss_weight * (loss.sum() / num_polys)

    def cal_l1_loss(self, src_polyline, target_polyline, weight, num_polys):
        loss = F.l1_loss(src_polyline, target_polyline, reduction='none')  # num_polys,num_pts,2
        if weight is not None:
            loss = loss * weight
        return self.loss_weight * self.l1_loss_weight * (loss.sum() / num_polys)

    def _get_weight(self, key_point_config):
        if len(key_point_config) == 0:
            return None
        num_pt = self.num_pts_per_polyline[-1]
        weight = torch.ones(self.n_class, num_pt, dtype=torch.float32)
        for key, config in key_point_config.items():
            key_weight = config['weight']
            ids = config['ids']
            assert num_pt >= len(ids)
            if num_pt == len(ids):
                ord_weight = 0.0
            else:
                ord_weight = (num_pt - (key_weight * len(ids))) / (num_pt - len(ids))
            assert ord_weight >= 0.0
            indices = torch.arange(num_pt)
            mask = torch.ones_like(indices, dtype=torch.bool)
            mask[ids] = False
            weight[key][ids] = key_weight
            weight[key][mask] = ord_weight
        return weight

    def loss(self, preds, trues, masks, indices, num_polys, extra_args: dict):
        loss_dict = {}
        layer_idx = extra_args['layer_idx']
        src_permutation_idx = extra_args['src_permutation_idx']
        src_polyline = preds[:, :, :, self.hm_range][src_permutation_idx]  # N,num_pts,2
        src_crosswalk_wide = preds[:, :, :, self.crosswalk_wide_hm_range][src_permutation_idx]

        selected_target = extra_args['selected_target']
        target_polyline = selected_target[:, :, self.hm_range]
        target_crosswalk_wide = selected_target[:, :, self.crosswalk_wide_hm_range]
        target_class_ids = torch.cat([torch.argmax(t[i][:, 0, self.cls_hm_range], dim=1)
                                      for t, (_, i) in zip(trues, indices)], dim=0)
        # calculate L1 loss in img coordinate system
        normalized_target_polyline = vcs_to_img(target_polyline, self.vcs_range)
        if self.weight is not None:
            weight = self.weight.to(src_polyline.device)[target_class_ids][..., None]
        else:
            weight = None
        l1_loss = self.cal_l1_loss(src_polyline, normalized_target_polyline, weight, num_polys)
        loss_dict['map_pts_l1_loss'] = l1_loss

        # calculate dir loss in vcs coordinate system
        denormed_src_polyline = img_to_vcs(src_polyline, self.vcs_range)
        cos_loss = self.pts_cos_loss(denormed_src_polyline, target_polyline, num_polys)
        loss_dict['map_pts_cos_loss'] = cos_loss

        if self.geo_loss_func is not None:
            geo_loss = self.geo_loss_func(src_polyline, normalized_target_polyline, indices, extra_args['temporal_len'])
            loss_dict['map_pts_geo_loss'] = geo_loss

        render_loss_func = None if self.render_loss_func is None else self.render_loss_func[layer_idx]
        if render_loss_func is not None:
            if layer_idx in self.render_layer_idxs:
                src_logits = preds[:, :, 0, self.cls_hm_range][src_permutation_idx]
                render_loss, rendered_gt = render_loss_func(
                    src_logits,
                    src_polyline,
                    target_class_ids,
                    normalized_target_polyline,
                    src_crosswalk_wide,
                    target_crosswalk_wide
                )
                loss_dict['map_pts_render_loss'] = render_loss
            else:
                loss_dict['map_pts_render_loss'] = preds.sum() * 0.0

        if self.pos_loss_func is not None:
            query_feat = extra_args['query_feat']
            query_feat_permute = query_feat[src_permutation_idx]  # [n, 256]
            gt_query_pos = self.PositionalQueryGenerator(rendered_gt.unsqueeze(0)).squeeze(0)  # [n, 256]
            query_feat_permute_norm = F.normalize(query_feat_permute, p=2, dim=-1)
            gt_query_pos_norm = F.normalize(gt_query_pos, p=2, dim=-1)
            similarity_matrix = query_feat_permute_norm @ gt_query_pos_norm.T
            num_polyline = similarity_matrix.size(0)
            if self.positive_pairs_only:
                # only supervise positive pairs
                diag_sim = similarity_matrix.diag()
                target = torch.ones_like(diag_sim, device=diag_sim.device)
                pos_constraint_loss = self.pos_loss_func(diag_sim, target)
                loss_dict['map_pts_pos_loss'] = pos_constraint_loss * self.pos_loss_weight
            else:
                # supervise all pairs
                pos_weight = 1.0
                neg_weight = 1 / num_polyline
                target = torch.eye(num_polyline, device=similarity_matrix.device)
                loss_matrix = self.pos_loss_func(similarity_matrix, target)
                weight_matrix = torch.ones_like(loss_matrix) * neg_weight
                diag_idx = torch.eye(num_polyline, dtype=torch.bool, device=similarity_matrix.device)
                weight_matrix[diag_idx] = pos_weight
                pos_constraint_loss = (loss_matrix * weight_matrix).sum() / weight_matrix.sum()
                loss_dict['map_pts_pos_loss'] = pos_constraint_loss * self.pos_loss_weight

        return loss_dict

    def PositionalQueryGenerator(self, mask_pred):
        bs, nq, h, w = mask_pred.shape
        instance_pos_embed_mask = torch.zeros(bs, h, w, dtype=torch.bool, device=mask_pred.device)
        pos_embed_map = self.decoder_positional_encoding(instance_pos_embed_mask)  # [bs, c, h, w]
        pos_embed_map = pos_embed_map.permute(0, 2, 3, 1)  # [bs, h, w, c]
        weighted_sum = torch.einsum('bhwc,bnhw->bnc', pos_embed_map, mask_pred)  # [bs, num_polyline, c]
        norm = mask_pred.sum(dim=[2, 3]).unsqueeze(-1) + 1e-8  # [bs, num_polyline, 1]
        mean_result = weighted_sum / norm  # [bs, num_polyline, c]
        return mean_result


class SinePositionalEncoding(BaseModule):
    """Position encoding with sine and cosine functions.

    See `End-to-End Object Detection with Transformers
    <https://arxiv.org/pdf/2005.12872>`_ for details.

    Args:
        num_feats (int): The feature dimension for each position
            along x-axis or y-axis. Note the final returned dimension
            for each position is 2 times of this value.
        temperature (int, optional): The temperature used for scaling
            the position embedding. Defaults to 10000.
        normalize (bool, optional): Whether to normalize the position
            embedding. Defaults to False.
        scale (float, optional): A scale factor that scales the position
            embedding. The scale will be used only when `normalize` is True.
            Defaults to 2*pi.
        eps (float, optional): A value added to the denominator for
            numerical stability. Defaults to 1e-6.
        offset (float): offset add to embed when do the normalization.
            Defaults to 0.
    """

    def __init__(self,
                 num_feats: int,
                 temperature: int = 10000,
                 normalize: bool = False,
                 scale: float = 2 * math.pi,
                 eps: float = 1e-6,
                 offset: float = 0.) -> None:
        super().__init__()
        if normalize:
            assert isinstance(scale, (float, int)), 'when normalize is set,' \
                                                    'scale should be provided and in float or int type, ' \
                                                    f'found {type(scale)}'
        self.num_feats = num_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = scale
        self.eps = eps
        self.offset = offset

    def forward(self, mask, input=None):
        """Forward function for `SinePositionalEncoding`.

        Args:
            mask (Tensor): ByteTensor mask. Non-zero values representing
                ignored positions, while zero values means valid positions
                for this image. Shape [bs, h, w].
            input (Tensor, optional): Input image/feature Tensor.
                Shape [bs, c, h, w]

        Returns:
            pos (Tensor): Returned position embedding with shape
                [bs, num_feats*2, h, w].
        """
        assert not (mask is None and input is None)

        if mask is not None:
            B, H, W = mask.size()
            device = mask.device
            # For convenience of exporting to ONNX,
            # it's required to convert
            # `masks` from bool to int.
            mask = mask.to(torch.int)
            not_mask = 1 - mask  # logical_not
            y_embed = not_mask.cumsum(1, dtype=torch.float32)
            x_embed = not_mask.cumsum(2, dtype=torch.float32)
        else:
            # single image or batch image with no padding
            B, _, H, W = input.shape
            device = input.device
            x_embed = torch.arange(
                1, W + 1, dtype=torch.float32, device=device)
            x_embed = x_embed.view(1, 1, -1).repeat(B, H, 1)
            y_embed = torch.arange(
                1, H + 1, dtype=torch.float32, device=device)
            y_embed = y_embed.view(1, -1, 1).repeat(B, 1, W)
        if self.normalize:
            y_embed = (y_embed + self.offset) / \
                      (y_embed[:, -1:, :] + self.eps) * self.scale
            x_embed = (x_embed + self.offset) / \
                      (x_embed[:, :, -1:] + self.eps) * self.scale
        dim_t = torch.arange(
            self.num_feats, dtype=torch.float32, device=device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_feats)
        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        # use `view` instead of `flatten` for dynamically exporting to ONNX

        pos_x = torch.stack(
            (pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()),
            dim=4).view(B, H, W, -1)
        pos_y = torch.stack(
            (pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()),
            dim=4).view(B, H, W, -1)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos

    def __repr__(self) -> str:
        """str: a string that describes the module"""
        repr_str = self.__class__.__name__
        repr_str += f'(num_feats={self.num_feats}, '
        repr_str += f'temperature={self.temperature}, '
        repr_str += f'normalize={self.normalize}, '
        repr_str += f'scale={self.scale}, '
        repr_str += f'eps={self.eps})'
        return repr_str
