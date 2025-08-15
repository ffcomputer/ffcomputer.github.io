import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
import native_rasterizer

MODE_BOUNDARY = "boundary"
MODE_MASK = "mask"
MODE_HARD_MASK = "hard_mask"

MODE_MAPPING = {
    MODE_BOUNDARY: 0,
    MODE_MASK: 1,
    MODE_HARD_MASK: 2
}


def dist_pt2line_torch(p, starts, ends, return_direction=False, return_offset=False):
    """Compute the distance between a point and multi line segments.

    Args:
        p: tensor with shape [..., N, 2], the candidate point.
        starts: tensor with shape [..., M, 2], the start point of line segments.
        ends: tensor with shape [..., M, 2], the end point of line segments.
        return_direction: bool, whether return unit direction vector.
        return_offset: bool, whether return offset vector.

    Returns:
        dist: tensor with shape [..., N, M], the distance from point p to
            segment.
        (Optional) direction or offset vectors if return_direction/offset=True
    """

    p = p.unsqueeze(-2) # [..., N, 1, 2]
    starts = starts.unsqueeze(-3) # [..., 1, M, 2] 
    ends = ends.unsqueeze(-3) # [..., 1, M, 2]
    
    ab = ends - starts # [..., N, M, 2]
    ap = p - starts # [..., N, M, 2]

    # Compute dot products
    ab_ab = torch.sum(ab * ab, dim=-1) # [..., N, M]
    ap_ab = torch.sum(ap * ab, dim=-1) # [..., N, M]
    t = torch.clamp(ap_ab / (ab_ab + 1e-8), 0, 1) # [..., N, M]
    
    pt = starts + t.unsqueeze(-1) * ab # [..., N, M, 2]
    direct = pt - p # [..., N, M, 2]
    dist = torch.norm(direct, dim=-1) # [..., N, M]
    
    if return_direction:
        direct = direct / torch.clamp(dist.unsqueeze(-1), min=1e-6)
        return dist, direct
    elif return_offset:
        return dist, direct 
    else:
        return dist


def chamfer_distance_torch(t1, t2, method):
    num_features1 = t1.shape[-1]
    num_features2 = t2.shape[-1]
    assert num_features1 == num_features2

    dist1 = dist_pt2line_torch(t1, t2[..., :-1, :], t2[..., 1:, :]) 
    dist2 = dist_pt2line_torch(t2, t1[..., :-1, :], t1[..., 1:, :])
    av_dist1 = dist1.min(dim=-1)[0].mean(dim=-1)
    av_dist2 = dist2.min(dim=-1)[0].mean(dim=-1)
    if method == 'mean':
        dist = 0.5 * (av_dist1 + av_dist2)
    elif method == 'min':
        dist = torch.min(av_dist1, av_dist2)
    else:
        raise NotImplementedError(f'{method} is not supported')
    return dist


def nms(probs, pts, thre):
    # probs: (N, num_classes), pts: (N, num_pts, 2)
    score, idx = torch.max(probs, dim=-1)  # idx: (N,) class index for each instance
    order = torch.argsort(score, descending=True)
    sorted_pts = pts[order]
    sorted_idx = idx[order]

    # Compute pairwise distances only once
    dists = chamfer_distance_torch(sorted_pts.unsqueeze(0), sorted_pts.unsqueeze(1), method='min')  # (N, N)
    same_class = sorted_idx.unsqueeze(1) == sorted_idx.unsqueeze(0)  # (N, N)

    # Get per-class threshold for each pair
    class_thre = thre[sorted_idx].unsqueeze(1)  # (N, 1)

    suppress = (dists < class_thre) & same_class
    suppress = torch.triu(suppress, diagonal=1)

    suppressed = torch.zeros(len(score), dtype=torch.bool, device=score.device)
    for i in range(len(score)):
        if not suppressed[i]:
            suppressed |= suppress[i]

    keep = ~suppressed
    keep_original_order = torch.zeros_like(keep)
    keep_original_order[order] = keep
    return keep_original_order


def generate_permuted_gt_and_mask_v3(poly_gt, only_one_order_mask, poly_gt_mask=None,
                                     padding_gt_value=-1e8, padding_mask_value=0):
    N, num_pts, num_channels = poly_gt.shape
    permuted_instances = []
    permuted_instances_mask = []
    padding_values = torch.ones((num_pts, num_channels),
                                device=poly_gt.device) * padding_gt_value
    padding_mask_values = torch.ones((num_pts, num_channels),
                                     device=poly_gt.device) * padding_mask_value
    for i in range(N):
        cur_poly_gt = poly_gt[i, :, :]  # num_pts, c
        # Vectorized operation for non-poly case
        if only_one_order_mask[i]:
            permuted_gt = torch.stack([cur_poly_gt, padding_values], dim=0)
            if poly_gt_mask is not None:
                cur_poly_gt_mask = poly_gt_mask[i, :, :]  # num_pts,c
                permuted_gt_mask = torch.stack([cur_poly_gt_mask, padding_mask_values], dim=0)
                permuted_instances_mask.append(permuted_gt_mask)
        else:
            permuted_gt = torch.stack([cur_poly_gt, torch.flip(cur_poly_gt, dims=[0])], dim=0)
            if poly_gt_mask is not None:
                cur_poly_gt_mask = poly_gt_mask[i, :, :]  # num_pts,c
                permuted_gt_mask = torch.stack([cur_poly_gt_mask, torch.flip(cur_poly_gt_mask, dims=[0])], dim=0)
                permuted_instances_mask.append(permuted_gt_mask)
        permuted_instances.append(permuted_gt)

    permuted_instances = torch.stack(permuted_instances, dim=0)
    if poly_gt_mask is not None:
        permuted_instances_mask = torch.stack(permuted_instances_mask, dim=0)
        return permuted_instances, permuted_instances_mask
    else:
        return permuted_instances


def generate_permuted_gt_and_mask_v2(poly_gt, only_one_order_mask, pts_hm_range, poly_gt_mask,
                                     padding_gt_value=-1e8, padding_mask_value=0):
    N, num_pts, num_channels = poly_gt.shape
    permute_count = num_pts - 1
    device = poly_gt.device

    # create shift indices for poly permute
    shifts = torch.arange(num_pts - 1, device=device).view(-1, 1)  # (19, 1)
    indices = torch.arange(num_pts - 1, device=device)  # (19,)
    shift_indices = (shifts + indices) % (num_pts - 1)  # (19, 19)
    shift_indices = shift_indices.unsqueeze(-1).repeat(1, 1, num_channels)  # (19, 19, 1)

    if pts_hm_range is None:
        start_pts = poly_gt[:, 0, :]  # (N, num_channels)
        end_pts = poly_gt[:, -1, :]  # (N, num_channels)
    else:
        start_pts = poly_gt[:, 0, pts_hm_range]  # (N, len(pts_hm_range))
        end_pts = poly_gt[:, -1, pts_hm_range]  # (N, len(pts_hm_range))

    is_poly = torch.all(start_pts == end_pts, dim=-1)  # (N,)

    only_one_order_indices = torch.where(only_one_order_mask)[0]
    is_poly_indices = torch.where(~only_one_order_mask & is_poly)[0]
    non_poly_indices = torch.where(~only_one_order_mask & ~is_poly)[0]

    max_permute_count = max(permute_count, 2)
    permuted_instances = torch.full((N, max_permute_count, num_pts, num_channels),
                                    padding_gt_value, device=device, dtype=poly_gt.dtype)
    permuted_instances_mask = None
    if poly_gt_mask is not None:
        permuted_instances_mask = torch.full((N, max_permute_count, num_pts, num_channels),
                                             padding_mask_value, device=device, dtype=poly_gt_mask.dtype)

    if only_one_order_indices.numel() > 0:
        idx = only_one_order_indices
        permuted_instances[idx, 0] = poly_gt[idx]
        if poly_gt_mask is not None:
            permuted_instances_mask[idx, 0] = poly_gt_mask[idx]

    if is_poly_indices.numel() > 0:
        idx = is_poly_indices
        # repeat cur_poly_gt for each shift: 19,c --> 19,1,c --> 19,19,c
        cur_poly_gt = poly_gt[idx, :-1, :]
        rolled_gt = cur_poly_gt.unsqueeze(1).repeat(1, permute_count, 1, 1)
        shift_indices_expanded = shift_indices.unsqueeze(0).expand(len(idx), -1, -1, -1)
        rolled_gt = rolled_gt.gather(2, shift_indices_expanded)
        # make sure the first point is equal to the last
        rolled_gt_to_concat = rolled_gt[:, :, :1, :]
        permuted_gt = torch.cat([rolled_gt, rolled_gt_to_concat], dim=2)
        permuted_instances[idx, :permute_count] = permuted_gt

        if poly_gt_mask is not None:
            cur_poly_gt_mask = poly_gt_mask[idx, :-1, :]
            rolled_gt_mask = cur_poly_gt_mask.unsqueeze(1).repeat(1, permute_count, 1, 1)
            rolled_gt_mask = rolled_gt_mask.gather(2, shift_indices_expanded)
            rolled_gt_mask_to_concat = rolled_gt_mask[:, :, :1, :]
            permuted_gt_mask = torch.cat([rolled_gt_mask, rolled_gt_mask_to_concat], dim=2)
            permuted_instances_mask[idx, :permute_count] = permuted_gt_mask

    if non_poly_indices.numel() > 0:
        idx = non_poly_indices
        cur_poly_gt = poly_gt[idx]
        # Vectorized operation for non-poly case
        flipped_gt = torch.flip(cur_poly_gt, dims=[1])
        permuted_gt = torch.stack([cur_poly_gt, flipped_gt], dim=1)
        permuted_instances[idx, :2] = permuted_gt

        if poly_gt_mask is not None:
            cur_poly_gt_mask = poly_gt_mask[idx]
            flipped_gt_mask = torch.flip(cur_poly_gt_mask, dims=[1])
            permuted_gt_mask = torch.stack([cur_poly_gt_mask, flipped_gt_mask], dim=1)
            permuted_instances_mask[idx, :2] = permuted_gt_mask

    permuted_instances = permuted_instances[:, :permute_count]
    if poly_gt_mask is not None:
        permuted_instances_mask = permuted_instances_mask[:, :permute_count]
        return permuted_instances, permuted_instances_mask
    else:
        return permuted_instances


def generate_permuted_gt_and_mask_v1(poly_gt, pts_hm_range, poly_gt_mask,
                                     padding_gt_value=-1e8, padding_mask_value=0):
    N, num_pts, num_channels = poly_gt.shape
    permute_count = 2 * (num_pts - 1)
    permuted_instances = []
    permuted_instances_mask = []
    # create padding for non-poly permute
    padding_values = torch.ones((permute_count - 2, num_pts, num_channels),
                                device=poly_gt.device) * padding_gt_value
    padding_mask_values = torch.ones((permute_count - 2, num_pts, num_channels),
                                     device=poly_gt.device) * padding_mask_value
    # create shift indices for poly permute
    shifts = torch.arange(num_pts - 1, device=poly_gt.device).view(-1, 1)  # 19,1
    indices = torch.arange(num_pts - 1, device=poly_gt.device)
    shift_indices = (shifts + indices) % (num_pts - 1)  # 19,19
    shift_indices = shift_indices.unsqueeze(-1).repeat(1, 1, num_channels)  # 19,19,c
    for i in range(N):
        cur_poly_gt = poly_gt[i, :, :]  # num_pts, c
        if poly_gt_mask is not None:
            cur_poly_gt_mask = poly_gt_mask[i, :, :]  # num_pts,c
        if pts_hm_range is None:
            start_pts = cur_poly_gt[0, :]
            end_pts = cur_poly_gt[-1, :]
        else:
            start_pts = cur_poly_gt[0, pts_hm_range]
            end_pts = cur_poly_gt[-1, pts_hm_range]
        is_poly = torch.equal(start_pts, end_pts)

        if is_poly:
            # repeat cur_poly_gt for each shift: 19,c --> 19,1,c --> 19,19,c
            rolled_gt = cur_poly_gt[:-1, :].unsqueeze(1).repeat(1, num_pts - 1, 1)
            rolled_gt = rolled_gt.gather(0, shift_indices)
            # make sure the first point is equal to the last
            rolled_gt_to_concat = rolled_gt[:, :1]
            permuted_gt = torch.cat([rolled_gt, rolled_gt_to_concat], dim=1)
            permuted_gt = torch.cat([permuted_gt, torch.flip(permuted_gt, dims=[0])], dim=0)

            if poly_gt_mask is not None:
                rolled_gt_mask = cur_poly_gt_mask[:-1, :].unsqueeze(1).repeat(1, num_pts - 1, 1)
                rolled_gt_mask = rolled_gt_mask.gather(0, shift_indices)
                rolled_gt_mask_to_concat = rolled_gt_mask[:, :1]
                rolled_gt_mask = torch.cat([rolled_gt_mask, rolled_gt_mask_to_concat], dim=1)
                permuted_gt_mask = torch.cat([rolled_gt_mask, torch.flip(rolled_gt_mask, dims=[0])], dim=0)
        else:
            # Vectorized operation for non-poly case
            permuted_gt = torch.stack([cur_poly_gt, torch.flip(cur_poly_gt, dims=[0])], dim=0)
            permuted_gt = torch.cat([permuted_gt, padding_values], dim=0)
            if poly_gt_mask is not None:
                permuted_gt_mask = torch.stack([cur_poly_gt_mask, torch.flip(cur_poly_gt_mask, dims=[0])], dim=0)
                permuted_gt_mask = torch.cat([permuted_gt_mask, padding_mask_values], dim=0)

        permuted_instances.append(permuted_gt)

        if poly_gt_mask is not None:
            permuted_instances_mask.append(permuted_gt_mask)

    permuted_instances = torch.stack(permuted_instances, dim=0)
    if poly_gt_mask is not None:
        permuted_instances_mask = torch.stack(permuted_instances_mask, dim=0)
        return permuted_instances, permuted_instances_mask
    else:
        return permuted_instances


def mask_dice_loss(inputs, targets, num_masks, already_sigmoided=False):
    if not already_sigmoided:
        inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


def batch_dice_cost(inputs, targets, already_sigmoided=False):
    if not already_sigmoided:
        inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * torch.einsum("nc,mc->nm", inputs, targets)
    denominator = inputs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss


class SoftPolygonFunction(Function):
    @staticmethod
    def forward(ctx, vertices, width, height, inv_smoothness=1.0, mode=MODE_BOUNDARY):
        ctx.width = width
        ctx.height = height
        ctx.inv_smoothness = inv_smoothness
        ctx.mode = MODE_MAPPING[mode]

        vertices = vertices.clone()
        ctx.device = vertices.device
        ctx.batch_size, ctx.number_vertices = vertices.shape[:2]

        rasterized = torch.zeros(ctx.batch_size, ctx.height, ctx.width, device=ctx.device)
        contribution_map = torch.zeros(ctx.batch_size, ctx.height, ctx.width, dtype=torch.int32, device=ctx.device)
        rasterized, contribution_map = native_rasterizer.forward_rasterize(vertices, rasterized, contribution_map,
                                                                           width, height, inv_smoothness, ctx.mode)
        ctx.save_for_backward(vertices, rasterized, contribution_map)

        return rasterized  # , contribution_map

    @staticmethod
    def backward(ctx, grad_output):
        vertices, rasterized, contribution_map = ctx.saved_tensors

        grad_output = grad_output.contiguous()

        grad_vertices = torch.zeros(ctx.batch_size, ctx.number_vertices, 2, dtype=torch.float32, device=ctx.device)

        grad_vertices = native_rasterizer.backward_rasterize(
            vertices, rasterized, contribution_map, grad_output, grad_vertices, ctx.width, ctx.height,
            ctx.inv_smoothness, ctx.mode)

        return grad_vertices, None, None, None, None


class SoftPolygon(nn.Module):
    MODES = [MODE_BOUNDARY, MODE_MASK, MODE_HARD_MASK]

    def __init__(self, inv_smoothness=1.0, mode=MODE_MASK):
        super(SoftPolygon, self).__init__()

        self.inv_smoothness = inv_smoothness

        if not (mode in SoftPolygon.MODES):
            raise ValueError("invalid mode: {0}".format(mode))

        self.mode = mode

    def forward(self, vertices, width, height):
        return SoftPolygonFunction.apply(vertices, width, height, self.inv_smoothness, self.mode)


class SoftLane(nn.Module):
    MODES = [MODE_BOUNDARY, MODE_MASK, MODE_HARD_MASK]

    def __init__(self, inv_smoothness=1.0, mode=MODE_BOUNDARY):
        super(SoftLane, self).__init__()
        self.inv_smoothness = inv_smoothness
        if not (mode in SoftLane.MODES):
            raise ValueError("invalid mode: {0}".format(mode))
        self.mode = mode

    def forward(self, vertices, width, height):
        """
        Input parameters:
            vertices: batchsize x P x 2
            width: int
            height: int
        """
        # trick: make the lane acctually a very tiny closed polygon
        temp = torch.flip(vertices, [1]) + 0.01
        vertices = torch.cat((vertices, temp), dim=1)
        result = SoftPolygonFunction.apply(vertices, width, height, self.inv_smoothness, self.mode)
        return result


class RenderedMaskDiceCost(object):
    def __init__(self, size, polygon_class_ids, weight=10., inv_smoothness=2.0, category_dict=None):
        self.weight = weight
        self.inv_smoothness = inv_smoothness
        self.renderer_lane = SoftLane(inv_smoothness, 'boundary')
        self.renderer_polygon = SoftPolygon(inv_smoothness, 'mask')
        self.renderer_H, self.renderer_W = size
        self.polygon_class_ids = polygon_class_ids
        # Render crosswalk as polygon
        self.render_crosswalk_polygon = False
        self.crosswalk_class_id = -1
        for idx in polygon_class_ids:
            if 'crosswalk' in category_dict[idx]:
                self.crosswalk_class_id = idx
                self.render_crosswalk_polygon = True
                break

    @torch.no_grad()
    def __call__(self, pred_cls, pred_pts, gt_labels, gt_pts, pred_crosswalk_wide=None, gt_crosswalk_wide=None):
        num_gts = gt_labels.shape[0]
        assert pred_cls.shape[0] == pred_pts.shape[0]
        assert gt_labels.shape[0] == gt_pts.shape[0]
        assert pred_pts.shape[-1] == 2
        assert gt_pts.shape[-1] == 2
        # unnormalize the coordinates
        pred_pts = pred_pts * torch.tensor([self.renderer_W, self.renderer_H], device=pred_pts.device).reshape(1, 1, 2)
        gt_pts = gt_pts * torch.tensor([self.renderer_W, self.renderer_H], device=gt_pts.device).reshape(1, 1, 2)
        # rasterize the predicted points
        pred_rendered_as_lanes = self.renderer_lane(pred_pts, self.renderer_W, self.renderer_H)
        pred_rendered_as_polygons = self.renderer_polygon(pred_pts, self.renderer_W, self.renderer_H)
        if self.render_crosswalk_polygon:
            pred_pts_crosswalk = pred_pts.clone()
            pred_crosswalk_pts = expand_line_to_polygon(pred_pts_crosswalk, pred_crosswalk_wide)
            pred_rendered_as_crosswalk = self.renderer_polygon(pred_crosswalk_pts, self.renderer_W, self.renderer_H)
        # rasterize the ground truth points
        if len(self.polygon_class_ids) == 1:
            gt_selection_indexes = (gt_labels == self.polygon_class_ids[0])
        else:
            gt_selection_indexes = [1 if gt_labels[i] in self.polygon_class_ids else 0 for i in range(num_gts)]
            gt_selection_indexes = torch.tensor(gt_selection_indexes, dtype=torch.bool, device=gt_pts.device)
        gt_rendered_as_lanes = self.renderer_lane(gt_pts[~gt_selection_indexes], self.renderer_W, self.renderer_H)
        if self.render_crosswalk_polygon:
            if len(self.crosswalk_class_id) == 1:
                gt_crosswalk_indexes = (gt_labels == self.crosswalk_class_id[0])
            else:
                gt_crosswalk_indexes = [1 if gt_labels[i] == self.crosswalk_class_id else 0 for i in range(num_gts)]
                gt_crosswalk_indexes = torch.tensor(gt_crosswalk_indexes, dtype=torch.bool, device=gt_pts.device)
            gt_non_crosswalk_indexs = torch.logical_xor(gt_selection_indexes, gt_crosswalk_indexes)
            gt_crosswalk_pts = expand_line_to_polygon(gt_pts[gt_crosswalk_indexes],
                                                      gt_crosswalk_wide[gt_crosswalk_indexes])
            gt_rendered_as_polygons = self.renderer_polygon(gt_pts[gt_non_crosswalk_indexs], self.renderer_W,
                                                            self.renderer_H)
            gt_rendered_as_crosswalk = self.renderer_polygon(gt_crosswalk_pts, self.renderer_W, self.renderer_H)
        else:
            gt_rendered_as_polygons = self.renderer_polygon(gt_pts[gt_selection_indexes], self.renderer_W,
                                                            self.renderer_H)
        rendered_gt = torch.zeros((num_gts, self.renderer_H, self.renderer_W), device=gt_pts.device)
        rendered_gt[~gt_selection_indexes] = gt_rendered_as_lanes
        if self.render_crosswalk_polygon:
            rendered_gt[gt_non_crosswalk_indexs] = gt_rendered_as_polygons
            rendered_gt[gt_crosswalk_indexes] = gt_rendered_as_crosswalk
        else:
            rendered_gt[gt_selection_indexes] = gt_rendered_as_polygons
        # calculate the cost matrix
        cost_line = batch_dice_cost(pred_rendered_as_lanes.reshape(-1, self.renderer_H * self.renderer_W),
                                    gt_rendered_as_lanes.reshape(-1, self.renderer_H * self.renderer_W),
                                    already_sigmoided=True)

        cost_polygon = batch_dice_cost(pred_rendered_as_polygons.reshape(-1, self.renderer_H * self.renderer_W),
                                       gt_rendered_as_polygons.reshape(-1, self.renderer_H * self.renderer_W),
                                       already_sigmoided=True)
        cost_matrix = torch.zeros((pred_pts.shape[0], num_gts), device=pred_pts.device)
        cost_matrix[:, ~gt_selection_indexes] = cost_line
        if self.render_crosswalk_polygon:
            cost_crosswalk = batch_dice_cost(pred_rendered_as_crosswalk.reshape(-1, self.renderer_H * self.renderer_W),
                                             gt_rendered_as_crosswalk.reshape(-1, self.renderer_H * self.renderer_W),
                                             already_sigmoided=True)
            cost_matrix[:, gt_non_crosswalk_indexs] = cost_polygon
            cost_matrix[:, gt_crosswalk_indexes] = cost_crosswalk
        else:
            cost_matrix[:, gt_selection_indexes] = cost_polygon
        return cost_matrix * self.weight


class RenderedMaskDiceLoss(object):
    def __init__(self, size, polygon_class_ids, weight=10., inv_smoothness=2.0, category_dict=None):
        self.weight = weight
        self.renderer_lane = SoftLane(inv_smoothness, 'boundary')
        self.renderer_polygon = SoftPolygon(inv_smoothness, 'mask')
        self.renderer_H, self.renderer_W = size
        self.polygon_class_ids = polygon_class_ids
        self.inv_smoothness = inv_smoothness
        # Render crosswalk as polygon
        self.render_crosswalk_polygon = False
        self.crosswalk_class_id = -1
        for idx in polygon_class_ids:
            if 'crosswalk' in category_dict[idx]:
                self.crosswalk_class_id = idx
                self.render_crosswalk_polygon = True
                break

    def __call__(self, pred_cls, pred_pts, gt_labels, gt_pts, pred_crosswalk_wide=None, gt_crosswalk_wide=None):
        num_preds = pred_cls.shape[0]
        num_gts = gt_labels.shape[0]
        assert pred_cls.shape[0] == pred_pts.shape[0]
        assert gt_labels.shape[0] == gt_pts.shape[0]
        assert pred_pts.shape[-1] == 2
        assert gt_pts.shape[-1] == 2
        scale = torch.tensor([self.renderer_W, self.renderer_H], device=pred_pts.device).view(1, 1, 2)
        pred_pts = pred_pts * scale
        gt_pts = gt_pts * scale
        polygon_class_ids_tensor = torch.tensor(self.polygon_class_ids, device=gt_labels.device)
        if self.render_crosswalk_polygon:
            crosswalk_class_id_tensor = torch.tensor([self.crosswalk_class_id], device=gt_labels.device)
        pred_selection_indexes = torch.isin(gt_labels, polygon_class_ids_tensor)
        pred_rendered_as_lanes = self.renderer_lane(pred_pts[~pred_selection_indexes], self.renderer_W, self.renderer_H)

        if self.render_crosswalk_polygon:
            pred_crosswalk_indexes = torch.isin(gt_labels, crosswalk_class_id_tensor)
            pred_crosswalk_pts = pred_pts[pred_crosswalk_indexes]
            pred_crosswalk_pts = expand_line_to_polygon(pred_crosswalk_pts, pred_crosswalk_wide[pred_crosswalk_indexes])
            pred_pts_polygon = pred_pts.clone()
            pred_pts_polygon[pred_crosswalk_indexes] = pred_crosswalk_pts
            pred_rendered_as_polygons = self.renderer_polygon(
                pred_pts_polygon[pred_selection_indexes], self.renderer_W, self.renderer_H
            )
        else:
            pred_rendered_as_polygons = self.renderer_polygon(
                pred_pts[pred_selection_indexes], self.renderer_W, self.renderer_H
            )

        with torch.no_grad():
            gt_selection_indexes = torch.isin(gt_labels, polygon_class_ids_tensor)
            gt_rendered_as_lanes = self.renderer_lane(gt_pts[~gt_selection_indexes], self.renderer_W, self.renderer_H)

            if self.render_crosswalk_polygon:
                gt_crosswalk_indexes = torch.isin(gt_labels, crosswalk_class_id_tensor)
                gt_crosswalk_pts = expand_line_to_polygon(gt_pts[gt_crosswalk_indexes],
                                                          gt_crosswalk_wide[gt_crosswalk_indexes])
                gt_pts_polygon = gt_pts.clone()
                gt_pts_polygon[gt_crosswalk_indexes] = gt_crosswalk_pts
                gt_rendered_as_polygons = self.renderer_polygon(
                    gt_pts_polygon[gt_selection_indexes], self.renderer_W, self.renderer_H
                )
            else:
                gt_rendered_as_polygons = self.renderer_polygon(
                    gt_pts[gt_selection_indexes], self.renderer_W, self.renderer_H
                )
            rendered_gt = torch.zeros((num_gts, self.renderer_H, self.renderer_W), device=gt_pts.device)
            rendered_gt[~gt_selection_indexes] = gt_rendered_as_lanes
            rendered_gt[gt_selection_indexes] = gt_rendered_as_polygons

        # select rendering predictions to produce loss based on matching results
        pred_rendered_masks = torch.zeros((num_preds, self.renderer_H, self.renderer_W), device=pred_pts.device)
        pred_rendered_masks[~pred_selection_indexes] = pred_rendered_as_lanes
        pred_rendered_masks[pred_selection_indexes] = pred_rendered_as_polygons

        loss = mask_dice_loss(pred_rendered_masks.reshape(-1, self.renderer_H * self.renderer_W),
                              rendered_gt.reshape(-1, self.renderer_H * self.renderer_W),
                              num_masks=num_gts,
                              already_sigmoided=True)
        return loss * self.weight, rendered_gt


def expand_line_to_polygon(points, widths):
    n, num_pts, _ = points.shape
    directions = torch.zeros_like(points)
    directions[:, 1:num_pts - 1] = points[:, 2:] - points[:, :-2]
    directions[:, 0] = points[:, 1] - points[:, 0]
    directions[:, -1] = points[:, -1] - points[:, -2]
    normals = torch.stack([-directions[..., 1], directions[..., 0]], dim=-1)
    normals = normals / (torch.norm(normals, dim=-1, keepdim=True) + 1e-8)
    offsets = normals * (widths / 2.0)
    left_points = points + offsets
    right_points = points - offsets
    right_points_rev = right_points.flip(dims=[1])
    polygon_points = torch.cat([left_points, right_points_rev], dim=1)
    total_points = polygon_points.shape[1]
    indices = torch.linspace(0, total_points - 1, steps=num_pts).long()
    sampled_points = polygon_points[:, indices, :]
    return sampled_points


class GeometricLoss(nn.Module):
    def __init__(self, loss_weight, intra_loss_weight, inter_loss_weight, temporal_loss_weight=None):
        super(GeometricLoss, self).__init__()
        self.reduction = 'mean'
        self.loss_weight = loss_weight
        self.intra_loss_weight = intra_loss_weight
        self.inter_loss_weight = inter_loss_weight
        self.temporal_loss_weight = temporal_loss_weight
        self.loss_geo = F.l1_loss

    @staticmethod
    def compute_intra_geometrics(x):
        offset_x = x - torch.roll(x, shifts=1, dims=1)
        norm_offset_x = torch.norm(offset_x, p=2, dim=-1)
        rl_offset_x = torch.roll(offset_x, shifts=1, dims=-2)
        norm_rl_offset_x = torch.roll(norm_offset_x, shifts=1, dims=-1)
        norms = norm_offset_x * norm_rl_offset_x
        # compute length
        length = norm_offset_x.flatten()
        # compute dot
        dots = torch.sum(offset_x * rl_offset_x, dim=-1) / (norms + 1e-6)
        dots = dots.flatten()
        # compute cross products
        crosses = (offset_x[..., 0] * rl_offset_x[..., 1] - offset_x[..., 1] * rl_offset_x[..., 0]) / (norms + 1e-6)
        crosses = crosses.flatten()
        return length, dots, crosses

    @staticmethod
    def compute_inter_geometrics(x, offset_x):
        N = x.shape[0]  # number of instances
        device = x.device
        # Get indices for lower triangle without diagonal
        indices = torch.tril_indices(N, N, offset=-1, device=device)
        i_idx, j_idx = indices[1], indices[0]

        # Gather pairs
        x_i = x[i_idx].unsqueeze(2)
        x_j = x[j_idx].unsqueeze(1)

        offset_x_i = offset_x[i_idx].unsqueeze(2)
        offset_x_j = offset_x[j_idx].unsqueeze(1)

        # Compute lengths
        length = torch.norm(x_i - x_j, p=2, dim=-1)

        # Compute norms for dot product and cross product
        norm = torch.norm(offset_x, p=2, dim=-1)
        norm_i = norm[i_idx]
        norm_j = norm[j_idx]
        norms = norm_i.unsqueeze(2) * norm_j.unsqueeze(1) + 1e-6

        # Compute dot products
        dots = torch.sum(offset_x_i * offset_x_j, dim=-1) / norms

        # Compute cross products correctly
        crosses = (offset_x_i[..., 0] * offset_x_j[..., 1] -
                   offset_x_i[..., 1] * offset_x_j[..., 0]) / norms

        return length, dots, crosses

    @staticmethod
    def compute_temporal_geometrics(prev_x, prev_offset_x, cur_x, cur_offset_x):
        x_src = prev_x.unsqueeze(0).unsqueeze(3)
        x_tgt = cur_x.unsqueeze(1).unsqueeze(2)
        length = torch.norm(x_src - x_tgt, p=2, dim=-1).flatten(0, 1)
        offset_x_src = prev_offset_x.unsqueeze(0).unsqueeze(3)
        offset_x_tgt = cur_offset_x.unsqueeze(1).unsqueeze(2)
        offset_x_tgt_cross = torch.stack([offset_x_tgt[..., 1], -offset_x_tgt[..., 0]], dim=-1)
        # compute norms for dot product and cross product
        norm_prev_offset_x = torch.norm(prev_offset_x, p=2, dim=-1)
        norm_cur_offset_x = torch.norm(cur_offset_x, p=2, dim=-1)
        norms_src = norm_prev_offset_x.unsqueeze(0).unsqueeze(3)
        norms_tgt = norm_cur_offset_x.unsqueeze(1).unsqueeze(2)
        norms = norms_src * norms_tgt + 1e-6  # Avoid division by zero
        # compute dot products and normalize
        dots = ((offset_x_src * offset_x_tgt).sum(dim=-1) / norms)
        # compute cross products and normalize
        crosses = ((offset_x_src * offset_x_tgt_cross).sum(dim=-1) / norms)
        return length, dots.flatten(), crosses.flatten()

    def forward(self, pred, target, indices, temporal_len, weight=None, reduction_override=None):
        reduction = (reduction_override if reduction_override else self.reduction)
        normalized_target = target
        # intra, shape
        intra_loss = 0
        ft_preds = pred
        ft_targets = normalized_target
        length_preds, dot_preds, cross_preds = self.compute_intra_geometrics(ft_preds)
        length_targets, dot_targets, cross_targets = self.compute_intra_geometrics(ft_targets)
        intra_loss += self.loss_geo(length_preds, length_targets, weight, reduction=reduction)
        intra_loss += self.loss_geo(dot_preds, dot_targets, weight, reduction=reduction)
        intra_loss += self.loss_geo(cross_preds, cross_targets, weight, reduction=reduction)
        # inter, relation
        inter_loss = 0
        temporal_loss = 0
        re_preds_list = []
        re_targets_list = []
        tmp_valid_list = []
        start = 0
        prev_gt_size = 0
        for i, (_, cur_gt_indice) in enumerate(indices):
            cur_gt_size = len(cur_gt_indice)
            if cur_gt_size > 0:
                re_preds_list.append(pred[start:start + cur_gt_size])
                re_targets_list.append(normalized_target[start:start + cur_gt_size])
                if prev_gt_size > 0 and i % temporal_len != 0:
                    tmp_valid_list.append(1)
                else:
                    tmp_valid_list.append(0)
            start = start + cur_gt_size
            prev_gt_size = cur_gt_size

        for idx in range(len(re_preds_list)):
            ft_preds = re_preds_list[idx]
            ft_targets = re_targets_list[idx]
            ft_offset_preds = ft_preds - torch.roll(ft_preds, shifts=1, dims=1)
            ft_offset_targets = ft_targets - torch.roll(ft_targets, shifts=1, dims=1)
            if ft_preds.shape[0] > 1:  # not calculate inter loss for single instance
                length_preds, dot_preds, cross_preds = self.compute_inter_geometrics(ft_preds, ft_offset_preds)
                length_targets, dot_targets, cross_targets = self.compute_inter_geometrics(ft_targets,
                                                                                           ft_offset_targets)
                inter_loss += self.loss_geo(length_preds, length_targets, weight, reduction=reduction)
                inter_loss += self.loss_geo(dot_preds, dot_targets, weight, reduction=reduction)
                inter_loss += self.loss_geo(cross_preds, cross_targets, weight, reduction=reduction)

            if self.temporal_loss_weight is not None and tmp_valid_list[idx] == 1:
                length_preds, dot_preds, cross_preds = self.compute_temporal_geometrics(prev_ft_preds,
                                                                                        prev_ft_offset_preds, ft_preds,
                                                                                        ft_offset_preds)
                length_targets, dot_targets, cross_targets = self.compute_temporal_geometrics(prev_ft_targets,
                                                                                              prev_ft_offset_targets,
                                                                                              ft_targets,
                                                                                              ft_offset_targets)
                temporal_loss += self.loss_geo(length_preds, length_targets, weight, reduction=reduction)
                temporal_loss += self.loss_geo(dot_preds, dot_targets, weight, reduction=reduction)
                temporal_loss += self.loss_geo(cross_preds, cross_targets, weight, reduction=reduction)
            prev_ft_preds = ft_preds
            prev_ft_offset_preds = ft_offset_preds
            prev_ft_targets = ft_targets
            prev_ft_offset_targets = ft_offset_targets

        if self.inter_loss_weight is not None or self.intra_loss_weight is not None:
            loss = 0
            if self.inter_loss_weight is not None:
                loss += self.inter_loss_weight * inter_loss
            else:
                loss += inter_loss
            if self.intra_loss_weight is not None:
                loss += self.intra_loss_weight * intra_loss
            else:
                loss += intra_loss
        else:
            loss = intra_loss + inter_loss

        if self.temporal_loss_weight is not None:
            loss += self.temporal_loss_weight * temporal_loss
        return loss * self.loss_weight
