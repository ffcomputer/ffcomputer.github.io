import torch
import torch.nn.functional as F
import torch.distributed as dist


def get_src_permutation_idx(indices):
    batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    src_idx = torch.cat([src for (src, _) in indices])
    return batch_idx, src_idx


def sigmoid_focal_loss(preds, trues, category_weight, mask=None):
    alpha = 0.25
    gamma = 2.0
    preds_sigmoid = preds.sigmoid()
    pt = (1 - preds_sigmoid) * trues + preds_sigmoid * (1 - trues)
    focal_weight = (alpha * trues + (1 - alpha) * (1 - trues)) * pt.pow(gamma)
    loss = F.binary_cross_entropy_with_logits(preds, trues, reduction='none') * focal_weight
    for class_idx, weight in enumerate(category_weight):
        loss[:, :, class_idx] *= weight
    if mask is not None:
        loss *= mask
    return loss.sum()


def focal_loss(preds, trues, exponent=4, eps=1e-6, pos_scale=1, loss_weight=[1, 1, 1]):
    pos_inds = trues.eq(1).type_as(trues)
    neg_inds = trues.lt(1).type_as(trues)
    neg_weights = torch.pow(1 - trues, exponent)
    pos_loss = torch.log(preds + eps) * torch.pow(1 - preds, 2) * pos_inds
    neg_loss = torch.log(1 - preds + eps) * torch.pow(preds, 2) * neg_weights * neg_inds

    num_pos = pos_inds.sum()
    if num_pos != 0:
        pos_loss /= num_pos
        neg_loss /= num_pos

    # class weight
    for class_idx, weight in enumerate(loss_weight):
        pos_loss[:, class_idx, :, :] *= weight

    pos_loss = pos_loss.sum()
    neg_loss = neg_loss.sum()

    if num_pos == 0:
        loss = - neg_loss
    else:
        loss = - (pos_loss * pos_scale + neg_loss)

    return loss


def get_num_of_real_obj(labels):
    num = 0
    for label in labels:
        if (label == -1).all():
            # here we can break it instead of continue,
            # because it's in order when we fill gt to tensors in preprocessor.
            break
        num += 1
    return num


def reduce_mean(tensor):
    """"Obtain the mean of tensor on different GPUs."""
    if not (dist.is_available() and dist.is_initialized()):
        return tensor
    tensor = tensor.clone()
    dist.all_reduce(tensor.div_(dist.get_world_size()), op=dist.ReduceOp.SUM)
    return tensor
