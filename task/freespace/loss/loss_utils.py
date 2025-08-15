import torch

try:
    from itertools import ifilterfalse
except ImportError:  # py3k
    from itertools import filterfalse as ifilterfalse
from util.misc import as_list
import torch.nn.functional as F


def weight_reduce_loss(loss, weight, reduction="mean", avg_factor=None, inplace=False):
    if weight is not None:
        if inplace:
            loss *= weight
        else:
            loss = loss * weight

    if avg_factor is None:
        if callable(reduction):
            return reduction(loss)
        if reduction == "mean":
            return loss.mean()
        elif reduction == "sum":
            return loss.sum()
        elif reduction == "none":
            return loss
    else:
        # if reduction is mean, then average the loss by avg_factor
        if reduction == "mean":
            loss = loss.sum() / avg_factor
        # if reduction is 'none', then do nothing, otherwise raise an error
        elif reduction != "none":
            raise ValueError('avg_factor can not be used with reduction="sum"')
    return loss


def FocalLossV2(pred, target, weight=None, avg_factor=None, reduction="mean"):
    from_logits = True
    alpha = 0.25
    gamma = 2.0
    loss_weight = 1.0
    eps = 1.0e-12
    pred = pred.float()

    if from_logits:
        pred = pred.sigmoid()
    pt = torch.where(torch.eq(target, 1), pred, 1 - pred)
    t = torch.ones_like(target)
    at = torch.where(torch.eq(target, 1), alpha * t, (1 - alpha) * t)
    loss = (-at * torch.pow((1 - pt), gamma) * torch.log(torch.clip_(pt, min=eps, max=1.0)))
    if weight is not None:
        assert pred.shape[2:] == weight.shape[2:]

    loss = weight_reduce_loss(
        loss.float(), weight.float(), reduction, avg_factor=avg_factor
    )
    return loss * loss_weight


# lovasz_softmax loss
# reference https://github.com/bermanmaxim/LovaszSoftmax/blob/master/pytorch/lovasz_losses.py
def lovasz_grad(gt_sorted):
    """
    Computes gradient of the Lovasz extension w.r.t sorted errors
    """
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1. - intersection / union
    if p > 1:  # cover 1-pixel case
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax(preds, labels, classes='present', per_image=False, ignore=None):
    """
    Multi-class Lovasz-Softmax loss
      probas: [B, C, H, W] Tensor, class probabilities at each prediction (between 0 and 1).
              Interpreted as binary (sigmoid) output with outputs of size [B, H, W].
      labels: [B, H, W] Tensor, ground truth labels (between 0 and C - 1)
      classes: 'all' for all, 'present' for classes present in labels, or a list of classes to average.
      per_image: compute the loss per image instead of per batch
      ignore: void class labels
    """
    preds = preds.sigmoid()
    if per_image:
        loss = mean(lovasz_softmax_flat(*flatten_probas(prob.unsqueeze(0), lab.unsqueeze(0), ignore), classes=classes)
                    for prob, lab in zip(preds, labels))
    else:
        loss = lovasz_softmax_flat(*flatten_probas(preds, labels, ignore), classes=classes)
    return loss


def lovasz_softmax_flat(preds, labels, classes='present'):
    """
    Multi-class Lovasz-Softmax loss
      probas: [P, C] Tensor, class probabilities at each prediction (between 0 and 1)
      labels: [P] Tensor, ground truth labels (between 0 and C - 1)
      classes: 'all' for all, 'present' for classes present in labels, or a list of classes to average.
    """
    if preds.numel() == 0:
        return 0.0
    C = preds.size(1)
    losses = []
    class_to_sum = list(range(C)) if classes in ['all', 'present'] else classes
    for c in class_to_sum:
        fg = (labels == c).float()
        if classes == 'present' and fg.sum() == 0:
            continue
        if C == 1:
            if len(classes) > 1:
                raise ValueError('Sigmoid output possible only with 1 class')
            class_pred = preds[:, 0]
        else:
            class_pred = preds[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)

        perm = perm.data
        fg_sorted = fg[perm]

        losses.append(torch.dot(errors_sorted, lovasz_grad(fg_sorted)))
    return mean(losses)


def flatten_probas(preds, labels, ignore=None):
    """
    Flattens predictions in the batch
    """
    if preds.dim() == 3:
        # assumes output of a sigmoid layer
        B, H, W = preds.size()
        preds = preds.view(B, 1, H, W)
    B, C, H, W = preds.size()
    preds = preds.permute(0, 2, 3, 1).contiguous().view(-1, C)  # B * H * W, C = P, C
    labels = labels.view(-1)

    if ignore is None:
        return preds, labels
    valid = (labels != ignore)
    vprobas = preds[valid.nonzero().squeeze()]
    vlabels = labels[valid]
    return vprobas, vlabels


def mean(l, ignore_nan=False, empty=0):
    l = iter(l)
    if ignore_nan:
        l = ifilterfalse(torch.isnan, l)
    try:
        n = 1
        acc = next(l)
    except StopIteration:
        if empty == 'raise':
            raise ValueError('Empty mean')
        return empty
    for n, v in enumerate(l, 2):
        acc += v
    if n == 1:
        return acc
    return acc / n


def binary_cross_entropy(pred, target, weight, reduction, avg_factor, class_weight=None, ignore_index=None, **kwargs):
    """Measure binary cross entropy between target and pred
    logits, then apply element-wise weight and reduce loss.

    Args:
        pred (Tensor): Logits Tensor of arbitrary shape.
        target (Tensor): Tensor of the same shape as pred.
        weight (Tensor): Element-wise weight loss weight.
        reduction (str): The method used to reduce the loss. Options are
            [`none`, `mean`, `sum`].
        avg_factor (float): Average factor that is used to average the loss.
        class_weight (Tensor, optional): Weight of each class, must be a vector
            with length equal to the number of classes.
    """
    # weighted element-wise losses
    if weight is not None:
        weight = weight.float()
    if ignore_index is not None:
        mask = target != ignore_index
        target = target.float()
        target[~mask] = 0

    loss = F.binary_cross_entropy_with_logits(
        pred, target.float(), pos_weight=class_weight, reduction="none"
    )
    loss = loss * mask
    # do the reduction for the weighted loss
    loss = weight_reduce_loss(
        loss.float(), weight, reduction=reduction, avg_factor=avg_factor
    )

    return loss


def cross_entropy(pred, target, weight=None, reduction="mean",
                  avg_factor=None, class_weight=None, ignore_index=255):
    """Calculate the cross entropy loss using F.cross_entropy,
    then apply element-wise weight and reduce loss.

    Args:
        pred (torch.Tensor): Same as F.cross_entropy, Logits Tensor.
        target (torch.Tensor): Same as F.cross_entropy.
        weight (torch.Tensor): Element-wise weight loss weight.
        reduction (str): The method used to reduce the loss. Options are
            [`none`, `mean`, `sum`].
        avg_factor (float): Average factor that is used to average the loss.
        class_weight : a manual rescaling weight given to each class. If given,
            has to be a Tensor of size `C`.
        ignore_index (int, optional): Specifies a target value that is ignored
            and does not contribute to the input gradient.
    """
    # element-wise losses
    loss = F.cross_entropy(pred, target.long(), weight=class_weight,
                           reduction="none", ignore_index=ignore_index)
    # apply weights and do the reduction
    if weight is not None:
        weight = weight.float()
        loss = loss * weight
        if weight.sum() == 0:
            return loss.sum()
        loss = loss.sum() / weight.sum()
    else:
        loss = weight_reduce_loss(loss.float(), weight, reduction, avg_factor)

    return loss


def CrossEntropyLoss(pred, target, weight=None, loss_weight=1, class_weight=None,
                     ignore_index=255, avg_factor=None, reduction="mean", use_sigmoid=True):
    loss_cls = None
    if pred is not None:
        preds = as_list(pred)
        if class_weight is not None:
            class_weight = preds[0].new_tensor(class_weight)
            class_weight = class_weight
        else:
            class_weight = None
        loss_cls = 0
        for each_pred in preds:
            if use_sigmoid:
                if class_weight is not None:
                    class_weight = class_weight.view(1, len(class_weight), 1, 1)
                loss_cls += loss_weight * binary_cross_entropy(each_pred, target, weight, reduction=reduction,
                                                               avg_factor=avg_factor, class_weight=class_weight,
                                                               ignore_index=ignore_index)
            else:
                loss_cls += loss_weight * cross_entropy(each_pred, target, weight, reduction=reduction,
                                                        avg_factor=avg_factor, class_weight=class_weight,
                                                        ignore_index=ignore_index)
    return loss_cls


def Smooth_l1(pred, target, weight=None, avg_factor=None, loss_weight=None, ignore_index=4.1):
    """
    Args:
        pred: The prediction.
        target: The learning target of the prediction.
        weight: The weight of loss for each
            prediction. Defaults to None.
        avg_factor: Normalized factor.
    """
    beta = 1.0
    reduction = "mean"
    # convert to float32 while using amp
    # Create a mask for the elements that should be ignored

    mask = target != ignore_index
    if mask.sum() > 0:
        # Apply mask to both input and target
        pred = pred.squeeze(1)[mask]
        target = target[mask]

        pred = pred.float()
        diff = torch.abs(pred - target)
        loss = torch.where(diff < beta, 0.5 * diff * diff / beta, diff - 0.5 * beta)

        loss = weight_reduce_loss(loss=loss, weight=weight, reduction=reduction,
                                  avg_factor=avg_factor)
    else:
        loss = torch.tensor(0.0, requires_grad=True)
    if loss_weight:
        loss *= loss_weight
    return loss
