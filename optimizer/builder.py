import torch
import inspect
from util.registry import Registry
from optimizer.lr_scheduler import WarmUpCosineAnnealingLR

OPTIMIZER = Registry("Optimizer")
OPTIMIZER.register_module("SGD", module_class=torch.optim.SGD)
OPTIMIZER.register_module("Adam", module_class=torch.optim.Adam)
OPTIMIZER.register_module("AdamW", module_class=torch.optim.AdamW)

LRSCHEDULER = Registry("LrScheduler")
LRSCHEDULER.register_module("MultiStepLR", module_class=torch.optim.lr_scheduler.MultiStepLR)
LRSCHEDULER.register_module("CosineAnnealingLR", module_class=torch.optim.lr_scheduler.CosineAnnealingLR)
LRSCHEDULER.register_module("WarmUpCosineAnnealingLR", module_class=WarmUpCosineAnnealingLR)
LRSCHEDULER.register_module("ExponentialLR", module_class=torch.optim.lr_scheduler.ExponentialLR)


def build_optimizer(optimizer_type, params):
    optimizer_cls = OPTIMIZER.get(optimizer_type)
    return optimizer_cls(params)


def build_lr_scheduler(lr_scheduler_config, optimizer):
    lr_scheduler_config = lr_scheduler_config.copy()
    lr_scheduler_type = lr_scheduler_config.pop("type")
    lr_scheduler_cls = LRSCHEDULER.get(lr_scheduler_type)

    required_args = inspect.getfullargspec(lr_scheduler_cls).args
    kwargs = {}
    for args in required_args:
        if args in lr_scheduler_config:
            kwargs[args] = lr_scheduler_config[args]
    return lr_scheduler_cls(optimizer, **kwargs)
