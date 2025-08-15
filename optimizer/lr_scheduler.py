import math
from torch.optim.lr_scheduler import _LRScheduler


class WarmUpCosineAnnealingLR(_LRScheduler):
    def __init__(self, optimizer, T_warmup, T_max, warmup_ratio, eta_min, last_epoch=-1):
        self.T_warmup = T_warmup
        self.T_max = T_max
        self.warmup_ratio = warmup_ratio
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.T_warmup:
            # Warm-up phase
            return [(base_lr - base_lr * self.warmup_ratio) * self.last_epoch / self.T_warmup +
                    base_lr * self.warmup_ratio for base_lr in self.base_lrs]
        else:
            # Cosine Annealing phase
            return [self.eta_min + (base_lr - self.eta_min) *
                    (1 + math.cos(math.pi * (self.last_epoch -
                                             self.T_warmup) / (self.T_max - self.T_warmup))) / 2
                    for base_lr in self.base_lrs]
