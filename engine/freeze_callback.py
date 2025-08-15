from pytorch_lightning.callbacks import BaseFinetuning
from pytorch_lightning.utilities import rank_zero_info


class FreezeCallback(BaseFinetuning):
    def __init__(self, train_bn=False):
        super().__init__()
        self.train_bn = train_bn

    def freeze_before_training(self, pl_module):
        for module_name, module in pl_module.model.items():
            should_freeze = pl_module.should_freeze(module_name)
            if should_freeze:
                rank_zero_info(f"[FreezeCallback] freezing module: {module_name}")
                self.freeze(module, self.train_bn)

    def finetune_function(self, pl_module, epoch, optimizer):
        pass

    def on_train_epoch_start(self, trainer, pl_module):
        super().on_train_epoch_start(trainer, pl_module)
        if self.train_bn:
            return

        for module_name, module in pl_module.model.items():
            should_freeze = pl_module.should_freeze(module_name)
            if should_freeze:
                module.eval()
