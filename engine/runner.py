import logging
import os
import torch
from functools import partial
from pytorch_lightning import seed_everything
from pytorch_lightning import Trainer
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.utilities import rank_zero_info
from engine.freeze_callback import FreezeCallback
from engine.load_and_save_callback import LoadAndSaveCallback, QATCallback, SaveOnExceptionCallback
from model.bev_net import BevNet
import horizon_plugin_pytorch as horizon


class Runner:
    def __init__(self, config):
        self.config = config
        self.phase = config['Global']['phase']
        self.stage = config['Global']['stage']
        assert self.stage in ("float", "calib", "qat")

        self.net = BevNet(config)
        self._init_path()
        seed_everything(1234, True)
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path, exist_ok=True)
        self.logger = self.setup_logger(os.path.join(self.save_path, "output.log"))

    def setup_logger(self, log_file_path):
        file_handler = logging.FileHandler(log_file_path)
        file_handler.setLevel(logging.INFO)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        lightning_logger = logging.getLogger("pytorch_lightning")
        lightning_logger.propagate = False
        lightning_logger.setLevel(logging.INFO)

        if lightning_logger.hasHandlers():
            lightning_logger.handlers.clear()

        lightning_logger.addHandler(file_handler)
        lightning_logger.addHandler(console_handler)
        return lightning_logger

    def _init_path(self):
        self.save_path = self.config['Global']['save_path']
        self.tb_path = self.config['Global']['tb_path']
        assert self.save_path != ''
        if self.save_path.endswith('/'):
            self.save_path = self.save_path[:-1]
        if 'load_from' in self.config['Global']:
            self.load_from = self.config['Global']['load_from']
            if self.load_from.endswith('/'):
                self.load_from = self.load_from[:-1]
            if self.load_from != '' and not self.load_from.endswith('.ckpt'):
                self.load_from = os.path.join(self.load_from, 'model', 'last.ckpt')
        else:
            self.load_from = ''

        if 'resume_ckpt' in self.config['Global']:
            self.resume_ckpt = self.config['Global']['resume_ckpt']
        else:
            self.resume_ckpt = False

        if self.resume_ckpt:
            assert self.load_from != ''

    def get_strategy(self):
        if self.stage == 'float':
            strategy = 'ddp'
        elif self.stage == 'qat' or self.stage == 'calib':
            strategy = 'ddp_find_unused_parameters_true'
        else:
            assert False
        return strategy

    def train(self):
        train_callbacks = [FreezeCallback()]
        if self.stage == 'float':
            partial_load_and_save_callback = partial(LoadAndSaveCallback, load_from=self.load_from)
        else:
            partial_load_and_save_callback = partial(QATCallback, load_from=self.load_from, config=self.config)
        train_callbacks.append(SaveOnExceptionCallback(dirpath=os.path.join(self.save_path, 'model'), save_every_n_steps=self.config['Train'].get('save_every_n_steps')))
        ckpt_callback_config = {
            'dirpath': os.path.join(self.save_path, 'model'),
            'filename': "ckpt-{epoch:03d}",
            'save_last': True,
            'save_top_k': -1,
            'save_weights_only': False,
            'every_n_epochs': self.config['Train'].get('eval_every_epoch', None) if self.stage != 'qat' else None,
            'save_on_train_epoch_end': True,
            'every_n_train_steps': self.config['Train']['every_n_train_steps'] if self.stage == 'qat' else None,
        }
        train_callbacks.append(partial_load_and_save_callback(**ckpt_callback_config))

        tensorboard_logger = pl_loggers.TensorBoardLogger(
            save_dir=self.tb_path, name='train_log', version=''
        )
        max_epochs = -1
        max_steps = -1
        val_check_interval = None
        check_val_every_n_epoch = None
        if self.stage == 'float':
            check_val_every_n_epoch = self.config['Train'].get('eval_every_epoch', None)
            max_epochs = self.config['Train']['max_epoch']
        elif self.stage == 'qat':
            max_epochs = self.config['Train']['max_epoch']
            val_check_interval = self.config['Train'].get('every_n_train_steps', None)
        elif self.stage == 'calib':
            max_steps = self.config['Train'].get('max_steps', -1)
            val_check_interval = self.config['Train'].get('every_n_train_steps', -1) - 1

        # profile = True
        # if profile:
        #     from pytorch_lightning.profilers.pytorch import PyTorchProfiler
        #     profiler = PyTorchProfiler(dirpath = os.path.join(self.save_path, 'profiler'),
        #                                 filename='profiler')
        #     max_steps = 200
        trainer = Trainer(
            max_epochs=max_epochs,
            max_steps=max_steps,
            devices=int(os.getenv('NUM_GPUS_PER_MACHINE')),
            num_nodes=int(os.getenv('NUM_MACHINES')),
            accelerator='gpu',
            strategy=self.get_strategy(),
            sync_batchnorm=self.config['Train']['sync_batchnorm'],
            logger=tensorboard_logger,
            default_root_dir=self.save_path,
            check_val_every_n_epoch=check_val_every_n_epoch,
            val_check_interval=val_check_interval,
            callbacks=train_callbacks,
            benchmark=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,  # set -1 if we want to open it
            precision=32
        )

        if self.resume_ckpt:
            trainer.fit(self.net, ckpt_path=self.load_from)
        else:
            trainer.fit(self.net)

    def _common_eval_and_predict(self, name):
        assert name in ['eval', 'infer']
        tensorboard_logger = pl_loggers.TensorBoardLogger(
            save_dir=self.save_path, name=name + '_log', version=''
        )
        evaluator_or_predictor = Trainer(
            devices=int(os.getenv('NUM_GPUS_PER_MACHINE')),
            num_nodes=int(os.getenv('NUM_MACHINES')),
            accelerator="gpu",
            strategy='ddp',
            logger=tensorboard_logger,
            enable_progress_bar=True,
            precision=32
        )
        rank_zero_info(f"load checkpoint at {self.load_from}")
        if self.load_from.startswith("http"):
            checkpoint = torch.hub.load_state_dict_from_url(self.load_from,
                                                            map_location="cpu",
                                                            progress=False)
        else:
            checkpoint = torch.load(self.load_from, map_location="cpu")
        if self.stage == "float":
            # if seg_head_type in MapHead is not None, change it to False before evaluation
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            state_dict = filter_ckpt_keys(state_dict, filter_keys_list=['seg_branch'])
            miss, unexpected = self.net.load_state_dict(state_dict, strict=False)
            rank_zero_info(f"miss key: {miss}")
            rank_zero_info(f"unexpected key: {unexpected}")
        else:
            callback = QATCallback(self.load_from, self.config)
            callback.convert(self.net)
            miss, unexpected = self.net.load_state_dict(checkpoint, strict=False)
            rank_zero_info(f"miss key: {miss}")
            rank_zero_info(f"unexpected key: {unexpected}")
            for _, module in self.net.model.items():
                if self.net.phase == "validation":
                    module.eval()
                    horizon.quantization.set_fake_quantize(module, horizon.quantization.FakeQuantState.VALIDATION)

        if name == 'eval':
            evaluator_or_predictor.validate(self.net)
        else:
            evaluator_or_predictor.predict(self.net)

    def eval(self):
        self._common_eval_and_predict('eval')

    def predict(self):
        self._common_eval_and_predict('infer')


def filter_ckpt_keys(state_dict, filter_keys_list):
    assert isinstance(filter_keys_list, list)
    new_state_dict = {}
    for key, value in state_dict.items():
        if not any(target_key in key for target_key in filter_keys_list):
            new_state_dict[key] = value
    return new_state_dict
