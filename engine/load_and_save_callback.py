import os
import sys
import torch
import logging
import yaml
import signal
import atexit
import traceback
from typing import Callable, Dict, Optional
from util.config_util import load_yaml, is_rank_zero
from task.map.head.sub_head.map_sparse_head import MapSparse4DHead
from collections import OrderedDict
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.utilities import rank_zero_info
import torch.distributed as dist
from pytorch_lightning import Trainer, LightningModule, Callback
from dataset.util.collate import collate_3d
import horizon_plugin_pytorch as horizon
from horizon_plugin_pytorch.dtype import qint16, qint8
from horizon_plugin_pytorch.quantization.qconfig import (
    get_default_qconfig,
    get_qconfig,
    MSEObserver,
    default_qat_8bit_qconfig,
    default_calib_8bit_fake_quant_qconfig,
    default_qat_8bit_fixed_act_fake_quant_qconfig,
    default_qat_8bit_weight_16bit_fixed_act_fake_quant_qconfig,
    default_qat_8bit_weight_16bit_act_fake_quant_qconfig,
    default_calib_8bit_weight_16bit_act_fake_quant_qconfig,
    default_qat_8bit_weight_32bit_out_fake_quant_qconfig,
    default_calib_8bit_weight_32bit_out_fake_quant_qconfig,
)
from horizon_plugin_pytorch.quantization.qconfig_template import (
    ModuleNameQconfigSetter,
    default_qat_qconfig_setter,
    default_calibration_qconfig_setter,
    calibration_8bit_weight_16bit_act_qconfig_setter,
    sensitive_op_calibration_8bit_weight_16bit_act_qconfig_setter,
    default_qat_fixed_act_qconfig_setter,
    qat_8bit_weight_16bit_fixed_act_qconfig_setter,
    qat_8bit_weight_16bit_act_qconfig_setter,
    sensitive_op_qat_8bit_weight_16bit_fixed_act_qconfig_setter,
    sensitive_op_qat_8bit_weight_16bit_act_qconfig_setter,
)
from model.msda.base_msda import HorizonMultiScaleDeformableAttention as HorizonMSDeformAttn
from torch.utils._pytree import tree_flatten, tree_unflatten
from task.obstacle.head.sparse4d_util.bbox3d import LastFrameInfo
from task.obstacle.head.obstacle_sparse4d_head import ObstacleSparse4DHead

calib_weight_act_both_int16_qconfig = get_qconfig(
    observer=MSEObserver,
    weight_dtype=qint16,
    out_dtype=qint16,
)
calib_weight_act_both_int8_qconfig = get_qconfig(
    observer=MSEObserver,
    weight_dtype=qint8,
    out_dtype=qint8,
)
qat_weight_act_both_int16_qconfig = get_qconfig(
    weight_dtype=qint16,
    out_dtype=qint16,
    fix_scale=True,
)
qat_weight_act_both_int8_qconfig = get_qconfig(
    weight_dtype=qint8,
    out_dtype=qint8,
    fix_scale=True,
)


class LoadAndSaveCallback(ModelCheckpoint):
    def __init__(self, load_from, *args, **kwargs):
        if load_from != '':
            self.load_from = load_from
            if load_from.startswith('http'):
                self.checkpoint = torch.hub.load_state_dict_from_url(
                    load_from, map_location="cpu", progress=False
                )
            else:
                assert os.path.isfile(self.load_from)
                self.checkpoint = torch.load(self.load_from, map_location="cpu")
            rank_zero_info(f"[LoadAndSaveCallback] loading checkpoint from path: {self.load_from}")
        else:
            self.load_from = ''
            self.checkpoint = None
        super().__init__(*args, **kwargs)

    def setup(self, trainer, pl_module, stage):
        if self.checkpoint is None:
            return

        assert stage == 'fit'
        if 'state_dict' not in self.checkpoint:
            state_dict = self.checkpoint
        else:
            state_dict = self.checkpoint["state_dict"]
        for module_name, module in pl_module.model.items():
            should_load = pl_module.should_load(module_name)
            if should_load:
                rank_zero_info(f"[LoadAndSaveCallback] loading module weight: {module_name}")
                missing_keys, unexpected_keys = module.load_state_dict(
                    self.get_module_state_dict(state_dict, module_name), strict=False)
                assert len(unexpected_keys) == 0
                if len(missing_keys) > 0:
                    for key in missing_keys:
                        assert 'ObstacleVelocity' in key or 'ObstacleStatic' in key or 'ObstacleTrajectory' in key
                    logging.warning(f"\n{'*' * 100} \n Missing keys: {missing_keys} \n{'*' * 100}")

    @staticmethod
    def get_module_state_dict(state_dict, module_name):
        result = OrderedDict()
        prefix = f"model.{module_name}."
        for key, val in state_dict.items():
            if key.startswith(prefix):
                result[key[len(prefix):]] = val
        return result


class QATCallback(ModelCheckpoint):
    def __init__(self, load_from, config, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.load_from = load_from
        self.config = config

        self.phase = config['Global']['phase']
        self.stage = config['Global']['stage']
        assert self.stage in ("calib", "qat")

        if self.dirpath is not None:
            self.save_path = os.path.join(self.dirpath, f'{self.stage}')
            os.makedirs(self.save_path, exist_ok=True)

    def setup(self, trainer, pl_module, stage):
        if self.stage == "calib":
            self.load_checkpoint(pl_module)
            self.convert(pl_module)
        else:
            self.convert(pl_module)
            self.load_checkpoint(pl_module)

    def load_checkpoint(self, pl_module) -> None:
        assert os.path.isfile(self.load_from), f"{self.load_from}"
        checkpoint = torch.load(self.load_from, map_location="cpu")
        rank_zero_info(f"[QATCallback] loading calib checkpoint from path: {self.load_from}")
        if self.stage == "calib":
            state_dict = checkpoint["state_dict"]
            for module_name, module in pl_module.model.items():
                rank_zero_info(f"[CALIBCallback] loading module weight: {module_name}")
                missing_keys, unexpected_keys = module.load_state_dict(
                    self.get_module_state_dict(state_dict, module_name), strict=False)
                rank_zero_info(f"[CALIBCallback] unexpected keys: {unexpected_keys}")
                rank_zero_info(f"[CALIBCallback] missing_keys: {missing_keys}")
        elif self.stage == "qat":
            missing_keys, unexpected_keys = pl_module.load_state_dict(checkpoint, strict=False)
            rank_zero_info(f"[QATCallback] unexpected keys: {unexpected_keys}")
            rank_zero_info(f"[QATCallback] missing_keys: {missing_keys}")

    @staticmethod
    def get_module_state_dict(state_dict, module_name):
        result = OrderedDict()
        prefix = f"model.{module_name}."
        for key, val in state_dict.items():
            if key.startswith(prefix):
                result[key[len(prefix):]] = val
        return result

    def convert(self, pl_module, example_inputs=None, collate_fn=None, save_yaml=True):
        horizon.march.set_march(horizon.march.March.NASH_M)
        if "view_transformation" in pl_module.model:
            pl_module.model["view_transformation"].ref_point_quant.qconfig = get_default_qconfig(
                activation_observer="fixed_scale",
                activation_qkwargs={
                    "scale": 1 / 32768,
                    "dtype": qint16
                }
            )

        if example_inputs is None:
            dummy_data = pl_module.task.train_dataset[0]
            if collate_fn is None:
                dummy_data = collate_3d([dummy_data], ignore_keys=['metadata', 'frames', 'start_end_frames', 'frame_idxes', 'future_frames'])
            else:
                dummy_data = collate_fn([dummy_data], ignore_keys=['metadata', 'frames', 'start_end_frames', 'frame_idxes', 'future_frames'])
            example_inputs = dummy_data

        rank_zero_info(f"[QATCallback] converting {self.stage} model...")
        qat_conf_path = self.config["conf_path"].replace(".yaml", "_qat.yaml")
        qat_config = load_yaml(qat_conf_path)
        if is_rank_zero and self.phase == 'training' and save_yaml:
            save_path = self.config['Global']['save_path']
            with open(os.path.join(save_path, 'config_qat.yaml'), "w") as f:
                yaml.dump(qat_config, f, default_flow_style=None, sort_keys=False)

        custom_qconfig_setter = []
        if "module_name_to_qconfig" in qat_config:
            module_name_to_qconfig = qat_config['module_name_to_qconfig'][self.stage]
            for module_name, quant_type in module_name_to_qconfig.items():
                module_name_to_qconfig[module_name] = eval(quant_type)
            custom_qconfig_setter.append(ModuleNameQconfigSetter(module_name_to_qconfig))
            neck_cfg = {
                "model.neck_group1.p6_projection.net.0": get_default_qconfig(
                    activation_observer="fixed_scale",
                    activation_qkwargs={
                        "scale": 22 / 32768,
                        "dtype": qint16
                    }
                )
            }
            custom_qconfig_setter.append(ModuleNameQconfigSetter(neck_cfg))

        if "custom_setters" in qat_config:
            setters = qat_config['custom_setters']
            assert len(setters["setters_list"]) == len(setters["setter_type"][self.stage])
            assert len(setters["setters_list"]) == len(setters["setter_ratio"])
            for setter_path, setter_type, setter_ratio in zip(setters["setters_list"],
                                                              setters["setter_type"][self.stage],
                                                              setters["setter_ratio"]):
                custom_qconfig_setter.append(eval(setter_type)(torch.load(setter_path), setter_ratio))

        if "setter_default" in qat_config:
            custom_qconfig_setter.append(eval(qat_config['setter_default'][self.stage]))

        if "map_head" in pl_module.model and hasattr(pl_module.model["map_head"], "set_qat_output"):
            pl_module.model["map_head"].set_qat_output()
        if "logic_head" in pl_module.model and hasattr(pl_module.model["logic_head"], "set_qat_output"):
            pl_module.model["logic_head"].set_qat_output()
        if "obstacle_head" in pl_module.model and hasattr(pl_module.model["obstacle_head"], "set_qat_output"):
            pl_module.model["obstacle_head"].set_qat_output()
        if "planning_head" in pl_module.model and hasattr(pl_module.model["planning_head"], "set_qat_output"):
            pl_module.model["planning_head"].set_qat_output()

        try:
            pl_module.model["map_head"].seg_head.encoder_layer.qconfig = None
            pl_module.model["map_head"].seg_head.seg_branch.qconfig = None
            pl_module.model["map_head"].seg_head.pv_seg_branch.qconfig = None
        except:
            rank_zero_info("seg_head is None")

        for module_name, module in pl_module.model.items():
            if "neck" in module_name and hasattr(pl_module.model[module_name], "set_qat_output"):
                pl_module.model[module_name].set_qat_output()
            for m in module.modules():
                if isinstance(m, HorizonMSDeformAttn):
                    m.switch_to_deploy()

        is_temporal_sparse_obstacle = ("obstacle_head" in pl_module.model and
                                       isinstance(pl_module.model["obstacle_head"], ObstacleSparse4DHead) and
                                       pl_module.model["obstacle_head"].is_temporal)
        is_temporal_sparse_map = ("map_head" in pl_module.model and
                                  isinstance(pl_module.model["map_head"].sparse_head, MapSparse4DHead) and
                                  pl_module.model["map_head"].sparse_head.is_temporal)
        if is_temporal_sparse_obstacle or is_temporal_sparse_map:
            ori_train_batch_size = pl_module.train_batch_size
            pl_module.train_batch_size = 1

        flatten, spec = tree_flatten(example_inputs)
        new_flatten = []
        for i in flatten:
            new_flatten.append(i.cuda() if isinstance(i, torch.Tensor) else i)
        example_inputs = tree_unflatten(new_flatten, spec)

        rank_zero_info(f"plugin version:{horizon.__version__}")
        if self.stage == "calib":
            pl_module = horizon.quantization.prepare(
                pl_module.cuda(),
                example_inputs=example_inputs,
                qconfig_setter=tuple(custom_qconfig_setter),
                method=horizon.quantization.PrepareMethod.JIT_STRIP,
            )
        else:
            pl_module = horizon.quantization.prepare(
                pl_module.cuda(),
                example_inputs=example_inputs,
                qconfig_setter=tuple(custom_qconfig_setter),
                method=horizon.quantization.PrepareMethod.JIT_STRIP,
            )

        for _, module in pl_module.model.items():
            if "view_transformation" in pl_module.model:
                continue
            for m in module.modules():
                if isinstance(m, HorizonMSDeformAttn):
                    m.fix_weight_qscale()

        if is_temporal_sparse_obstacle or is_temporal_sparse_map:
            pl_module.train_batch_size = ori_train_batch_size
        return pl_module

    def on_train_epoch_start(self, trainer, pl_module):
        self.set_state(pl_module, 'training')

    def on_validation_epoch_start(self, trainer, pl_module):
        torch.cuda.empty_cache()
        self.set_state(pl_module, 'eval')

    def set_state(self, pl_module, phrase):
        assert phrase in ['training', 'eval']
        for module_name, module in pl_module.model.items():
            if phrase == 'eval':
                module.eval()
                horizon.quantization.set_fake_quantize(module, horizon.quantization.FakeQuantState.VALIDATION)
                rank_zero_info(f"[QATCallback] set {module_name} state to VALIDATION")
            elif self.stage == 'calib':
                module.eval()
                horizon.quantization.set_fake_quantize(module, horizon.quantization.FakeQuantState.CALIBRATION)
                rank_zero_info(f"[QATCallback] set {module_name} state to CALIBRATION")
            else:
                should_freeze = pl_module.should_freeze(module_name)
                module.train()
                horizon.quantization.set_fake_quantize(module, horizon.quantization.FakeQuantState.QAT)
                rank_zero_info(f"[QATCallback] set {module_name} state to QAT")
                if should_freeze:
                    module.eval()
                    rank_zero_info(f"[QATCallback] Freezing {module_name}")

    def on_train_epoch_end(self, trainer, pl_module):
        file_path = os.path.join(self.save_path, f"epoch-{trainer.current_epoch}.ckpt")
        self.save_checkpoint(pl_module, file_path)

    def on_fit_end(self, trainer, pl_module):
        file_path = os.path.join(self.save_path, 'last.ckpt')
        self.save_checkpoint(pl_module, file_path)

    def save_checkpoint(self, pl_module, file_path):
        if isinstance(pl_module, torch.nn.parallel.DistributedDataParallel):
            pl_module = pl_module.module
        if (dist.is_initialized() and dist.get_rank() == 0) or (dist.is_initialized() is False):
            model_state_dict = pl_module.state_dict()
            torch.save(model_state_dict, file_path)

    def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
        batch_idx = args[2]
        if self.stage == 'qat' and self._every_n_train_steps != 0:
            if trainer.global_step % self._every_n_train_steps == 0:
                file_path = os.path.join(self.save_path, f"step-{trainer.global_step}.ckpt")
                rank_zero_info(f"[QATCallback] save qat model to {file_path}")
                self.save_checkpoint(pl_module, file_path)
                self.save_checkpoint(pl_module, file_path.replace(f"step-{batch_idx}.ckpt", "last.ckpt"))
        elif self.stage == 'calib':
            if (batch_idx + 1) % trainer.val_check_interval == 0 and batch_idx != 0:
                file_path = os.path.join(self.save_path, f"step-{batch_idx}.ckpt")
                rank_zero_info(f"[QATCallback] save calib model to {file_path}")
                self.save_checkpoint(pl_module, file_path)
                self.save_checkpoint(pl_module, file_path.replace(f"step-{batch_idx}.ckpt", "last.ckpt"))
            if (batch_idx + 1) == trainer.max_steps:
                sys.exit()


class SaveOnExceptionCallback(Callback):
    """
    Ultra-failsafe PyTorch Lightning callback:
      - Catches any Python exception via on_exception
      - Registers handlers for SIGTERM, SIGINT, SIGHUP, SIGQUIT, SIGUSR1, SIGUSR2
      - Hooks into atexit for graceful exits
      - Provides a fit() wrapper to catch anything outside Lightning’s loops
      - Periodic checkpointing every N steps, keeping only the latest
      - Only rank 0 performs the actual saves, but exceptions on any rank will trigger it
    """

    SIGNALS = [
        signal.SIGTERM, signal.SIGINT,
        getattr(signal, "SIGHUP", None),
        getattr(signal, "SIGQUIT", None),
        getattr(signal, "SIGUSR1", None),
        getattr(signal, "SIGUSR2", None),
    ]

    def __init__(
        self,
        dirpath: str,
        save_every_n_steps: Optional[int] = None,
    ):
        self.dirpath = dirpath
        try:
            os.makedirs(self.dirpath, exist_ok=True)
        except FileExistsError:
            pass
        self.save_every_n_steps = save_every_n_steps
        self._last_periodic_path: Optional[str] = None

        # store original handlers and register ours
        self._orig_handlers: Dict[int, Callable] = {}
        for sig in filter(None, self.SIGNALS):
            self._orig_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._signal_handler)

        # on normal exit
        atexit.register(self._atexit_handler)

        # placeholders for runtime
        self._trainer: Optional[Trainer] = None
        self._pl_module: Optional[LightningModule] = None

    def _signal_handler(self, signum, frame):
        """Intercept OS signals and checkpoint."""
        name = f"Signal{signal.Signals(signum).name}"
        dummy_exc = RuntimeError(f"Received {name}")
        if self._trainer and self._pl_module:
            self.on_exception(self._trainer, self._pl_module, dummy_exc)
        # chain to original so process still terminates
        orig = self._orig_handlers.get(signum)
        if callable(orig):
            orig(signum, frame)

    def _atexit_handler(self):
        """Called on a 'normal' Python shutdown."""
        if self._trainer and self._pl_module:
            dummy_exc = RuntimeError("atexit shutdown")
            self.on_exception(self._trainer, self._pl_module, dummy_exc)

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule):
        """Capture references for signal/exit handlers."""
        self._trainer = trainer
        self._pl_module = pl_module

    def on_train_batch_end(
        self,
        trainer: Trainer,
        _pl_module: LightningModule,
        _outputs,
        _batch,
        _batch_idx: int
    ):
        """Periodically save state_dict every N steps (rank 0 only)."""
        if self.save_every_n_steps is None:
            return

        step = trainer.global_step
        if step > 0 and step % self.save_every_n_steps == 0:
            fname = f"step_{step:06d}.ckpt"
            path = os.path.join(self.dirpath, fname)
            try:
                trainer.save_checkpoint(path)
                rank_zero_info(f"[PeriodicCheckpoint] Saved state_dict to {path}")
                if trainer.is_global_zero and self._last_periodic_path and os.path.exists(self._last_periodic_path):
                    os.remove(self._last_periodic_path)
                self._last_periodic_path = path
            except Exception as e:
                rank_zero_info(f"[PeriodicCheckpoint] Failed to save {path}: {e}")

    def on_exception(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        exception: Exception
    ) -> None:
        """
        Unified handler for exceptions or signals. Always invoked on any rank
        but only rank 0 will perform the checkpoint save.
        """
        epoch = trainer.current_epoch
        step = trainer.global_step
        exc_type = type(exception).__name__

        # OOM cleanup
        if isinstance(exception, RuntimeError) and 'out of memory' in str(exception).lower():
            rank_zero_info(f"[SaveOnException] CUDA OOM at epoch={epoch}, step={step} → clearing cache")
            torch.cuda.empty_cache()

        fname = f"epoch_{epoch:02d}_step_{step:06d}_{exc_type}.ckpt"
        ckpt_path = os.path.join(self.dirpath, fname)

        try:
            trainer.save_checkpoint(ckpt_path)
            rank_zero_info(f"[SaveOnException] ✔ checkpoint saved to {ckpt_path}")
        except Exception as e:
            rank_zero_info(f"[SaveOnException] ✘ save_checkpoint failed: {e}")
            # fallback to state_dict
            try:
                sd_path = ckpt_path + ".state_dict.pt"
                if trainer.is_global_zero:
                    torch.save(pl_module.state_dict(), sd_path)
                rank_zero_info(f"[SaveOnException] ✔ state_dict saved to {sd_path}")
            except Exception as e2:
                rank_zero_info(f"[SaveOnException] ✘ state_dict save failed: {e2}")
                rank_zero_info("[SaveOnException] Original exception:")
                traceback.print_exception(type(exception), exception, exception.__traceback__)

    def wrap_fit(
        self,
        trainer: Trainer,
        model: LightningModule,
        *args,
        **kwargs
    ):
        """
        Wrap trainer.fit to catch any error outside Lightning’s handlers.
        Usage:
            callback = SaveOnExceptionCallback(..., save_every_n_steps=500)
            trainer = Trainer(callbacks=[callback], ...)
            callback.wrap_fit(trainer, model)
        """
        try:
            return trainer.fit(model, *args, **kwargs)
        except Exception as e:
            # ensure on_exception fires regardless of which rank threw
            self.on_exception(trainer, trainer.lightning_module, e)
            raise
