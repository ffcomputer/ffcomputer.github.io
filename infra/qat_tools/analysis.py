import os
import argparse
from pytorch_lightning.utilities import rank_zero_info
import model
import task.obstacle
import task.map
import task.freespace
import task.planning
import task.logic
from model.bev_net import BevNet
from infra.qat_tools.common import load_checkpoint
from util.config_util import load_config
from engine.load_and_save_callback import QATCallback
import horizon_plugin_pytorch as horizon
from horizon_plugin_profiler import QuantAnalysis

gpu_id = int(os.getenv('CUDA_VISIBLE_DEVICES'))


def get_args():
    parser = argparse.ArgumentParser(description="Run mobilnet example.")
    parser.add_argument(
        "--stage",
        default="calib",
        type=str,
        choices=("float", "calib", "qat"),
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='config file path'
    )
    parser.add_argument(
        "--task",
        default=["obstacle", "map"],
        help="task list, eg.['obstacle','map']",
    )
    parser.add_argument(
        '--float_ckpt_path',
        default=None,
        type=str,
        help='float torch model',
    )
    parser.add_argument(
        '--calib_ckpt_path',
        default=None,
        type=str,
        help='qat model',
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="path of outputs folder.",
    )
    parser.add_argument(
        "--phase",
        type=str,
        default="training",
        help="only support training",
    )
    parser.add_argument('--use_MSDA_plugin', action='store_true', default=True, help='whether to use plugin for MSDA')

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    args.config = "config/release/config_temporal_exp15_debug.yaml"
    args.stage = 'calib'
    args.phase = 'training'
    args.output_dir = "debug_result_v2"

    args.float_ckpt_path = "/horizon-bucket/carizon_perception/users/rongdi.yu/bev2.0_files/v2.0.0_temporal_model_16_8_0825/model/last.ckpt"
    args.calib_ckpt_path = "/home/users/hongli.xu/bev_perception_msda/jipeng_model/calib_int8_0911/step-9.ckpt"

    # float
    config = load_config(args, phase=args.phase, stage=args.stage)
    float_model = BevNet(config, compile_model=True)

    setattr(float_model, "analysis_calib", True)
    setattr(float_model.model.obstacle_head, "analysis_calib", True)
    setattr(float_model.model.map_head.sparse_head, "analysis_calib", True)
    setattr(float_model.model.planning_head, "analysis_calib", True)
    setattr(float_model.model.logic_head, "analysis_calib", True)

    config = load_config(args, phase=args.phase, stage=args.stage)
    float_model_2 = BevNet(config, compile_model=True)
    setattr(float_model_2, "analysis_calib", True)
    setattr(float_model_2.model.obstacle_head, "analysis_calib", True)
    setattr(float_model_2.model.map_head.sparse_head, "analysis_calib", True)
    setattr(float_model_2.model.planning_head, "analysis_calib", True)
    setattr(float_model_2.model.logic_head, "analysis_calib", True)

    float_checkpoint = load_checkpoint(args.float_ckpt_path)
    missing_keys, unexpected_keys = float_model_2.load_state_dict(float_checkpoint["state_dict"], strict=False)
    rank_zero_info(f"[FLOATCallback] unexpected keys: {unexpected_keys}")
    rank_zero_info(f"[FLOATCallback] missing_keys: {missing_keys}")
    float_model_2.forward = float_model_2.onnx_export_badcase
    float_model.forward = float_model.onnx_export_badcase
    train_dataloader = float_model_2.train_dataloader()

    # calib_model = BevNet(load_config(args, phase=args.phase), phase=args.phase, stage=args.stage, compile_model=True)
    qat_callback = QATCallback(
        load_from=args.calib_ckpt_path,
        dirpath=args.output_dir,
        config=config,
    )
    # calib_model.forward = calib_model.onnx_export_badcase
    calib_model = qat_callback.convert(float_model)

    calib_checkpoint = load_checkpoint(args.calib_ckpt_path)
    missing_keys, unexpected_keys = calib_model.load_state_dict(calib_checkpoint, strict=False)
    rank_zero_info(f"[QATCallback] unexpected keys: {unexpected_keys}")
    rank_zero_info(f"[QATCallback] missing_keys: {missing_keys}")

    for module_name, module in calib_model.model.items():
        module.eval()
        horizon.quantization.set_fake_quantize(module, horizon.quantization.FakeQuantState.VALIDATION)
    os.makedirs(os.path.join(args.output_dir, f"floatVScalib{gpu_id}"), exist_ok=True)
    qa = QuantAnalysis(
        baseline_model=float_model_2.cuda(),
        analysis_model=calib_model.cuda(),
        analysis_model_type="fake_quant",
        out_dir=os.path.join(args.output_dir, f"floatVScalib{gpu_id}"),
        device_ids=[0],
    )

    print("finding badcase...")
    qa.auto_find_bad_case(train_dataloader, num_steps=100)
    # print("run badcase...")
    # qa.run()

    # print("loading badcase...")
    # qa.load_bad_case()
    # qa.run(index = 71)

    # 两个模型逐层比较。确认 abnormal_layer_advisor.txt 提示的异常层是否符合预期
    # qa.compare_per_layer()

    # 计算敏感度节点。可以将 topk 排序的敏感度节点设置高精度来尝试提升量化模型精度
    print("calculate sensitivity...")
    qa.sensitivity()
