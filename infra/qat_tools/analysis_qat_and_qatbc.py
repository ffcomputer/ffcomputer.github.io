import os
import copy
import torch
import argparse
import numpy as np
from pytorch_lightning.utilities import rank_zero_info

import model
import task.obstacle
import task.map
import task.freespace
import task.planning
from model.bev_net import BevNet
from qat_tools.common import load_checkpoint
from util.config_util import load_config
from engine.load_and_save_callback import QATCallback

from hbdk4.compiler import load
import horizon_plugin_pytorch as horizon
from horizon_plugin_profiler import QuantAnalysis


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
        '--qat_ckpt_path',
        default=None,
        type=str,
        help='qat torch model',
    )
    parser.add_argument(
        '--qat_bc_ckpt_path',
        default=None,
        type=str,
        help='qat bc model',
    )
    parser.add_argument(
        "--input_dir",
        default=None,
        help="path of inputs folder.",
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

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()

    args.stage = 'qat'
    args.phase = 'training'
    args.task = ["obstacle", "map"]
    args.config = "config/release/config_temporal_exp15_debug.yaml"
    args.qat_ckpt_path = "./down_model/bev2.0_files/qat_exp9/model/last.ckpt"
    args.qat_bc_ckpt_path = "./down_model/bev2.0_files/tmp_outputs_temporal_reelease_v2.0.0_exp9/qat.bc"

    args.input_dir = "./save_pack_numpy/"
    args.output_dir = "./down_model/bev2.0_files/convert_export/"

    config = load_config(args, phase=args.phase)
    task_name_list = args.task
    qat_model = BevNet(config, phase=args.phase, stage=args.stage, compile_model=True)
    qat_model.forward = qat_model.onnx_export
    qat_model.model['view_transformation'].forward = qat_model.model['view_transformation'].onnx_export
    qat_model.model['temporal'].forward = qat_model.model['temporal'].onnx_export
    setattr(qat_model, 'task_name_list', task_name_list)

    # prepare inputs
    input_image = {'image': {}}
    image = np.load(f"{args.input_dir}/1724819168499_input_imgs.npy", allow_pickle=True).tolist()
    for k, v in image['image'].items():
        input_image['image'][k] = v.detach().cpu()
    prev_h = torch.zeros([1, 256, 150, 50]).to(image["image"]["camera_front"].device).detach().cpu()
    prev_c = torch.zeros([1, 256, 150, 50]).to(image["image"]["camera_front"].device).detach().cpu()
    grid = torch.zeros([1, 150, 50, 2]).to(image["image"]["camera_front"].device).detach().cpu()
    ref_points = torch.from_numpy(
        np.load(f"{args.input_dir}/1724819168499ref_points.npy")
    ).to(grid.device).detach().cpu()

    qinput_data = copy.deepcopy(input_image)
    qinput_data["prev_h"] = prev_h
    qinput_data["prev_c"] = prev_c
    qinput_data["grid"] = grid

    example_inputs = (
        copy.deepcopy(qinput_data),
        ref_points,
    )

    qat_callback = QATCallback(
        args.stage,
        args.qat_ckpt_path,
        config=config,
        phase="validation",
    )
    qat_model = qat_callback.convert(qat_model, example_inputs)
    calib_checkpoint = load_checkpoint(args.qat_ckpt_path)
    missing_keys, unexpected_keys = qat_model.load_state_dict(calib_checkpoint, strict=False)
    rank_zero_info(f"[QATCallback] unexpected keys: {unexpected_keys}")
    rank_zero_info(f"[QATCallback] missing_keys: {missing_keys}")

    for _, module in qat_model.model.items():
        module.eval()
        horizon.quantization.set_fake_quantize(module, horizon.quantization.FakeQuantState.VALIDATION)
    os.makedirs(
        os.path.join(args.output_dir, "qat_modelVSqat_bc"),
        exist_ok=True
    )
    qa = QuantAnalysis(
        baseline_model=qat_model,
        analysis_model=load(args.qat_bc_ckpt_path),
        analysis_model_type="fake_quant",
        out_dir=os.path.join(args.output_dir, "qat_modelVSqat_bc"),
    )

    qa.set_bad_case(
        tuple((qinput_data, ref_points)),
    )

    print("run badcase...")
    qa.run()
    qa.load_bad_case()

    # 两个模型逐层比较。确认 abnormal_layer_advisor.txt 提示的异常层是否符合预期
    print("run compare_per_layer...")
    qa.compare_per_layer()
