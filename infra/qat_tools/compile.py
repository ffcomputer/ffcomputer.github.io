import model
import task.obstacle
import task.map
import task.freespace
import task.planning
import task.logic
import argparse
import torch
import os
import copy
import json
from util.config_util import load_config
from infra.qat_tools.name_cfg import *
from horizon_plugin_pytorch.march import March
from hbdk4.compiler import compile, convert, save, load, visualize, hbm_perf
from horizon_plugin_pytorch.quantization import hbdk4
from infra.qat_tools.common import (
    flatten_result,
    init_model,
    HbirModule,
    compare_out,
    get_dummy_data,
    node_type_mapping,
    get_type_for_hbtl_call,
    remove_op,
)
from torch.utils._pytree import tree_flatten, tree_unflatten


def main(args):
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)
    march = March.NASH_M

    config = load_config(args, phase="training", stage=args.stage)
    # prepare data
    (
        qinput_data,
        ref_points,
        _,
        _,
    ) = get_dummy_data(
        inputs_dir=args.inputs_dir,
        config=config,
        model_type=args.model_type,
    )

    # init model
    qat_model = init_model(
        args=args,
        config=config,
        qinput_data=qinput_data,
        ref_points=ref_points,
    )
    # # calib/qat torch model prediction
    qat_model.to(ref_points.device)
    prediction = qat_model(
        qinput_data,
        ref_points,
        export_onnx=False,
    )
    flatten, spec = tree_flatten(qinput_data)
    new_flatten = []

    for i in flatten:
        new_flatten.append(i.cuda() if isinstance(i, torch.Tensor) else i)

    qinput_data = tree_unflatten(new_flatten, spec)

    # export qat.bc
    hbir_model = hbdk4.export(
        qat_model.eval().cuda(),
        (qinput_data, ref_points.cuda()),
        name=f"bev2.0_bev_multitask_temporal_{args.model_type}",
        native_pytree=False,
    )
    save(hbir_model, f"./{args.output_dir}/qat.bc")
    visualize(hbir_model, f"./{args.output_dir}/qat.onnx")

    # hbir_model_input = (
    #     {"image": qinput_data["image"]},
    #     copy.deepcopy(qinput_data["prev_h"]),
    #     copy.deepcopy(qinput_data["prev_c"]),
    #     copy.deepcopy(qinput_data["ego0_to_ego1"]),
    #     ref_points,
    # )

    # hbir_model = load("tmp_outputs_temporal_release_v2.0.4_0913_new/qat.bc")
    # # hbir infer
    # qat_bc_results = HbirModule(hbir_model)(hbir_model_input)
    # # compare torch model results and qat.bc
    # compare_out(
    #     flatten_result(prediction),
    #     flatten_result(qat_bc_results),
    #     os.path.join(args.output_dir, "torch_modelVSqat_bc.txt"),
    #     "torch_model",
    #     "qat_bc",
    # )

    # qat.bc convert to quantize.bc
    no_transepose_quantized_model = convert(hbir_model, march)
    save(no_transepose_quantized_model, f"./{args.output_dir}/quantized.bc")
    visualize(no_transepose_quantized_model, f"./{args.output_dir}/quantized.onnx")

    # no_transepose_quantized_model = load("tmp_outputs_temporal_release_v2.0.4_0913/quantized.bc")
    # quantize bc infer
    # quantize_bc_results = HbirModule(no_transepose_quantized_model)(hbir_model_input)
    # # compare qat.bc and quantize.bc results
    # compare_out(
    #     flatten_result(qat_bc_results),
    #     flatten_result(quantize_bc_results),
    #     os.path.join(args.output_dir, "qat_bcVSquantize_bc.txt"),
    #     "qat_bc",
    #     "quantize_bc",
    # )

    # add desc and insert transpose
    hbir_func = hbir_model.functions[0]
    input_name_list = list(eval(f"{args.model_type}_dense_input_name2layout").keys())
    output_name2desc = eval(f"{args.model_type}_output_name2desc")

    output_name_list = list(output_name2desc.keys())
    for input, input_name in zip(hbir_func.inputs[::-1], input_name_list[::-1]):
        input_source = eval(f"{args.model_type}_dense_input_name2layout")[input_name]
        if input_source == "ddr":
            input.name = input_name
        elif input_source == "pyramid":
            input.name = input_name
            pnode = input.insert_transpose(permutes=[0, 3, 1, 2])
            inode = pnode.insert_image_preprocess(mode=None, divisor=1, mean=[128, 128, 128], std=[128, 128, 128])
            y, uv = inode.insert_image_convert("nv12")
    for output, output_name in zip(hbir_func.outputs[::-1], output_name_list[::-1]):
        output.name = output_name
        out_desc = output_name2desc[output_name]
        new_desc = json.dumps(out_desc)
        output.desc = new_desc

    quantized_model = convert(hbir_model, march)

    save(quantized_model, f"./{args.output_dir}/quantized_insert.bc")
    visualize(quantized_model, f"./{args.output_dir}/quantized_insert.onnx")

    # delete cpu op
    func = quantized_model.functions[0]
    func.remove_io_op(op_types=["Dequantize", "Quantize", "Cast"])

    # qat.bc convert to quantize_remove.bc
    save(quantized_model, f"./{args.output_dir}/quantized_remove.bc")
    visualize(quantized_model, f"./{args.output_dir}/quantized_remove.onnx")

    # compile & perf
    compile(
        quantized_model,
        os.path.join(f"{args.output_dir}", "model.hbm"),
        march,
        opt=args.opt,
        jobs=512,
        progress_bar=True,
        # debug=True,
    )

    # perf
    os.makedirs(os.path.join(f"{args.output_dir}", "perf"), exist_ok=True)
    hbm_perf(
        os.path.join(f"{args.output_dir}", "model.hbm"),
        os.path.join(f"{args.output_dir}", "perf"),
    )


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        default="qat",
        type=str,
        choices=("calib", "qat"),
    )
    parser.add_argument(
        '--config',
        type=str,
        default="config/release/driving_v4.0.0_temporal_fix.yaml",
        help='config file path'
    )
    parser.add_argument(
        "--opt",
        type=int,
        choices=[0, 1, 2],
        default=2,
        help="Specity optimization level for compilation",
    )
    parser.add_argument(
        '--qat_ckpt_path',
        type=str,
        default="new_debug_exp4_qat/model/qat/step-453.ckpt",
        help='save path of model'
    )
    parser.add_argument(
        "--inputs_dir",
        default="/horizon-bucket/carizon_userhome_jfs/rongdi.yu/temporal_consistency_inputs/temporal_0",
        help="path of inputs folder.",
    )
    parser.add_argument(
        "--output_dir",
        default="compile_outputs",
        help="path of inputs folder.",
    )
    parser.add_argument(
        "--model_type",
        default="lite_driving",
        help="Optional lite_driving or pro_parking or pro_driving.",
    )

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    main(args)
