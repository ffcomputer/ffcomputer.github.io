import os
import numpy as np
from util.version_util import get_np_int
import torch
import task.obstacle
import task.map
import task.freespace
import task.planning
import task.logic
from thop import profile
from model.temporal.conv_gru import ConvGRU
from horizon_plugin_pytorch import set_march, March
from horizon_plugin_pytorch.quantization import prepare, set_fake_quantize, FakeQuantState
from horizon_plugin_pytorch.quantization.hbdk4 import export
from horizon_plugin_pytorch.quantization.qconfig_template import default_calibration_qconfig_setter
from hbdk4.compiler import convert, save, hbm_perf, visualize, compile
import argparse
from util.config_util import load_config


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=False,
                        help='config file path')
    parser.add_argument('--stage', default='calib', type=str, required=False,
                        help='config train stage')
    args = parser.parse_args()
    args.config = 'bev_o1_v2_0_0_stage1_fix_version_exp3_qat_20250527_214540/models/config.yaml'
    args.inputs_dir = "/horizon-bucket/carizon_userhome_jfs/rongdi.yu/temporal_consistency_inputs/temporal_0"
    args.output_dir = 'compile_outputs_temporal'
    input_tensor = torch.randn(1, 256, 85, 50)
    phase = 'training'
    march = March.NASH_M
    set_march(march)

    os.makedirs(args.output_dir, exist_ok=True)

    config = load_config(
        args,
        phase=phase, 
        stage=args.stage
    )
    view_transformation_cfg = config['Temporal']
    config['Temporal']['quant_input'] = True
    config['Temporal']['dequant_output'] = True
    assert view_transformation_cfg.get('quant_input', False), "Please make sure insert QuantSub."
    assert view_transformation_cfg.get('dequant_output', False), "Please make sure insert DeQuantSub."
    model = ConvGRU(
        config=config,
    )
    model.forward =  model.onnx_export

    view_transformation_config = config['ViewTransformation']
    z_range = view_transformation_config['z_range']
    grid_conf = config['Global']['grid_conf']
    grid_range = [
        grid_conf['xbound'][1],
        grid_conf['xbound'][0],
        grid_conf['ybound'][1],
        grid_conf['ybound'][0],
        z_range[1],
        z_range[0]
    ]
    grid_resolution = view_transformation_config['grid_resolution']
    grid_shape = [
        np.round((s - e) / r).astype(get_np_int()) for s, e, r in
        zip(grid_range[::2], grid_range[1::2], grid_resolution)
    ]
    upsample_ratio = view_transformation_config.get('upsample', 1)
    assert upsample_ratio in [1, 2, 4, 8]
    hidden_dim = view_transformation_config['hidden_dim']
    prev_h = torch.zeros(
        1,
        hidden_dim,
        grid_shape[0] * upsample_ratio,
        grid_shape[1] * upsample_ratio,
        dtype=torch.float32
    )

    grid = torch.zeros(
        1,
        grid_shape[0] * upsample_ratio,
        grid_shape[1] * upsample_ratio,
        2,
        dtype=torch.float32
    )

    output = model(input_tensor, prev_h, grid)
    # 输出 FLOPs 和 参数量
    flops, params = profile(model, inputs=(input_tensor, prev_h, grid))
    print(f"FLOPs: {flops / 1e6:.2f}M")     # 以百万次运算（MFLOPs）显示
    print(f"Params: {params / 1e6:.2f}M")   # 以百万参数（M）显示
    calib_model = prepare(
        model.eval(), 
        (input_tensor, prev_h, grid),
        qconfig_setter=default_calibration_qconfig_setter,
    )

    calib_model.eval()
    set_fake_quantize(
        calib_model, 
        FakeQuantState.CALIBRATION
    )
    calib_model(input_tensor, prev_h, grid)
    calib_model.eval()                            
    set_fake_quantize(calib_model, FakeQuantState.VALIDATION)
    calib_out = calib_model(input_tensor, prev_h, grid)
    print("==================== calib_model infer finish! =======================")
    qat_bc = export(
        calib_model,
        (input_tensor, prev_h, grid)
    )
    hb_quantized_model = convert(qat_bc, march)

    hbir_func = hb_quantized_model.functions[0]
    hbir_func.remove_io_op(op_types = ["Dequantize","Quantize"])
    save(
        hb_quantized_model,
        os.path.join(args.output_dir, "quantized_remove.bc"),
    )
    visualize(
        hb_quantized_model, 
        os.path.join(args.output_dir, "quantized_remove.onnx"),
    )

    hbm_name = os.path.join(args.output_dir, "temporal_model.hbm")
    print("hbm_name:" + hbm_name)
    params = {
        'jobs': 64, 
        'balance': 100, 
        'progress_bar': True, 
        'opt': 2, 
        'debug':True
    }
    compile(
        hb_quantized_model,
        march=march,
        path=hbm_name, 
        **params
    )
    hbm_perf(hbm_name, args.output_dir)