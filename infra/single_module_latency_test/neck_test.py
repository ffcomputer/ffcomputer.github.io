import os
import  copy
import torch
import task.obstacle
import task.map
import task.freespace
import task.planning
import task.logic
from thop import profile
from model.neck.bifpn import BiFPN
from horizon_plugin_pytorch import March, set_march
from horizon_plugin_pytorch.quantization import prepare, set_fake_quantize, FakeQuantState
from horizon_plugin_pytorch.quantization.hbdk4 import export
from horizon_plugin_pytorch.quantization.qconfig_template import (
    default_calibration_qconfig_setter,
    ModuleNameQconfigSetter,
)
from horizon_plugin_pytorch.dtype import qint16
from horizon_plugin_pytorch.quantization.qconfig import get_default_qconfig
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
    group = "group2"
    args.output_dir = f'compile_outputs_neck_{group}'
    input_tensor = [
        torch.randn(1, 128, 128, 320),
        torch.randn(1, 192, 64, 160),
        torch.randn(1, 384, 32, 80),
    ]  # group0
    # input_tensor = [
    #     torch.randn(1, 128, 80, 120),
    #     torch.randn(1, 192, 40, 60),
    #     torch.randn(1, 384, 20, 30),
    # ]  # group2
    phase = 'training'
    march = March.NASH_M
    set_march(march)
    os.makedirs(args.output_dir, exist_ok=True)

    config = load_config(
        args,
        phase=phase, 
        stage=args.stage
    )
    neck_cfg = config['Neck'][group]
    config['Neck'][group]['quant_input'] = True
    config['Neck'][group]['dequant_output'] = True
    assert neck_cfg.get('quant_input', False), "Please make sure insert QuantSub."
    assert neck_cfg.get('dequant_output', False), "Please make sure insert DeQuantSub."

    model = BiFPN(
        config=config,
        group=group,
    )
    model.set_qat_output()

    output = model(input_tensor)
    flops, params = profile(model, inputs=(input_tensor,))
    print(f"FLOPs: {flops / 1e6:.2f}M")     # 以百万次运算（MFLOPs）显示
    print(f"Params: {params / 1e6:.2f}M")   # 以百万参数（M）显示
    
    custom_qconfig_setter = []
    if group == "group1":
        neck_cfg = {
            "p6_projection.net.0": get_default_qconfig(
                activation_observer="fixed_scale",
                activation_qkwargs={
                    "scale": 22 / 32768,
                    "dtype": qint16
                }
            )
        }
        custom_qconfig_setter.append(ModuleNameQconfigSetter(neck_cfg))
    custom_qconfig_setter.append(default_calibration_qconfig_setter)
    calib_model = prepare(
        model.eval(), 
        (copy.deepcopy(input_tensor),), 
        qconfig_setter=tuple(custom_qconfig_setter),
    )
    calib_model.eval()
    set_fake_quantize(
        calib_model, 
        FakeQuantState.CALIBRATION
    )
    calib_model(copy.deepcopy(input_tensor))
    calib_model.eval()                            
    set_fake_quantize(calib_model, FakeQuantState.VALIDATION)
    calib_out = calib_model(copy.deepcopy(input_tensor))
    print("==================== calib_model infer finish! =======================")
    qat_bc = export(
        calib_model,
        (input_tensor,)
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

    hbm_name = os.path.join(args.output_dir, f"model_neck_{group}.hbm")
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