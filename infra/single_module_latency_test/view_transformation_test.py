import os
import torch
import task.obstacle
import task.map
import task.freespace
import task.planning
import task.logic
from thop import profile
from model.msda.base_msda import HorizonMultiScaleDeformableAttention as HorizonMSDeformAttn
from model.view_transformation.bevformer import BevFormer
from horizon_plugin_pytorch import March, set_march
from horizon_plugin_pytorch.quantization import prepare, set_fake_quantize, FakeQuantState
from horizon_plugin_pytorch.quantization.hbdk4 import export
from horizon_plugin_pytorch.dtype import qint16
from horizon_plugin_pytorch.quantization.qconfig import get_default_qconfig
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
    args.output_dir = 'compile_outputs_view_transformation'
    input_tensor = {
        "camera_front": [torch.randn(1, 256, 128, 320)],
        "camera_front_left": [torch.randn(1, 256, 80, 120)],
        "camera_front_right": [torch.randn(1, 256, 80, 120)],
        "camera_rear_left": [torch.randn(1, 256, 80, 120)],
        "camera_rear_right": [torch.randn(1, 256, 80, 120)],
        "camera_rear": [torch.randn(1, 256, 80, 120)],
    }
    ref_points = torch.zeros(
        1,
        4250,
        24,
        2,
        dtype=torch.float32
    )
    phase = 'training'
    march = March.NASH_M
    set_march(march)

    os.makedirs(args.output_dir, exist_ok=True)

    config = load_config(
        args,
        phase=phase, 
        stage=args.stage
    )
    view_transformation_cfg = config['ViewTransformation']
    config['ViewTransformation']['quant_input'] = True
    config['ViewTransformation']['dequant_output'] = True
    assert view_transformation_cfg.get('quant_input', False), "Please make sure insert QuantSub."
    assert view_transformation_cfg.get('dequant_output', False), "Please make sure insert DeQuantSub."
    model = BevFormer(
        config=config,
    )
    model.forward =  model.onnx_export

    output = model(input_tensor, ref_points)
    flops, params = profile(model, inputs=(input_tensor,ref_points))
    print(f"FLOPs: {flops / 1e6:.2f}M")     # 以百万次运算（MFLOPs）显示
    print(f"Params: {params / 1e6:.2f}M")   # 以百万参数（M）显示

    model.ref_point_quant.qconfig = get_default_qconfig(
        activation_observer="fixed_scale",
        activation_qkwargs={
            "scale": 1 / 32768,
            "dtype": qint16
        }
    )
    for m in model.modules():
        if isinstance(m, HorizonMSDeformAttn):
            m.switch_to_deploy()

    calib_model = prepare(
        model.eval(), 
        (input_tensor, ref_points),
        qconfig_setter=default_calibration_qconfig_setter,
    )

    calib_model.eval()
    set_fake_quantize(
        calib_model, 
        FakeQuantState.CALIBRATION
    )
    calib_model(input_tensor, ref_points)
    calib_model.eval()                            
    set_fake_quantize(calib_model, FakeQuantState.VALIDATION)
    calib_out = calib_model(input_tensor, ref_points)
    print("==================== calib_model infer finish! =======================")
    qat_bc = export(
        calib_model,
        (input_tensor, ref_points)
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

    hbm_name = os.path.join(args.output_dir, "view_transformation_model.hbm")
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