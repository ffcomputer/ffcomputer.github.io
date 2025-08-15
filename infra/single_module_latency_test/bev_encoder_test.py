import os
import torch
import task.obstacle
import task.map
import task.freespace
import task.planning
import task.logic
from thop import profile
from model.bev_encoder.bev_encoder import BevEncoder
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
    parser.add_argument('--ckpt_path', type=str, required=False)
    args = parser.parse_args()
    args.config = 'bev_o1_v2_0_0_stage1_fix_version_exp3_qat_20250527_214540/models/config.yaml'
    args.inputs_dir = "/horizon-bucket/carizon_userhome_jfs/rongdi.yu/temporal_consistency_inputs/temporal_0"
    args.output_dir = 'compile_outputs_bev_encoder'
    input_tensor = torch.randn(1, 256, 340, 200)
    phase = 'training'
    march = March.NASH_M
    set_march(march)

    os.makedirs(args.output_dir, exist_ok=True)

    config = load_config(
        args,
        phase=phase, 
        stage=args.stage
    )
    view_transformation_cfg = config['BevEncoder']
    config['BevEncoder']['quant_input'] = True
    config['BevEncoder']['dequant_output'] = True
    assert view_transformation_cfg.get('quant_input', False), "Please make sure insert QuantSub."
    assert view_transformation_cfg.get('dequant_output', False), "Please make sure insert DeQuantSub."
    model = BevEncoder(
        config=config,
    )

    output = model(input_tensor)
    flops, params = profile(model, inputs=(input_tensor,))
    print(f"FLOPs: {flops / 1e6:.2f}M")     # 以百万次运算（MFLOPs）显示
    print(f"Params: {params / 1e6:.2f}M")   # 以百万参数（M）显示
    calib_model = prepare(
        model.eval(), 
        (input_tensor,),
        qconfig_setter=default_calibration_qconfig_setter,
    )

    calib_model.eval()
    set_fake_quantize(
        calib_model, 
        FakeQuantState.CALIBRATION
    )
    calib_model(input_tensor)
    calib_model.eval()                            
    set_fake_quantize(calib_model, FakeQuantState.VALIDATION)
    calib_out = calib_model(input_tensor)
    print("==================== calib_model infer finish! =======================")
    qat_bc = export(
        calib_model,
        (input_tensor)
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

    hbm_name = os.path.join(args.output_dir, "bev_encoder_model.hbm")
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