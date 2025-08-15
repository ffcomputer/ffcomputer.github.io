import os
import copy
import torch
import task.planning
import task.map
import task.freespace
import task.planning
import task.logic
from util.config_util import load_yaml
from thop import profile
from model.msda.base_msda import HorizonMultiScaleDeformableAttention as HorizonMSDeformAttn
from task.planning.head.planning_head_xy import PlanningHeadXy
from horizon_plugin_pytorch import set_march, March
from horizon_plugin_pytorch.quantization import prepare, set_fake_quantize, FakeQuantState
from horizon_plugin_pytorch.quantization.hbdk4 import export
from hbdk4.compiler import convert, save, hbm_perf, visualize, compile
import argparse
from util.config_util import load_config
from engine.load_and_save_callback import *

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=False,
                        help='config file path')
    parser.add_argument('--stage', default='calib', type=str, required=False,
                        help='config train stage')
    args = parser.parse_args()
    args.qat_conf_path = 'bev_o1_v2_0_0_stage1_fix_version_exp3_qat_20250527_214540/models/config_qat.yaml'
    args.config = 'bev_o1_v2_0_0_stage1_fix_version_exp3_qat_20250527_214540/models/config.yaml'
    args.inputs_dir = "/horizon-bucket/carizon_userhome_jfs/rongdi.yu/temporal_consistency_inputs/temporal_0"
    args.output_dir = 'compile_outputs_planning_head'
    input_tensor = {
        "bev_feature": torch.randn(1, 256, 340, 200),
        "navi_info": torch.zeros(1, 1024, 3, dtype=torch.float32),
        "map": {},
    }
    input_tensor['map']['query'] = [torch.zeros(1, 120, 256, dtype=torch.float32)]

    phase = 'training'
    march = March.NASH_M
    set_march(march)

    os.makedirs(args.output_dir, exist_ok=True)

    config = load_config(
        args,
        phase=phase, 
        stage=args.stage
    )
    qat_config = load_yaml(args.qat_conf_path)
    global_config = config['Global']
    grid_conf = global_config['grid_conf']
    left, right = grid_conf['ybound'][1], grid_conf['ybound'][0]
    back, front = grid_conf['xbound'][0], grid_conf['xbound'][1]
    bev_w_resolution, bev_h_resolution = grid_conf['ybound'][2], grid_conf['xbound'][2]
    vcs_range = [left, front, right, back]
    task_config = config['Task']
    attributes = task_config['planning']['attribute']
    head_cfg = config['Task']['planning']['head']
    config['Task']['planning']['head']['quant_input'] = True
    config['Task']['planning']['head']['dequant_output'] = True
    assert head_cfg.get('quant_input', False), "Please make sure insert QuantSub."
    assert head_cfg.get('dequant_output', False), "Please make sure insert DeQuantSub."
    model = PlanningHeadXy(
        vcs_range=vcs_range,
        attributes=attributes,
        config=config,
    )
    model.set_qat_output

    output = model(copy.deepcopy(input_tensor), compile_model=True)
    flops, params = profile(model, inputs=(copy.deepcopy(input_tensor), True))
    print(f"FLOPs: {flops / 1e6:.2f}M")     # 以百万次运算（MFLOPs）显示
    print(f"Params: {params / 1e6:.2f}M")   # 以百万参数（M）显示

    custom_qconfig_setter = []
    if "module_name_to_qconfig" in qat_config:
        old_module_name_to_qconfig = qat_config['module_name_to_qconfig'][args.stage]
        module_name_to_qconfig = copy.deepcopy(old_module_name_to_qconfig)
        for old_module_name, quant_type in old_module_name_to_qconfig.items():
            module_name = ".".join(old_module_name.split('.')[2:])
            module_name_to_qconfig[module_name] = eval(quant_type)
    if "custom_setters" in qat_config:
        setters = qat_config['custom_setters']
        assert len(setters["setters_list"]) == len(setters["setter_type"][args.stage])
        assert len(setters["setters_list"]) == len(setters["setter_ratio"])
        for setter_path, setter_type, setter_ratio in zip(setters["setters_list"],
                                                            setters["setter_type"][args.stage],
                                                            setters["setter_ratio"]):
            custom_qconfig_setter.append(eval(setter_type)(torch.load(setter_path), setter_ratio))

    if "setter_default" in qat_config:
        custom_qconfig_setter.append(eval(qat_config['setter_default'][args.stage]))

    for m in model.modules():
        if isinstance(m, HorizonMSDeformAttn):
            m.switch_to_deploy()

    calib_model = prepare(
        model.eval(), 
        (copy.deepcopy(input_tensor), True),
        qconfig_setter=tuple(custom_qconfig_setter),
    )
    for m in model.modules():
        if isinstance(m, HorizonMSDeformAttn):
            m.fix_weight_qscale()

    calib_model.eval()
    set_fake_quantize(
        calib_model, 
        FakeQuantState.CALIBRATION
    )
    calib_model(copy.deepcopy(input_tensor), True)
    calib_model.eval()                            
    set_fake_quantize(calib_model, FakeQuantState.VALIDATION)
    calib_out = calib_model(copy.deepcopy(input_tensor), True)
    print("==================== calib_model infer finish! =======================")
    qat_bc = export(
        calib_model,
        (copy.deepcopy(input_tensor), True)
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

    hbm_name = os.path.join(args.output_dir, "planning_head_model.hbm")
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