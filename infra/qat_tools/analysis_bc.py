import os
import torch
import numpy as np
from hbdk4.compiler import load
from horizon_plugin_profiler import QuantAnalysis

if __name__ == "__main__":
    input_dir = "./save_pack_numpy/"
    output_dir = "./down_model/bev2.0_files/convert_export/"
    hb_qat_bc_model = "./down_model/bev2.0_files/tmp_outputs_temporal_reelease_v2.0.0_exp9/qat.bc"
    hb_quantized_model = "./down_model/bev2.0_files/tmp_outputs_temporal_reelease_v2.0.0_exp9/quantized.bc"

    # prepare inputs
    input_image = {'image': {}}
    image = np.load(f"{input_dir}/1724819168499_input_imgs.npy", allow_pickle=True).tolist()
    for k, v in image['image'].items():
        input_image['image'][k] = v.detach().cpu()

    prev_h = torch.zeros([1, 256, 150, 50]).to(image["image"]["camera_front"].device).detach().cpu()
    prev_c = torch.zeros([1, 256, 150, 50]).to(image["image"]["camera_front"].device).detach().cpu()
    grid = torch.zeros([1, 150, 50, 2]).to(image["image"]["camera_front"].device).detach().cpu()
    ref_points = torch.from_numpy(
        np.load(f"{input_dir}/1724819168499ref_points.npy")
    ).to(grid.device).detach().cpu()
    valid_weight = torch.from_numpy(
        np.load(f"{input_dir}/1724819168499valid_weight.npy")
    ).to(grid.device).type(torch.int64).detach().cpu()

    qa = QuantAnalysis(
        baseline_model=load(hb_qat_bc_model),
        analysis_model=load(hb_quantized_model),
        analysis_model_type="fake_quant",
        out_dir=os.path.join(output_dir, "qat_bcVSquantised_bc"),
    )

    print("setting badcase...")
    qa.set_bad_case(
        tuple((
            input_image,
            prev_h.detach().cpu(),
            prev_c.detach().cpu(),
            grid.detach().cpu(),
            ref_points.detach().cpu(),
            valid_weight.detach().cpu()
        )),
    )
    qa.load_bad_case()
    qa.run()

    # 两个模型逐层比较。确认 abnormal_layer_advisor.txt 提示的异常层是否符合预期
    qa.compare_per_layer()
