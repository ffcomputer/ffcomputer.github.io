import os
import cv2
import copy
import torch
import argparse
import numpy as np
from pytorch_lightning.utilities import rank_zero_info
from hbdk4.compiler import load
import horizon_plugin_pytorch as horizon
import model
import task.obstacle
import task.map
import task.freespace
import task.planning
from model.bev_net import BevNet
from name_cfg import driving_output_name2desc, parking_output_name2desc
from util.config_util import load_config
from task.base.util.head_util import img_to_vcs
from engine.load_and_save_callback import QATCallback
from qat_tools.common import load_checkpoint, HbirModule
from release.deploy.tensorrt.util.postprocess.map_postprocess import MapPostprocessor
from release.deploy.tensorrt.util.postprocess.obstacle_postprocess import ObstaclePostprocessor
from qat_tools.common import obstacle_pre_postporcess, map_pre_postprocess


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="input directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="output directory.",
    )
    parser.add_argument(
        "--hb_quantized_model",
        type=str,
        default=None,
        help="quantised bc file path",
    )
    parser.add_argument(
        "--hb_qat_bc_model",
        type=str,
        default=None,
        help="qat bc file path",
    )
    parser.add_argument(
        "--task",
        default=["obstacle", "map"],
        help="task list",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="config path",
    )
    parser.add_argument(
        "--stage",
        default="qat",
        help="model stage",
    )
    parser.add_argument(
        "--qat_path",
        default=None,
        help="qat model path",
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()

    args.stage = "qat"
    args.phase = "training"
    args.task = ["obstacle", "map"]
    args.config = "./down_model/bev2.0_files/qat_exp9/config.yaml"
    args.qat_path = "./down_model/bev2.0_files/qat_exp9/model/last.ckpt"
    args.hb_qat_bc_model = "./down_model/bev2.0_files/tmp_outputs_temporal_reelease_v2.0.0_exp9/qat.bc"
    args.hb_quantized_model = "./down_model/bev2.0_files/tmp_outputs_temporal_reelease_v2.0.0_exp9/quantized.bc"

    args.input_dir = "./save_pack_numpy/"
    args.output_dir = "./down_model/bev2.0_files/consistency/"

    timestamp_list = [
        "1724819168499",
        "1724819169199",
        "1724819170099",
        "1724819171099",
        "1724819172199",
        "1724819173199",
        "1724819257499",
        "1724819282699",
        "1724819287799",
        "1724819324199",
        "1724819344199",
        "1724819348299",
        "1724819352899",
        "1724819354499",
    ]

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)
    config = load_config(args, phase=args.phase)
    qat_model = BevNet(config, phase=args.phase, stage=args.stage, compile_model=True)
    task_name_list = args.task

    qat_callback = QATCallback(args.stage, load_from=args.qat_path)
    qat_model = qat_callback.convert(
        qat_model,
    )
    qat_checkpoint = load_checkpoint(args.qat_path)
    miss, unexpected = qat_model.load_state_dict(qat_checkpoint, strict=False)
    rank_zero_info(f"miss key: {miss}")
    rank_zero_info(f"unexpected key: {unexpected}")
    for _, module in qat_model.model.items():
        module.eval()
        horizon.quantization.set_fake_quantize(module, horizon.quantization.FakeQuantState.VALIDATION)
    qat_model.forward = qat_model.onnx_export
    qat_model.model['view_transformation'].forward = qat_model.model['view_transformation'].onnx_export
    qat_model.model['temporal'].forward = qat_model.model['temporal'].onnx_export

    quantized_model = HbirModule(load(args.hb_quantized_model))  # 加载hbir模型
    qat_bc_model = HbirModule(load(args.hb_qat_bc_model))  # 加载hbir模型

    map_postprocessor = MapPostprocessor(
        config['Task']['map']
    )

    for index in range(len(timestamp_list)):
        image = np.load(f"{args.input_dir}/{timestamp_list[index]}_input_imgs.npy", allow_pickle=True).tolist()
        prev_h = torch.zeros([1, 256, 150, 50]).to(image["image"]["camera_front"].device)
        prev_c = torch.zeros([1, 256, 150, 50]).to(image["image"]["camera_front"].device)
        grid = torch.zeros([1, 150, 50, 2]).to(image["image"]["camera_front"].device)
        ref_points = torch.from_numpy(
            np.load(f"{args.input_dir}/{timestamp_list[index]}ref_points.npy")
        ).to(grid.device)
        valid_weight = torch.from_numpy(
            np.load(f"{args.input_dir}/{timestamp_list[index]}valid_weight.npy")
        ).to(grid.device).type(torch.int64)
        qinput_data = copy.deepcopy(image)
        qinput_data["task_name_list"] = task_name_list
        qinput_data["prev_h"] = prev_h
        qinput_data["prev_c"] = prev_c
        qinput_data["grid"] = grid
        calibration = np.load(f"{args.input_dir}/{timestamp_list[index]}_calib.npy", allow_pickle=True).tolist()
        metadata = np.load(f"{args.input_dir}/{timestamp_list[index]}_metadata.npy", allow_pickle=True).tolist()
        vis_img = {}
        for camera_name, camera_input in image["image"].items():
            vis_img[camera_name] = camera_input[0].cpu().numpy()

        qat_model.cuda().to(qinput_data["image"]["camera_front"].device)
        prediction = qat_model(qinput_data, ref_points, valid_weight)
        # obstacle
        qat_obstacle_ref = prediction[0][0]
        qat_obstacle_cls = prediction[0][1]
        qat_obstacle_reg = prediction[0][2]
        qat_obstacle_attr_list = prediction[0][3:]
        # map
        qat_map_ref = prediction[1][0]
        qat_map_cls_out = prediction[1][1]
        qat_map_pt_out = prediction[1][2]
        qat_map_attr_out = prediction[1][3:]

        obstacle_postprocessor = ObstaclePostprocessor(
            config['Task']['obstacle'],
            calibration=calibration,
        )
        qat_obstacle_output = obstacle_pre_postporcess(
            qat_obstacle_ref,
            qat_obstacle_cls,
            qat_obstacle_reg,
            qat_obstacle_attr_list,
            config['Task']['obstacle']['head']['vcs_range'],
        )
        qat_map_output = map_pre_postprocess(
            qat_map_ref,
            qat_map_pt_out,
            qat_map_cls_out,
            qat_map_attr_out,
            num_polyline=config['Task']['map']['head']['num_polyline'],
            num_pts_per_polyline=config['Task']['map']['head']['num_pts_per_polyline'][-1],
        )
        qat_obstacle_results = obstacle_postprocessor.process(
            vector=qat_obstacle_output[0].detach().cpu().numpy(),
        )
        qat_map_results = map_postprocessor.process(
            vector=qat_map_output[0].detach().cpu().numpy(),
        )
        qat_pred_dict = {
            "obstacle": qat_obstacle_results,
            "map": qat_map_results,
        }
        # np.save(f"{args.output_dir}/qat_model_pred_res.npy", qat_pred_dict)
        visualizer = qat_model.task.visualizer
        qat_all_canvas = visualizer.visualize(
            vis_img,
            qat_pred_dict,
            None,
            None,
            metadata,
        )
        cv2.imwrite(f"{args.output_dir}/{timestamp_list[index]}_qat_model_all_canvas.jpg",
                    qat_all_canvas.transpose(1, 2, 0))

        # hbir not support cuda
        bc_input = {
            "image": {}
        }
        for camera_name, camera_input in image["image"].items():
            bc_input["image"][camera_name] = camera_input.detach().cpu()
        bc_model_outputs = quantized_model(
            tuple((
                bc_input,
                prev_h.detach().cpu(),
                prev_c.detach().cpu(),
                grid.detach().cpu(),
                ref_points.detach().cpu(),
                valid_weight.detach().cpu()
            ))
        )

        qat_bc_model_outputs = qat_bc_model(
            tuple((
                bc_input,
                prev_h.detach().cpu(),
                prev_c.detach().cpu(),
                grid.detach().cpu(),
                ref_points.detach().cpu(),
                valid_weight.detach().cpu()
            ))
        )

        # obstacle
        obstacle_ref = bc_model_outputs[0][0]
        obstacle_cls = bc_model_outputs[0][1]
        obstacle_reg = bc_model_outputs[0][2]
        obstacle_attr_list = bc_model_outputs[0][3:]
        # map
        map_ref = bc_model_outputs[1][0]
        map_cls_out = bc_model_outputs[1][1]
        map_pt_out = bc_model_outputs[1][2]
        map_attr_out = bc_model_outputs[1][3:]
        if "driving" in config:
            output_name2desc = driving_output_name2desc
        elif "parking" in config:
            output_name2desc = parking_output_name2desc
        else:
            assert NotImplementedError
        output_name_list = list(output_name2desc.keys())
        # os.makedirs(f"{args.output_dir}/bc_model_raw_output", exist_ok=True)
        # for output_name, bc_pred in zip(output_name_list, flatten_result(bc_model_outputs)):
        #     np.save(f"{args.output_dir}/bc_model_raw_output/{output_name}.npy", bc_pred.cpu().numpy())

        # qat bc
        # obstacle
        qat_bc_obstacle_ref = qat_bc_model_outputs[0][0]
        qat_bc_obstacle_cls = qat_bc_model_outputs[0][1]
        qat_bc_obstacle_reg = qat_bc_model_outputs[0][2]
        qat_bc_obstacle_attr_list = qat_bc_model_outputs[0][3:]
        # map
        qat_bc_map_ref = qat_bc_model_outputs[1][0]
        qat_bc_map_cls_out = qat_bc_model_outputs[1][1]
        qat_bc_map_pt_out = qat_bc_model_outputs[1][2]
        qat_bc_map_attr_out = qat_bc_model_outputs[1][3:]
        qat_bc_output_name_list = list(output_name2desc.keys())
        # os.makedirs(f"{args.output_dir}/qat_bc_model_raw_output", exist_ok=True)
        # for output_name, bc_pred in zip(output_name_list, flatten_result(qat_bc_model_outputs)):
        #     np.save(f"{args.output_dir}/qat_bc_model_raw_output/{output_name}.npy", bc_pred.cpu().numpy())

        obstacle_output = obstacle_pre_postporcess(
            obstacle_ref,
            obstacle_cls,
            obstacle_reg,
            obstacle_attr_list,
            config['Task']['obstacle']['head']['vcs_range'],
        )
        # np.save(f"{args.output_dir}/obstacle_prepost_output.npy",obstacle_output[0].cpu().numpy())
        obstacle_results = obstacle_postprocessor.process(
            vector=obstacle_output[0],
        )
        # np.save(f"{args.output_dir}/obstacle_post_output.npy",obstacle_results)
        map_output = map_pre_postprocess(
            map_ref,
            map_pt_out,
            map_cls_out,
            map_attr_out,
            num_polyline=config['Task']['map']['head']['num_polyline'],
            num_pts_per_polyline=config['Task']['map']['head']['num_pts_per_polyline'][-1],
        )

        qat_bc_obstacle_output = obstacle_pre_postporcess(
            qat_bc_obstacle_ref,
            qat_bc_obstacle_cls,
            qat_bc_obstacle_reg,
            qat_bc_obstacle_attr_list,
            config['Task']['obstacle']['head']['vcs_range'],
        )
        # np.save(f"{args.output_dir}/obstacle_prepost_output.npy",qat_bc_obstacle_output[0].cpu().numpy())
        qat_bc_obstacle_results = obstacle_postprocessor.process(
            vector=qat_bc_obstacle_output[0],
        )
        # np.save(f"{args.output_dir}/qat_bc_obstacle_post_output.npy",qat_bc_obstacle_results)
        qat_bc_map_output = map_pre_postprocess(
            qat_bc_map_ref,
            qat_bc_map_pt_out,
            qat_bc_map_cls_out,
            qat_bc_map_attr_out,
            num_polyline=config['Task']['map']['head']['num_polyline'],
            num_pts_per_polyline=config['Task']['map']['head']['num_pts_per_polyline'][-1],
        )

        # np.save(f"{args.output_dir}/map_prepost_output.npy",map_output[0].cpu().numpy())
        map_results = map_postprocessor.process(
            vector=map_output[0],
        )

        qat_bc_map_results = map_postprocessor.process(
            vector=qat_bc_map_output[0],
        )
        # np.save(f"{args.output_dir}/map_post_output.npy",map_results)
        pred_dict = {
            "obstacle": obstacle_results,
            "map": map_results,
        }

        qat_bc_pred_dict = {
            "obstacle": qat_bc_obstacle_results,
            "map": qat_bc_map_results,
        }

        # np.save(f"{args.output_dir}/quantize_bc_pred_res.npy", pred_dict)
        all_canvas = visualizer.visualize(
            vis_img,
            pred_dict,
            None,
            None,
            metadata,
        )

        qat_bc_all_canvas = visualizer.visualize(
            vis_img,
            qat_bc_pred_dict,
            None,
            None,
            metadata,
        )
        cv2.imwrite(f"{args.output_dir}/{timestamp_list[index]}_quantised_bc_all_canvas.jpg",
                    all_canvas.transpose(1, 2, 0))
        cv2.imwrite(f"{args.output_dir}/{timestamp_list[index]}_qat_bc_all_canvas.jpg",
                    qat_bc_all_canvas.transpose(1, 2, 0))

        print(f"*************** {timestamp_list[index]} ***************")
