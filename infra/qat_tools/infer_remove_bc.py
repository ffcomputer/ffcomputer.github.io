import time
import torch
import os
import copy

os.environ["NUMEXPR_MAX_THREADS"] = str(os.cpu_count())
import yaml
import model
import task.obstacle
import task.map
import task.freespace
import task.planning
import task.logic
import cv2
import numpy as np
from infra.pack_infer.dataset.pack_item_parser import PackListParser
from infra.pack_infer.dataset.pack_dataset import PackDataset
import os
import argparse
from collections import defaultdict
from hbdk4.compiler import load
from functools import partial
from pytorch_lightning.utilities.combined_loader import CombinedLoader
from util.config_util import load_config, update_config_for_pack_infer, overwrite_save_path
from model.base_bev_net import collect_recurrent_output
from model.base_bev_net import concat_reccurent_output
from model.base_bev_net import get_data_for_eval
from model.base_bev_net import get_last_decoder_layer_output

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
torch.set_num_threads(1)
from torch.utils.data import Subset
from torch.utils.data.dataloader import DataLoader
from PIL import Image

from util.config_util import load_config
from util.flatten_util import select_calibration
from util.flatten_util import unflatten_sequential_data
from dataset.util.collate import collate_3d
from model.bev_net import BevNet
from infra.qat_tools.common import (
    HbirModule,
    generate_nv12,
    quantize_int8,
    quantize_int16,
    parse_input_info,
    create_video,
    obstacle_pre_postporcess,
    map_pre_postprocess,
    planning_pre_postprocess,
)
from infra.qat_tools.name_cfg import dense_input_name2tensor_type


class CustomSubset(Subset):
    def __init__(self, dataset, indices):
        super().__init__(dataset, indices)

    def __getitem__(self, idx):
        x = self.dataset[self.indices[idx]]
        return x

    def __len__(self):
        return len(self.indices)


def dataset_split(dataset, n_workers):
    n_samples = len(dataset)
    n_sample_per_workers = n_samples // n_workers
    local_datasets = []
    for w_id in range(n_workers):
        if w_id < n_workers - 1:
            local_datasets.append(
                CustomSubset(dataset, range(w_id * n_sample_per_workers, (w_id + 1) * n_sample_per_workers)))
        else:
            local_datasets.append(CustomSubset(dataset, range(w_id * n_sample_per_workers, n_samples)))

    return local_datasets


def infer_multi_process(
        dataset,
        model_path,
        net,
        temporal_len,
        config,
        task_list,
        model_type,
        vcs_range,
):
    task_list_new = copy.deepcopy(task_list)
    output_seg = config['Task']['map']['head'].get('output_seg', None)
    if output_seg is not None:
        task_list_new.append("mapseg")
    name2scale = parse_input_info(
        args.hbm_info_txt,
        model_type=model_type,
        task_list=task_list_new,
    )
    quantized_model = HbirModule(load(model_path))
    dataloaders = {}
    dataloaders["full_task"] = DataLoader(
        collate_fn=partial(
            collate_3d,
            ignore_keys=['metadata', 'frames']
        ),
        dataset=dataset,
        batch_size=1,
        num_workers=0,
        shuffle=False,
        pin_memory=False
    )
    combined_loader = CombinedLoader(dataloaders, 'sequential')
    prev_h_qat, prev_c_qat = None, None
    for batch, batch_idx, _ in combined_loader:
        if batch_idx > 0:
            break
        image = batch['image']
        mask_dict = batch['mask']
        metadata = batch['metadata']
        bs, _ = batch['ego_pose'].shape[:2]

        recurrent_output_bc = {task_name: defaultdict(lambda: defaultdict(list)) for task_name in task_list}
        output_dict_bc = {task_name: defaultdict(lambda: defaultdict(dict)) for task_name in task_list}
        for t_idx in range(temporal_len):
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())} "
                  f"batch index {batch_idx}, temporal index {t_idx}...")
            image = batch['image']
            calibration = batch['adjusted_calibration']  # {'cam_id': {'intrinsic': bs,t,3x3}, 'ego_id': [bs,t]}
            ego_pose = batch['ego_pose']  # bs,ts,matrix

            bc_input = {
                "image": {}
            }
            timestamp = metadata[0]["frame_metadata"][t_idx]["timestamp"]
            frame_id = metadata[0]["frame_metadata"][t_idx]["frame_id"]
            odo_timestamp = metadata[0]["frame_metadata"][t_idx]["odo_timestamp"]
            radar_timestamp = metadata[0]["frame_metadata"][t_idx].get("radar_timestamp", None)
            image_dump_name = "{0}_{1}_{2}_{3}".format(timestamp, frame_id, odo_timestamp, radar_timestamp)
            for camera_name, camera_input in image.items():
                os.makedirs(os.path.join(f"{args.output_dir}/bin_files/{camera_name}/"), exist_ok=True)
                image_save_path = os.path.join(f"{args.output_dir}/bin_files/{camera_name}/{image_dump_name}")
                if args.inputs_nv12:
                    camera_input = (128 + 128 * camera_input[:, t_idx, ...][0]).cpu().numpy()
                    camera_input = np.transpose(camera_input, (1, 2, 0)).astype(np.uint8)
                    camera_input = Image.fromarray(cv2.cvtColor(camera_input, cv2.COLOR_YUV2RGB))
                    y, uv = generate_nv12(
                        img=camera_input,
                        output_path=image_save_path,
                        save_bin=True,
                    )
                    bc_input["image"][f"{camera_name}_y"] = torch.from_numpy(y)
                    bc_input["image"][f"{camera_name}_uv"] = torch.from_numpy(uv)
                else:
                    bc_input["image"][camera_name] = camera_input[:, t_idx, ...].detach().cpu()
                    np.save(
                        image_save_path,
                        bc_input["image"][camera_name],
                    )
            # navi_info & ego_info
            if "planning" in config['Task']:
                navi_info = batch["navi_info"][:, t_idx, ...]
                os.makedirs(f"{args.output_dir}/bin_files/planning_input/{image_dump_name}/", exist_ok=True)
                np.save(f"{args.output_dir}/bin_files/planning_input/{image_dump_name}/navi_info.npy",
                        navi_info)
                tensor_type = dense_input_name2tensor_type["navi_info"]
                navi_info_quantize_func = eval(f"quantize_{tensor_type}")
                navi_info_qat = navi_info_quantize_func(navi_info.cpu().numpy(), scale=name2scale["navi_info"])
                np.save(f"{args.output_dir}/bin_files/planning_input/{image_dump_name}/navi_info_qat.npy", navi_info_qat)
                use_ego_info = config['Task']['planning']['head'].get('use_ego_info', False)
                if use_ego_info:
                    ego_info = batch["ego_info"][:, t_idx, ...]
                    os.makedirs(f"{args.output_dir}/bin_files/planning_input/{image_dump_name}/", exist_ok=True)
                    np.save(f"{args.output_dir}/bin_files/planning_input/{image_dump_name}/ego_info.npy",
                            navi_info)
                    tensor_type = dense_input_name2tensor_type["ego_info"]
                    ego_info_quantize_func = eval(f"quantize_{tensor_type}")
                    ego_info_qat = ego_info_quantize_func(ego_info.cpu().numpy(), scale=name2scale["ego_info"])
                    np.save(f"{args.output_dir}/bin_files/planning_input/{image_dump_name}/ego_info_qat.npy", ego_info_qat)



            if "logic" in config['Task']:
                navi_info_resample = batch["navi_info"][:, t_idx, ...]
                os.makedirs(f"{args.output_dir}/bin_files/logic_input/{image_dump_name}/", exist_ok=True)
                np.save(f"{args.output_dir}/bin_files/logic_input/{image_dump_name}/navi_info_resample.npy",
                        navi_info_resample)
                tensor_type = dense_input_name2tensor_type["navi_info_resample"]
                navi_info_resample_quantize_func = eval(f"quantize_{tensor_type}")
                navi_info_resample_qat = navi_info_resample_quantize_func(navi_info_resample.cpu().numpy(), scale=name2scale["navi_info_resample"])
                np.save(f"{args.output_dir}/bin_files/logic_input/{image_dump_name}/navi_info_resample_qat.npy", navi_info_resample_qat)

                use_ego_info = config['Task']['logic']['head'].get('use_ego_info', False)
                if use_ego_info:
                    ego_info = batch["ego_info"][:, t_idx, ...]
                    os.makedirs(f"{args.output_dir}/bin_files/logic_input/{image_dump_name}/", exist_ok=True)
                    np.save(f"{args.output_dir}/bin_files/logic_input/{image_dump_name}/ego_info.npy",
                        navi_info_resample)
                    tensor_type = dense_input_name2tensor_type["ego_info"]
                    ego_info_quantize_func = eval(f"quantize_{tensor_type}")
                    ego_info_qat = ego_info_quantize_func(ego_info.cpu().numpy(), scale=name2scale["ego_info"])
                    np.save(f"{args.output_dir}/bin_files/logic_input/{image_dump_name}/ego_info_qat.npy", ego_info_qat)

            # obstacle radar
            if config['Task']['obstacle']['head']['with_radar_prior']:
                obstacle_radar_input = batch["radar"][:, t_idx, ...]
                obstacle_radar_prior_mask = torch.all(obstacle_radar_input[..., 2:] == -999, dim=-1)
                obstacle_radar_prior = obstacle_radar_input[..., :4]
                obstacle_radar_prior[obstacle_radar_prior_mask] = -1  # for quant friendly
                os.makedirs(f"{args.output_dir}/bin_files/obstacle_radar_prior/{image_dump_name}", exist_ok=True)
                np.save(f"{args.output_dir}/bin_files/obstacle_radar_prior/{image_dump_name}/obstacle_radar_prior.npy",
                        obstacle_radar_prior)
                tensor_type = dense_input_name2tensor_type["radar"]
                obstacle_radar_prior_quantize_func = eval(f"quantize_{tensor_type}")
                obstacle_radar_prior_qat = obstacle_radar_prior_quantize_func(obstacle_radar_prior.cpu().numpy(),
                                                                              scale=name2scale["radar"])
                np.save(
                    f"{args.output_dir}/bin_files/obstacle_radar_prior/{image_dump_name}/obstacle_radar_prior_qat.npy",
                    obstacle_radar_prior_qat)

                radar_prior_mask_per_frame = torch.all(obstacle_radar_prior_mask, dim=-1)
                obstacle_radar_prior_mask[radar_prior_mask_per_frame] = False
                obstacle_radar_prior_mask = obstacle_radar_prior_mask.cpu().numpy()
                np.save(
                    f"{args.output_dir}/bin_files/obstacle_radar_prior/{image_dump_name}/obstacle_radar_prior_mask.npy",
                    obstacle_radar_prior_mask)

                obstacle_weight = (~radar_prior_mask_per_frame).type(torch.float32)[:, None]
                os.makedirs(f"{args.output_dir}/bin_files/obstacle_weight/{image_dump_name}", exist_ok=True)
                np.save(f"{args.output_dir}/bin_files/obstacle_weight/{image_dump_name}/obstacle_weight.npy",
                        obstacle_weight)
                tensor_type = dense_input_name2tensor_type["obstacle_weight"]
                obstacle_weight_quantize_func = eval(f"quantize_{tensor_type}")
                obstacle_weight_qat = obstacle_weight_quantize_func(obstacle_weight.cpu().numpy(),
                                                                    scale=name2scale["obstacle_weight"])
                np.save(f"{args.output_dir}/bin_files/obstacle_weight/{image_dump_name}/obstacle_weight_qat.npy",
                        obstacle_weight_qat)

            # map radar
            if config['Task']['map']['head']['with_map_prior']:
                map_radar_prior = batch['map_prior'][:, t_idx, ...]
                map_prior_mask = torch.all(map_radar_prior == -999, dim=-1)
                map_radar_prior[map_prior_mask] = -1  # for quant friendly
                os.makedirs(f"{args.output_dir}/bin_files/map_prior/{image_dump_name}", exist_ok=True)
                np.save(f"{args.output_dir}/bin_files/map_prior/{image_dump_name}/map_prior.npy", map_radar_prior)
                tensor_type = dense_input_name2tensor_type["map_prior"]
                map_radar_prior_quantize_func = eval(f"quantize_{tensor_type}")
                map_radar_prior_qat = map_radar_prior_quantize_func(map_radar_prior.cpu().numpy(),
                                                                    scale=name2scale["map_prior"])
                np.save(f"{args.output_dir}/bin_files/map_prior/{image_dump_name}/map_prior_qat.npy",
                        map_radar_prior_qat)

                map_prior_mask_per_frame = torch.all(map_prior_mask, dim=-1)
                map_prior_mask[map_prior_mask_per_frame] = False
                map_prior_mask = map_prior_mask.cpu().numpy()
                np.save(f"{args.output_dir}/bin_files/map_prior/{image_dump_name}/map_prior_mask.npy", map_prior_mask)

                map_weight = (~map_prior_mask_per_frame).type(torch.float32)[:, None]
                os.makedirs(f"{args.output_dir}/bin_files/map_weight/{image_dump_name}", exist_ok=True)
                np.save(f"{args.output_dir}/bin_files/map_weight/{image_dump_name}/map_weight.npy", map_weight)
                tensor_type = dense_input_name2tensor_type["map_weight"]
                map_weight_quantize_func = eval(f"quantize_{tensor_type}")
                map_weight_qat = map_weight_quantize_func(map_weight.cpu().numpy(), scale=name2scale["map_weight"])
                np.save(f"{args.output_dir}/bin_files/map_weight/{image_dump_name}/map_weight_qat.npy", map_weight_qat)

            if prev_h_qat is None and prev_c_qat is None:
                if model_type == "pro_parking":
                    prev_h_qat = torch.zeros([1, 256, 107, 64])
                    prev_c_qat = torch.zeros([1, 256, 107, 64])
                elif model_type == "lite_driving":
                    prev_h_qat = torch.zeros([1, 256, 70, 40])
                    prev_c_qat = torch.zeros([1, 256, 70, 40])
                else:
                    prev_h_qat = torch.zeros([1, 256, 85, 50])
                    prev_c_qat = torch.zeros([1, 256, 85, 50])

            if t_idx > 0:
                cur_ego_pose = ego_pose[:, t_idx - 1: t_idx + 1, ...]
            else:
                cur_ego_pose = None
            grid = None
            if cur_ego_pose is not None:
                if t_idx > 0 and args.int_input:
                    _, grid = \
                        net.model['temporal'].motion_align_1(prev_h_qat * name2scale["prev_h"], cur_ego_pose[:, 0, ...],
                                                             cur_ego_pose[:, 1, ...])
                else:
                    _, grid = \
                        net.model['temporal'].motion_align_1(prev_h_qat, cur_ego_pose[:, 0, ...],
                                                             cur_ego_pose[:, 1, ...])
            if grid is None:
                if model_type == "pro_parking":
                    grid = torch.zeros(
                        (1, 107, 64, 2),
                        dtype=torch.float32
                    )
                elif model_type == "lite_driving":
                    grid = torch.zeros(
                        (1, 70, 40, 2),
                        dtype=torch.float32
                    )
                else:
                    grid = torch.zeros(
                        (1, 85, 50, 2),
                        dtype=torch.float32
                    )
            selected_calibration = select_calibration(calibration, t_idx)
            ref_points, valid_ref_points = [], []
            for calib in selected_calibration:
                ego_id = calib['ego_id']
                if ego_id not in net.model['view_transformation'].ref_points_cache:
                    cur_ref_points, cur_valid_ref_points = net.model['view_transformation'].gen_ref_points(calib)
                    net.model['view_transformation'].ref_points_cache[ego_id] = cur_ref_points
                    net.model['view_transformation'].valid_ref_points_cache[ego_id] = cur_valid_ref_points
                else:
                    cur_ref_points = net.model['view_transformation'].ref_points_cache[ego_id]
                    cur_valid_ref_points = net.model['view_transformation'].valid_ref_points_cache[ego_id]

                ref_points.append(cur_ref_points)
                valid_ref_points.append(cur_valid_ref_points)

            ref_points = torch.stack([i for i in ref_points], dim=0)
            valid_ref_points = torch.stack([i for i in valid_ref_points], dim=0)
            ref_points[~valid_ref_points] = -1

            if args.int_input:
                if t_idx == 0:
                    if isinstance(prev_h_qat, torch.Tensor):
                        prev_h_qat = prev_h_qat.cpu().numpy()
                    tensor_type = dense_input_name2tensor_type["prev_h"]
                    prev_h_quantize_func = eval(f"quantize_{tensor_type}")
                    prev_h_qat = prev_h_quantize_func(prev_h_qat, scale=name2scale["prev_h"])

                    if isinstance(prev_c_qat, torch.Tensor):
                        prev_c_qat = prev_c_qat.cpu().numpy()
                    tensor_type = dense_input_name2tensor_type["prev_c"]
                    prev_c_quantize_func = eval(f"quantize_{tensor_type}")
                    # prev_c_qat = prev_c_quantize_func(prev_c_qat, scale=name2scale["prev_c"])

                if isinstance(grid, torch.Tensor):
                    grid = grid.cpu().numpy()
                tensor_type = dense_input_name2tensor_type["grid"]
                grid_quantize_func = eval(f"quantize_{tensor_type}")
                grid = grid_quantize_func(grid, scale=name2scale["grid"])

                if isinstance(ref_points, torch.Tensor):
                    ref_points = ref_points.cpu().numpy()
                tensor_type = dense_input_name2tensor_type["ref_points"]
                ref_points_quantize_func = eval(f"quantize_{tensor_type}")
                ref_points = ref_points_quantize_func(ref_points, scale=name2scale["ref_points"])

            else:
                prev_h_qat = prev_h_qat.detach().cpu().numpy(),
                prev_c_qat = prev_c_qat.detach().cpu().numpy(),
                grid = grid.detach().cpu().numpy(),
                ref_points = ref_points.detach().cpu().numpy(),
            os.makedirs(f"{args.output_dir}/bin_files/ref_points/", exist_ok=True)
            os.makedirs(f"{args.output_dir}/bin_files/grid/", exist_ok=True)
            os.makedirs(f"{args.output_dir}/bin_files/prev_h/", exist_ok=True)
            os.makedirs(f"{args.output_dir}/bin_files/prev_c/", exist_ok=True)
            np.save(f"{args.output_dir}/bin_files/ref_points/{image_dump_name}.npy", ref_points)
            np.save(f"{args.output_dir}/bin_files/grid/{image_dump_name}.npy", grid)
            np.save(f"{args.output_dir}/bin_files/prev_h/{image_dump_name}.npy", prev_h_qat)
            np.save(f"{args.output_dir}/bin_files/prev_c/{image_dump_name}.npy", prev_c_qat)

            if config['Task']['map']['head']['with_map_prior'] and config['Task']['obstacle']['head'][
                'with_radar_prior']:
                res, prev_h_qat, prev_c_qat = quantized_model(
                    tuple((
                        bc_input,
                        prev_h_qat,
                        prev_c_qat,
                        grid,
                        obstacle_radar_prior_qat,
                        obstacle_radar_prior_mask,
                        obstacle_weight_qat,
                        map_radar_prior_qat,
                        map_prior_mask,
                        map_weight_qat,
                        ref_points,
                    ))
                )
            else:
                res, prev_h_qat = quantized_model(
                    tuple((
                        bc_input,
                        prev_h_qat,
                        grid,
                        navi_info_qat,
                        navi_info_resample_qat,
                        ref_points,
                    ))
                )
            obstacle_outputs = res['obstacle']
            if output_seg is not None:
                mapseg_outputs = res['map'][-1]
                map_outputs = res['map'][:-1]
            else:
                map_outputs = res['map']
                mapseg_outputs = []
            freespace_output = res['freespace']
            logic_outputs = res.get('logic', [])
            planning_outputs = res['planning']
            os.makedirs(f"{args.output_dir}/bc_model_raw_output/{image_dump_name}", exist_ok=True)
            np.save(f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/h.npy", prev_h_qat)
            if args.int_input:
                save_prefix = "quant_"
            else:
                save_prefix = ""
            for idx, out in enumerate(map_outputs):
                np.save(f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{save_prefix}map_outputs_{idx}.npy",
                        out)
            for idx, out in enumerate(mapseg_outputs):
                np.save(
                    f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{save_prefix}map_seg_outputs_{idx}.npy",
                    out)
            for idx, out in enumerate(obstacle_outputs):
                np.save(
                    f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{save_prefix}obstacle_outputs_{idx}.npy",
                    out)
            if isinstance(freespace_output, list):
                for idx, out in enumerate(freespace_output):
                    np.save(f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{save_prefix}freespace_{idx}.npy",
                            out)
            else:
                np.save(f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{save_prefix}freespace.npy",
                        freespace_output)
                freespace_output = [freespace_output]
            for idx, out in enumerate(logic_outputs):
                np.save(
                    f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{save_prefix}logic_outputs_{idx}.npy",
                    out)
            for idx, out in enumerate(planning_outputs):
                np.save(
                    f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{save_prefix}planning_outputs_{idx}.npy",
                    out)
            # obstacle
            if args.int_input:
                obstacle_scale_dict = name2scale["obstacle"]
                for obstacle_out_idx, obstacle_out_name in enumerate(
                        list(obstacle_scale_dict.keys())):
                    obstacle_out = obstacle_outputs[obstacle_out_idx]
                    out_shape = obstacle_out.shape
                    obstacle_scale = obstacle_scale_dict[obstacle_out_name]
                    if isinstance(obstacle_scale, tuple):
                        scale_len = len(obstacle_scale_dict[obstacle_out_name])
                        idx = out_shape.index(scale_len)
                        new_shape = [1] * len(out_shape)
                        new_shape[idx] = scale_len
                        obstacle_outputs[obstacle_out_idx] = obstacle_out * torch.tensor(obstacle_scale).view(
                            tuple(new_shape))
                    elif isinstance(obstacle_scale, float):
                        obstacle_outputs[obstacle_out_idx] = obstacle_out * obstacle_scale
                    else:
                        assert NotImplementedError

                for out, out_name in zip(obstacle_outputs, list(obstacle_scale_dict.keys())):
                    np.save(
                        f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{out_name}.npy",
                        out.cpu().numpy()
                    )

            qat_obstacle_output = obstacle_pre_postporcess(
                obstacle_outputs[0],
                obstacle_outputs[1],
                obstacle_outputs[2],
                obstacle_outputs[3:],
                vcs_range,
            )

            # map
            if args.int_input:
                map_scale_dict = name2scale["map"]
                for map_out_idx, map_out_name in enumerate(list(map_scale_dict.keys())):
                    map_out = map_outputs[map_out_idx]
                    out_shape = map_out.shape
                    map_scale = map_scale_dict[map_out_name]
                    if isinstance(map_scale, tuple):
                        scale_len = len(map_scale_dict[map_out_name])
                        idx = out_shape.index(scale_len)
                        if map_out_name in ["Map_ExtraLanelineType", "Map_ExtraSlotRodPt"]:
                            idx = 2
                        new_shape = [1] * len(out_shape)
                        new_shape[idx] = scale_len
                        map_outputs[map_out_idx] = map_out * torch.tensor(map_scale).view(tuple(new_shape))
                    elif isinstance(map_scale, float):
                        map_outputs[map_out_idx] = map_out * map_scale
                    else:
                        assert NotImplementedError

                for out, out_name in zip(map_outputs, list(map_scale_dict.keys())):
                    np.save(
                        f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{out_name}.npy",
                        out.cpu().numpy()
                    )

            qat_map_output = map_pre_postprocess(
                map_outputs[0],
                map_outputs[1],
                map_outputs[2],
                map_outputs[3:],
                num_polyline=config['Task']['map']['head']['num_polyline'],
                num_pts_per_polyline=config['Task']['map']['head']['num_pts_per_polyline'][-1],
            )

            # mapseg
            if output_seg is not None:
                if args.int_input:
                    mapseg_scale_dict = name2scale["mapseg"]
                    for mapseg_out_idx, mapseg_out_name in enumerate(list(mapseg_scale_dict.keys())):
                        mapseg_out = mapseg_outputs[mapseg_out_idx]
                        out_shape = mapseg_out.shape
                        mapseg_scale = mapseg_scale_dict[mapseg_out_name]
                        if isinstance(mapseg_scale, tuple):
                            scale_len = len(mapseg_scale_dict[mapseg_out_name])
                            idx = out_shape.index(scale_len)
                            new_shape = [1] * len(out_shape)
                            new_shape[idx] = scale_len
                            mapseg_outputs[mapseg_out_idx] = mapseg_out * torch.tensor(mapseg_scale).view(
                                tuple(new_shape))
                        elif isinstance(mapseg_scale, float):
                            mapseg_outputs[mapseg_out_idx] = mapseg_out * mapseg_scale
                        else:
                            assert NotImplementedError

                    for out, out_name in zip(mapseg_outputs, list(mapseg_scale_dict.keys())):
                        np.save(
                            f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{out_name}.npy",
                            out.cpu().numpy()
                        )
                qat_mapseg_outputs = torch.cat(mapseg_outputs, dim=1)

            # freespace
            if args.int_input:
                freespace_scale_dict = name2scale["freespace"]
                for fs_out_idx, freespace_out_name in enumerate(list(freespace_scale_dict.keys())):
                    freespace_scale = freespace_scale_dict[freespace_out_name]
                    out_shape = freespace_output[fs_out_idx].shape
                    if isinstance(freespace_scale, tuple):
                        scale_len = len(freespace_scale_dict[freespace_out_name])
                        idx = out_shape.index(scale_len)
                        new_shape = [1] * len(out_shape)
                        new_shape[idx] = scale_len
                        freespace_output[fs_out_idx] = freespace_output[fs_out_idx] * torch.tensor(
                            freespace_scale).view(tuple(new_shape))
                    elif isinstance(freespace_scale, float):
                        freespace_output[fs_out_idx] = freespace_output[fs_out_idx] * freespace_scale
                    else:
                        assert NotImplementedError
                for out, out_name in zip(freespace_output, list(freespace_scale_dict.keys())):
                    np.save(
                        f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{out_name}.npy",
                        out.cpu().numpy()
                    )

            # planning
            if args.int_input:
                planning_scale_dict = name2scale["planning"]
                for planning_out_idx, planning_out_name in enumerate(
                        list(planning_scale_dict.keys())):
                    planning_out = planning_outputs[planning_out_idx]
                    out_shape = planning_out.shape
                    planning_scale = planning_scale_dict[planning_out_name]
                    if isinstance(planning_scale, tuple):
                        scale_len = len(planning_scale_dict[planning_out_name])
                        idx = out_shape.index(scale_len)
                        new_shape = [1] * len(out_shape)
                        new_shape[idx] = scale_len
                        planning_outputs[planning_out_idx] = planning_out * torch.tensor(planning_scale).view(
                            tuple(new_shape))
                    elif isinstance(planning_scale, float):
                        planning_outputs[planning_out_idx] = planning_out * planning_scale
                    else:
                        assert NotImplementedError

                for out, out_name in zip(planning_outputs, list(planning_scale_dict.keys())):
                    np.save(
                        f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{out_name}.npy",
                        out.cpu().numpy()
                    )

            qat_planning_output = planning_pre_postprocess(
                planning_outputs[0],
                planning_outputs[1],
                # ego_info,
                num_trajectory=config['Task']['planning']['head']['num_trajectory'],
                num_pts_per_trajectory=config['Task']['planning']['head']['num_pts_per_trajectory'],
            )

            # logic
            if len(logic_outputs) > 0:
                if args.int_input:
                    logic_scale_dict = name2scale["logic"]
                    for logic_out_idx, logic_out_name in enumerate(list(logic_scale_dict.keys())):
                        logic_out = logic_outputs[logic_out_idx]
                        out_shape = logic_out.shape
                        logic_scale = logic_scale_dict[logic_out_name]
                        if isinstance(logic_scale, tuple):
                            scale_len = len(logic_scale_dict[logic_out_name])
                            idx = out_shape.index(scale_len)
                            new_shape = [1] * len(out_shape)
                            new_shape[idx] = scale_len
                            logic_outputs[logic_out_idx] = logic_out * torch.tensor(logic_scale).view(tuple(new_shape))
                        elif isinstance(logic_scale, float):
                            logic_outputs[logic_out_idx] = logic_out * logic_scale
                        else:
                            assert NotImplementedError

                    for out, out_name in zip(logic_outputs, list(logic_scale_dict.keys())):
                        np.save(
                            f"{args.output_dir}/bc_model_raw_output/{image_dump_name}/{out_name}.npy",
                            out.cpu().numpy()
                        )

                qat_logic_output = planning_pre_postprocess(
                    logic_outputs[0],
                    logic_outputs[1],
                    num_trajectory=config['Task']['logic']['head']['num_trajectory'],
                    num_pts_per_trajectory=config['Task']['logic']['head']['num_pts_per_trajectory'],
                )
            else:
                qat_logic_output = None

            preds_dict_obstacle = {}
            layer_key = 'layer_%d' % 3
            preds_dict_obstacle[layer_key] = qat_obstacle_output

            preds_dict_map = {}
            layer_key = 'layer_%d' % 3
            preds_dict_map[layer_key] = qat_map_output

            preds_dict_freespace = {}
            layer_key = 'layer_%d' % 0
            if isinstance(freespace_output, list):
                preds_dict_freespace[layer_key] = torch.cat(freespace_output, dim=1)
            else:
                preds_dict_freespace[layer_key] = freespace_output

            preds_dict_planning = {}
            layer_key = 'layer_%d' % 0
            preds_dict_planning[layer_key] = qat_planning_output

            preds_dict_logic = {}
            layer_key = 'layer_%d' % 3
            preds_dict_logic[layer_key] = qat_logic_output

            current_output_bc = {}
            current_output_bc['obstacle'] = {'preds': preds_dict_obstacle, 'extra_outs_dict': {}}
            current_output_bc['map'] = {'preds': preds_dict_map, 'extra_outs_dict': {}}
            if output_seg is not None:
                current_output_bc['map']['extra_outs_dict'].update({"map_seg": qat_mapseg_outputs})
            current_output_bc['freespace'] = {'preds': preds_dict_freespace, 'extra_outs_dict': {}}
            if qat_logic_output is not None:
                current_output_bc['logic'] = {'preds': preds_dict_logic, 'extra_outs_dict': {}}
            current_output_bc['planning'] = {'preds': preds_dict_planning, 'extra_outs_dict': {}}

            collect_recurrent_output(current_output_bc, recurrent_output_bc)
        concat_reccurent_output(output_dict_bc, recurrent_output_bc)

        if temporal_len != 50:
            mask_dict['obstacle']['mask'] = mask_dict['obstacle']['mask'][:temporal_len, ...]
            mask_dict['map']['mask'] = mask_dict['map']['mask'][:temporal_len, ...]
            mask_dict['freespace']['mask'] = mask_dict['freespace']['mask'][:temporal_len, ...]
            mask_dict['planning']['mask'] = mask_dict['planning']['mask'][:temporal_len, ...]
            if qat_logic_output is not None:
                mask_dict['logic']['mask'] = mask_dict['logic']['mask'][:temporal_len, ...]

        eval_pred_dict, _, _, eval_mask_dict = get_data_for_eval(output_dict_bc, None, None, mask_dict)
        eval_pred_dict = get_last_decoder_layer_output(eval_pred_dict)
        eval_pred_dict = unflatten_sequential_data(eval_pred_dict, bs, temporal_len)
        net.task.eval_or_infer(image, eval_pred_dict, None, eval_mask_dict, metadata, bs, temporal_len,
                               calibration, None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, help='config of model')
    parser.add_argument('--ckpt_path', type=str, help='save path of model')
    parser.add_argument('--bc_model_path', type=str, required=False, help='save path of model')
    parser.add_argument('--pack_path', type=str, help='file path of pack')
    parser.add_argument('--hbm_info_txt', default=None, help="hbm info txt file path.")
    parser.add_argument('--model_type', default="lite_driving",
                        help="optional lite_driving or pro_parking or pro_driving.")
    parser.add_argument('--evalset_config', type=str,
                        help='pack eval set config, when pack_path is not none, THIS ARG WILL BE INVALID')
    parser.add_argument('--output_dir', type=str, help='pack infer output path(viz and output json)',
                        default='./pack_results')
    parser.add_argument('--stage', default="qat", type=str, required=False, help='config train stage')
    parser.add_argument('--temporal_length', type=int, default=2, help='temporal length of input')
    parser.add_argument('--pix_format', type=str, default='rgb', help='image format')
    parser.add_argument('--task', type=str, nargs='+', required=False)
    parser.add_argument('--obstacle_conf', type=float, nargs='+', required=False,
                        help='best confidence score searched by evaluation when training')
    parser.add_argument('--map_conf', type=float, nargs='+', required=False,
                        help='best confidence score searched by evaluation when training')
    parser.add_argument('--logic_conf', type=float, nargs='+', required=False,
                        help='best confidence score searched by evaluation when training')
    parser.add_argument('--debug_infer', type=str, default=True, required=False,
                        help='debug mode for pack infer')
    parser.add_argument('--interpolated_odometry', type=float, default=False, required=False,
                        help='interpolated_odometry')
    parser.add_argument('--gen_video', default=True, type=bool)
    args = parser.parse_args()

    phase = 'pack_infer'
    model_name = os.path.basename(args.ckpt_path)
    args.path = '/horizon-bucket/fleet3/Data/NGX_Lite/Driving/EN0387/20250224/EN0387_20250224-104856-733'
    # args.pack_path = "/horizon-bucket/carizon_auto_eval_jfs/yi.hu/pack-20241211-192141/"  # driving
    # args.pack_path = "/horizon-bucket/carizon_auto_eval_jfs/yi.hu/pack_xp35_20250218_163111/"  # lite driving
    # args.pack_path = "/horizon-bucket/carizon_perception_model/Bev/users/jili.li/packs/pack-20250126-131918" # radar driving v3 pack
    # args.pack_path = "/horizon-bucket/carizon_perception_model/Bev/users/jili.li/packs/"   # radar driving v2 pack
    # args.pack_path = "/horizon-bucket/carizon_auto_eval_jfs/yi.hu/parking_bad_case/"  # parking
    # args.pack_path = "/horizon-bucket/carizon_auto_eval_jfs/yi.hu/pack_xp35_20250218_174611/"  # fisheye parking
    if args.evalset_config == None and args.pack_path == None:
        raise ValueError("Must assign either pack_path (xx.pack) or evalset_config (xx.yaml)")
    assert args.hbm_info_txt is not None, "hbm info txt cannot be empty."
    args.inputs_nv12 = True
    args.int_input = True

    if args.pack_path:
        updated_pack_list = PackListParser.parse([args.pack_path])
        update_evalset_config = dict(all_task=updated_pack_list)
    elif args.evalset_config:
        evalset_config = yaml.load(open(args.evalset_config), Loader=yaml.FullLoader)
    for task, pack_info in update_evalset_config.items():
        for pack_path, jira_key in zip(pack_info['pack_list'], pack_info['jira_key_list']):
            print('Infer pack:', pack_path, ', JIRA key:', jira_key)
            config = load_config(args, phase=phase, stage=args.stage)
            input_size = config['Global']['raw_size']
            update_config_for_pack_infer(pack_path, args.temporal_length, args.pix_format, args.interpolated_odometry,
                                         input_size, config)
            pack_name = os.path.splitext(os.path.basename(pack_path))[0]
            pack_name = pack_name.rpartition('_')[0]
            save_dir = os.path.join(args.output_dir, model_name, task, pack_name)
            os.makedirs(save_dir, exist_ok=True)
            overwrite_save_path(save_dir, config)

    net = BevNet(config=config)
    model_path = args.bc_model_path

    infer_multi_process(
        net.task.infer_dataset,
        model_path,
        net,
        args.temporal_length,
        config,
        args.task,
        args.model_type,
        net.task.vcs_range,
    )

    if args.gen_video:
        create_video(args.output_dir)
