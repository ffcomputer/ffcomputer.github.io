import os
import fnmatch
import torch
import torch.nn as nn
import numpy as np
import cv2
import copy
from pytorch_lightning.utilities import rank_zero_info
from util.version_util import get_np_int
from task.planning.head.planning_head import control_to_traj
from model.bev_net import BevNet
from engine.load_and_save_callback import QATCallback
import horizon_plugin_pytorch as horizon
from horizon_plugin_pytorch.quantization import hbdk4 as hb4
from task.base.util.head_util import img_to_vcs
from PIL import Image
from infra.qat_tools.name_cfg import *

node_type_mapping = {
    "qnt.quantize": "Quantize",
    "qnt.dequantize": "Dequantize",
    "hbir.transpose": "Transpose",
    "hbtl.call::quant::qcast": "Quantize",
    "hbtl.call::quant::dcast": "Dequantize",
    "hbtl.call::native::Transpose": "Transpose",
    "hbir.cast_type": "Cast",
    "hbir.reshape": "Reshape",
    "hbtl.call::native::Cast": "Cast",
    "hbtl.call::native::Reshape": "Reshape",
}
def clone_param_src_2_tgt(src_state_dict, tgt_state_dict, clone_keys_list=[]):
    for key, value in src_state_dict.items():
            if not any(target_key in key for target_key in clone_keys_list):
                continue
            tgt_state_dict[key] = value

def judge_task_from_outputname(task_list, output_name):
    for take_name in task_list:
        if take_name in output_name.lower():
            return take_name
    return None


def create_video(
        img_dir,
        extensions=['jpg', 'jpeg', 'png']
):
    image_files = []
    for root, _, files in os.walk(img_dir):
        for extension in extensions:
            for filename in fnmatch.filter(files, f'*.{extension}'):
                image_files.append(os.path.join(root, filename))
    filelist = sorted(image_files)
    assert len(filelist)
    h, w, _ = cv2.imread(filelist[0]).shape
    size = (w, h)
    video = cv2.VideoWriter(
        "visualize.mp4",
        cv2.VideoWriter_fourcc("m", "p", "4", "v"),
        10,
        size,
    )
    for item in filelist:
        img = cv2.imread(item).astype("uint8")
        video.write(img)
    video.release()


def parse_input_info(
        hbm_info_path: str,
        model_type: str,
        task_list: list,
):
    """
    Args:
        hbm_info_path: hbm info txt path.
        model_type: optional pro_parking, pro_driving and lite_driving.
        task_list: task list.
    """
    name_list = []
    dense_input_name2layout = eval(f"{model_type}_dense_input_name2layout")
    for input_name, input_type in dense_input_name2layout.items():
        if input_type == "ddr":
            name_list.append(input_name)
    output_name2desc = eval(f"{model_type}_output_name2desc")
    for output_name in output_name2desc.keys():
        name_list.append(output_name)

    scale_info_list = []
    with open(hbm_info_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            line = line.strip()
            if not line:  # Skip empty lines
                continue
            if line.startswith('scale data:'):
                scale_value = eval(line.strip('scale data: ').strip(", "))
                scale_info_list.append(scale_value)

    name2scale = {}
    if "radar_prior_mask" in name_list:
        name_list.remove("radar_prior_mask")
    if "map_prior_mask" in name_list:
        name_list.remove("map_prior_mask")
    assert len(name_list) == len(scale_info_list)
    for name, scale in zip(name_list, scale_info_list):
        if not (name in dense_input_name2layout):
            task_name = judge_task_from_outputname(task_list, name)
        else:
            task_name = None
        if task_name is None:
            name2scale[name] = scale
        else:
            name2scale.setdefault(task_name, {})
            name2scale[task_name][name] = scale
    return name2scale


def obstacle_pre_postporcess(
        reference,
        cls_out,
        reg_out,
        attr_out_list,
        vcs_range,
):
    reg_out += reference
    reg_out = reg_out.sigmoid()
    reg_out = img_to_vcs(reg_out, vcs_range)
    attr_outs = torch.cat(attr_out_list, -1)
    out = torch.cat([cls_out, reg_out, attr_outs], dim=-1)  # bs,nq,n_attr
    return out


def planning_pre_postprocess(
    cls_out,
    pts_out,
    # ego_info,
    num_trajectory,
    num_pts_per_trajectory,
):
    cls_out = cls_out.view(1, num_trajectory, -1)
    pts_out = pts_out.view(1, num_trajectory, num_pts_per_trajectory, 2)
    # trajectory state (xyyawv)
    # assert len(ego_info.shape) == 2 and ego_info.shape[1] == 16

    # speed = ego_info[:, 1:2].unsqueeze(1).repeat(1, num_trajectory, 1).view(-1, 1) # bs*N,m,4
    pts_out = pts_out.view(num_trajectory, num_pts_per_trajectory, 2)
    # pts_out = control_to_traj(pts_out, speed)  # bs*N,m,4
    pts_out = torch.cat([pts_out, pts_out], dim=-1)
    pts_out = pts_out.view(1, num_trajectory, num_pts_per_trajectory, 4) \
                    .view(1, num_trajectory, -1) # bs,N,mx4
    pts_out = pts_out.view(1, num_trajectory, -1) # bs,N,mx4
    y = torch.cat([pts_out, cls_out], dim=-1) # bs,N,mx4+1
    return y

def map_pre_postprocess(
        reference,
        cls_out,
        pts_out,
        attr_out_list,
        num_polyline,
        num_pts_per_polyline,
):
    reference = reference.view(1, -1, 2)
    pts_out = pts_out.view(1, -1, 2)
    pts_out += reference
    pts_out = pts_out.sigmoid()
    pts_out = pts_out.view(1, num_polyline, num_pts_per_polyline, -1)
    fake_cls_out = torch.zeros(
        size=(1, num_polyline, num_pts_per_polyline - 1, cls_out.shape[-1]),
        device=cls_out.device
    )
    cls_out = torch.cat([cls_out[:, :, None, :], fake_cls_out], dim=2)
    tmp_attr_list = []
    for i in attr_out_list:
        tmp_attr_list.append(i.view(i.shape[0], i.shape[1], num_pts_per_polyline, -1))
    attr_outs = torch.cat(tmp_attr_list, -1)
    attr_outs = attr_outs.view(attr_outs.shape[0], attr_outs.shape[1], num_pts_per_polyline, -1)
    out = torch.cat([cls_out, pts_out, attr_outs], dim=-1)
    return out


def get_type_for_hbtl_call(attached_op):
    schema = attached_op.schema
    node_type = attached_op.type + "::" + \
                schema.namespace + "::" + schema.signature
    return node_type


def remove_op(func, op_type=None, op_name=None):
    for loc in func.inputs + func.outputs:
        if not loc.is_removable[0]:
            continue
        attached_op = loc.get_attached_op[0]
        removed = None
        if op_name and attached_op.name in op_name:
            removed, diagnostic = loc.remove_attached_op()
        elif op_type and attached_op.type in node_type_mapping.keys() \
                and node_type_mapping[attached_op.type] in op_type:
            removed, diagnostic = loc.remove_attached_op()
        elif attached_op.type == "hbtl.call":
            node_type = get_type_for_hbtl_call(attached_op)
            if op_type and node_type in node_type_mapping.keys() \
                    and node_type_mapping[node_type] in op_type:
                removed, diagnostic = loc.remove_attached_op()
        if removed is True:
            print(f'Remove node', op_type, "successfully")
        if removed is False:
            raise ValueError(f'Remove node type', op_type,
                             f"Failed when deleting {attached_op.name} operator,"
                             f"error: {diagnostic}")


def quantize_int8(data, scale):
    data_int = np.clip(
        np.floor(data / scale + 0.5), -128, 127
    ).astype(np.int8)
    return data_int


def quantize_int16(data, scale):
    data_int = np.clip(
        np.floor(data / scale + 0.5), -32768, 32767
    ).astype(np.int16)
    return data_int


def generate_nv12(
        input_path=None,
        img=None,
        output_path='./',
        save_bin=False
):
    """
    Args:
        input_path: png or jpg image path.
        img: image array.
        output_path: save path dir.
        save_bin: whether to save the nv12 bin file.
    """
    if input_path is not None:
        img = Image.open(input_path)
    else:
        assert img is not None
    w, h = img.size
    # Convert the image to YUV format
    yuv_img = img.convert('YCbCr')
    y_data, u_data, v_data = yuv_img.split()

    # Converts Y, U, and V channel data to byte streams
    y_data_bytes = y_data.tobytes()
    u_data_bytes = u_data.resize((u_data.width // 2, u_data.height // 2)).tobytes()
    v_data_bytes = v_data.resize((v_data.width // 2, v_data.height // 2)).tobytes()

    # Arrange UV data in the form of UVUVUV
    uvuvuv_data = bytearray()
    for u_byte, v_byte in zip(u_data_bytes, v_data_bytes):
        uvuvuv_data.extend([u_byte, v_byte])

    nv12_data = y_data_bytes + uvuvuv_data

    if save_bin:
        # y data
        y_path = output_path + "_y.bin"
        with open(y_path, 'wb') as f:
            f.write(y_data_bytes)

        # uv data
        uv_path = output_path + "_uv.bin"
        with open(uv_path, 'wb') as f:
            f.write(uvuvuv_data)

        # save NV12 file
        nv12_path = output_path + "_nv12.bin"
        with open(nv12_path, 'wb') as f:
            f.write(nv12_data)

    y = np.frombuffer(y_data_bytes, dtype=np.uint8).reshape(1, h, w, 1).astype(np.uint8)
    uv = np.frombuffer(uvuvuv_data, dtype=np.uint8).reshape(1, h // 2, w // 2, 2).astype(np.uint8)
    return y, uv


def image2nv12(image):
    image = image.astype(np.uint8)
    height, width = image.shape[0], image.shape[1]
    yuv420p = cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420).reshape((height * width * 3 // 2,))
    y = yuv420p[:height * width].reshape(1, height, width, 1)
    uv_planar = yuv420p[height * width:].reshape((1, 2, height // 2, width // 2))
    uv = uv_planar.transpose((0, 2, 3, 1))
    return y, uv


def image2nv12(image):
    image = image.astype(np.uint8)
    height, width = image.shape[0], image.shape[1]
    yuv420p = cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420).reshape((height * width * 3 // 2,))
    y = yuv420p[:height * width].reshape(1, height, width, 1)
    uv_planar = yuv420p[height * width:].reshape((1, 2, height // 2, width // 2))
    uv = uv_planar.transpose((0, 2, 3, 1))
    return y, uv


def init_model(
        args,
        config,
        qinput_data,
        ref_points,
):
    qat_model = BevNet(
        config,
        compile_model=True
    )
    example_inputs = (
        copy.deepcopy(qinput_data),
        ref_points,
    )
    qat_callback = QATCallback(
        load_from=args.qat_ckpt_path,
        dirpath=args.output_dir,
        config=config,
    )
    qat_model.forward = qat_model.onnx_export
    qat_model.model['view_transformation'].forward = qat_model.model['view_transformation'].onnx_export
    qat_model.model['temporal'].forward = qat_model.model['temporal'].onnx_export
    qat_model = qat_callback.convert(
        qat_model,
        example_inputs,
    )
    qat_checkpoint = load_checkpoint(args.qat_ckpt_path)
    miss, unexpected = qat_model.load_state_dict(qat_checkpoint, strict=False)
    rank_zero_info(f"miss key: {miss}")
    rank_zero_info(f"unexpected key: {unexpected}")
    for _, module in qat_model.model.items():
        module.eval()
        horizon.quantization.set_fake_quantize(
            module,
            horizon.quantization.FakeQuantState.VALIDATION
        )

    return qat_model


def flatten_result(pred_result):
    res_list = []
    for i in range(len(pred_result)):
        res_list.extend(list(pred_result[i]))
    return res_list


def cosine_dist(vec1, vec2):
    vec1 = vec1.flatten().astype(np.float32)
    vec2 = vec2.flatten().astype(np.float32)
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)

    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0  # Handle zero vector case
    similarity = dot_product / (norm_vec1 * norm_vec2)
    return similarity


def compare_data_print(data1, data2, result_str):
    abs_sub = torch.abs(data1 - data2).type(torch.float64)
    max_diff = torch.max(abs_sub)
    avg_diff = abs_sub.mean().item()
    cos = cosine_dist(data1.detach().numpy(), data2.detach().numpy())
    out_str = "shape: {}  cos:{} 最大差值:{} 平均差值 :{} range:({}, {})" \
        .format(data1.shape, cos, max_diff, avg_diff, torch.min(data1), torch.max(data1))
    result_str += " \n" + out_str
    print("=" * 5, out_str, "=" * 5)
    return result_str


def compare_out(data1, data2, out_path, model1_name, model2_name):
    assert len(data1) == len(data2)
    result_str = "\n\n"
    for output1, output2 in zip(data1, data2):
        result_str = compare_data_print(
            output1,
            output2,
            result_str,
        )
    print("=" * 50, f"compare {model1_name} with {model2_name} end", "=" * 50)
    with open(out_path, "a+") as ft:
        ft.write(result_str)
        ft.close()


def get_dummy_data(inputs_dir, config, model_type):
    calibration = np.load(f"{inputs_dir}/caib.npy", allow_pickle=True).tolist()
    metadata = np.load(f"{inputs_dir}/metadata.npy", allow_pickle=True).tolist()

    if model_type == "pro_driving":
        dummy_data = np.load(
            f"{inputs_dir}/input_imgs_7v.npy",
            allow_pickle=True
        ).tolist()
        ref_points = torch.from_numpy(
            np.load(f"{inputs_dir}/ref_points.npy")
        )[0].unsqueeze(0)
        for k, v in dummy_data["image"].items():
            dummy_data["image"][k] = v[0].unsqueeze(0).cpu()
    else:
        dummy_data = np.load(
            f"{inputs_dir}/input_imgs_new.npy",
            allow_pickle=True
        ).tolist()
        ref_points = torch.from_numpy(
            np.load(f"{inputs_dir}/parking_ref.npy")
        ).unsqueeze(0)
        for k, v in dummy_data["image"].items():
            dummy_data["image"][k] = v.cpu()

    if 'Temporal' in config:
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

        # lstm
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
        dummy_data['prev_h'] = prev_h

        grid = torch.zeros(
            1,
            grid_shape[0] * upsample_ratio,
            grid_shape[1] * upsample_ratio,
            2,
            dtype=torch.float32
        )
        dummy_data['grid'] = grid
    # radar
    if config['Task']['obstacle']['head']['with_radar_prior']:
        dummy_data['radar'] = torch.from_numpy(np.load(f'{inputs_dir}/radar_inputs/radar_prior.npy'))
        dummy_data['radar_prior_mask'] = torch.from_numpy(np.load(f'{inputs_dir}/radar_inputs/radar_prior_mask.npy'))
        dummy_data['obstacle_weight'] = torch.from_numpy(np.load(f'{inputs_dir}/radar_inputs/obstacle_weight.npy'))

    if config['Task']['map']['head']['with_map_prior']:
        dummy_data['map_prior'] = torch.from_numpy(np.load(f'{inputs_dir}/radar_inputs/map_prior_new.npy'))
        dummy_data['map_prior_mask'] = torch.from_numpy(np.load(f'{inputs_dir}/radar_inputs/map_prior_mask.npy'))
        dummy_data['map_weight'] = torch.from_numpy(np.load(f'{inputs_dir}/radar_inputs/map_weight.npy'))
    # planning
    if "planning" in config['Task']:
        dummy_data['navi_info'] = torch.zeros(
            1,
            1024,
            3,
            dtype=torch.float32
        )
    if "logic" in config['Task']:
        dummy_data['navi_info_resample'] = torch.zeros(
            1,
            1024,
            3,
            dtype=torch.float32
        )
    return (
        dummy_data,
        ref_points,
        calibration,
        metadata
    )


def load_checkpoint(path):
    if path.startswith("https"):
        checkpoint = torch.hub.load_state_dict_from_url(path,
                                                        map_location="cpu",
                                                        progress=False)
    else:
        checkpoint = torch.load(path, map_location="cpu")

    return checkpoint


class HbirModule(nn.Module):
    def __init__(self, hbir_module) -> None:
        super().__init__()
        self.hbir_module = hbir_module
        self.input_flattener = hb4.get_hbir_input_flattener(hbir_module)
        self.output_unflattener = hb4.get_hbir_output_unflattener(hbir_module)

    def forward(self, input):
        flat_input = self.input_flattener(input)
        hbir_rets = self.hbir_module[0](*flat_input)
        rets = self.output_unflattener(hbir_rets)

        return rets
