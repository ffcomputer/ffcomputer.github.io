import argparse
import os
import json
import numpy as np
from typing import Union
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--calib', help='directory contain raw calibration file')
    args = parser.parse_args()
    return args


def transform_euler2rotMat(rpyAngle: Union[list, tuple, np.ndarray]):
    """Alibi roation, (horizon) new axis, not opencv axis."""
    roll, pitch, yaw = rpyAngle
    rotMat_z = np.zeros((3, 3))
    rotMat_z[0, 0] = np.cos(yaw)
    rotMat_z[0, 1] = -np.sin(yaw)
    rotMat_z[1, 0] = np.sin(yaw)
    rotMat_z[1, 1] = np.cos(yaw)
    rotMat_z[2, 2] = 1

    rotMat_y = np.zeros((3, 3))
    rotMat_y[0, 0] = np.cos(pitch)
    rotMat_y[0, 2] = np.sin(pitch)
    rotMat_y[1, 1] = 1
    rotMat_y[2, 0] = -np.sin(pitch)
    rotMat_y[2, 2] = np.cos(pitch)

    rotMat_x = np.zeros((3, 3))
    rotMat_x[0, 0] = 1
    rotMat_x[1, 1] = np.cos(roll)
    rotMat_x[1, 2] = -np.sin(roll)
    rotMat_x[2, 1] = np.sin(roll)
    rotMat_x[2, 2] = np.cos(roll)
    rotMat_xyz = rotMat_x @ rotMat_y @ rotMat_z
    return rotMat_xyz


def get_np_float():
    curr_version = np.__version__
    if curr_version >= str(1.20):
        return np.float_
    else:
        return np.float


def parse_extrinsicParam(config):
    # fix: local to vcs coord(vcs_pt = poseMat_local2vcs * local_pt)
    poseMat_local2vcs = np.eye(4, dtype=get_np_float())
    rotMat_local2vcs = transform_euler2rotMat(
        np.array(config["vcs"]["rotation"])
    )
    poseMat_local2vcs[:3, :3] = rotMat_local2vcs
    poseMat_local2vcs[0:3, 3] = np.array(config["vcs"]["translation"]).T

    # fix: Horizon camera (horizon defined axis) to local coord
    # (local_pt = poseMat_Hcam2local * Hcam_pt)
    poseMat_Hcam2local = np.eye(4, dtype=get_np_float())
    cam_x = config["camera_x"]
    cam_y = config["camera_y"]
    cam_z = config["camera_z"]
    roll = config["roll"]
    pitch = config["pitch"]
    yaw = config["yaw"]
    rotMat_Hcam2local = transform_euler2rotMat([roll, pitch, yaw])
    poseMat_Hcam2local[:3, :3] = rotMat_Hcam2local
    poseMat_Hcam2local[0:3, 3] = np.array([cam_x, cam_y, cam_z]).T
    print("Hcam2local:", poseMat_Hcam2local)
    # fix: Camera coord (opencv axis) to Horizon camera coord
    # (Hcam_pt = poseMat_opencvCam2Hcam * opencv_pt)
    poseMat_opencvCam2Hcam = np.array(
        [0, 0, 1, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1]
    ).reshape((4, 4))

    # VCS-> Local -> Camera coord (horizon defined axis)
    # -> Camera coord (opencv axis)
    print("vcs2Hcam2vcs:", np.dot(poseMat_local2vcs, poseMat_Hcam2local))
    poseMat_opencvcam2vcs = np.dot(
        np.dot(poseMat_local2vcs, poseMat_Hcam2local), poseMat_opencvCam2Hcam
    )
    poseMat_vcs2opencvcam = np.linalg.inv(poseMat_opencvcam2vcs)

    return poseMat_vcs2opencvcam


def get_calib_param(raw_dict):
    calib_param = {}
    distort = np.array(raw_dict['distort'])
    # fisheye is 4, padding to 8, other is 8
    if len(distort) == 4:
        distort = np.concatenate([distort, np.zeros_like(distort)])
    calib_param['distCoeffs'] = distort
    intrinsic = np.eye(3)
    intrinsic[0, 0] = raw_dict['focal_u']
    intrinsic[1, 1] = raw_dict['focal_v']
    intrinsic[0, 2] = raw_dict['center_u']
    intrinsic[1, 2] = raw_dict['center_v']
    calib_param['intrinsic'] = intrinsic
    calib_param['extrinsic'] = parse_extrinsicParam(raw_dict)
    intrinsic_expand = np.zeros((3, 4))
    intrinsic_expand[0:3, 0:3] = calib_param["intrinsic"]
    print("intrinsic:", calib_param["intrinsic"])
    print("extrinsic:", calib_param["extrinsic"])
    print("vcs2img:", np.dot(intrinsic_expand, calib_param["extrinsic"]))
    return calib_param


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)


def dump_json(data_dict):
    json_string = json.dumps(data_dict, cls=NumpyEncoder, indent=2)
    # Save the JSON string to a file
    with open('output.json', 'w') as json_file:
        json_file.write(json_string)


if __name__ == '__main__':
    args = parse_args()
    camera_config = {
        'camera_front': 'camera-5',
        'fisheye_front': 'camera-1',
        'fisheye_rear': 'camera-0',
        'fisheye_left': 'camera-2',
        'fisheye_right': 'camera-3',
        'camera_rear': 'camera-4',
    }
    calib_dict = defaultdict(dict)
    for cam_name, cam_id in camera_config.items():
        cam_json = os.path.join(args.calib, f'{cam_id}/camera_0.json')
        with open(cam_json, 'r') as f:
            data = json.load(f)
            print("cam_name:", cam_name)
            calib_param = get_calib_param(data)
            for key, param in calib_param.items():
                calib_dict[key][cam_name] = param

    dump_json(calib_dict)
