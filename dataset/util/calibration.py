import json
import os
import copy
import hashlib
import uuid
from typing import Union
import fsspec
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from util.version_util import get_np_float

VALID_Z = 0.05
HOMO_PAD_VALUE = 65535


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


def rotateMatrixToEulerAngles(R):
    theta_z = np.arctan2(R[1, 0], R[0, 0])
    theta_y = np.arctan2(-1 * R[2, 0], np.sqrt(R[2, 1] * R[2, 1] + R[2, 2] * R[2, 2]))
    theta_x = np.arctan2(R[2, 1], R[2, 2])
    theta = np.array([theta_x / np.pi * 180, theta_y / np.pi * 180, theta_z / np.pi * 180])
    return theta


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

    # fix: Camera coord (opencv axis) to Horizon camera coord
    # (Hcam_pt = poseMat_opencvCam2Hcam * opencv_pt)
    poseMat_opencvCam2Hcam = np.array(
        [0, 0, 1, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1]
    ).reshape((4, 4))

    # VCS-> Local -> Camera coord (horizon defined axis)
    # -> Camera coord (opencv axis)
    poseMat_opencvcam2vcs = np.dot(
        np.dot(poseMat_local2vcs, poseMat_Hcam2local), poseMat_opencvCam2Hcam
    )
    poseMat_vcs2opencvcam = np.linalg.inv(poseMat_opencvcam2vcs)

    return poseMat_vcs2opencvcam


def get_ego_pose(odo):
    poseMat_vcs2world = np.eye(4, dtype=get_np_float())
    rotMat_vcs2wrold = transform_euler2rotMat(
        odo[3:]
    )
    poseMat_vcs2world[:3, :3] = rotMat_vcs2wrold
    poseMat_vcs2world[0:3, 3] = np.array(odo[:3]).T

    return poseMat_vcs2world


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
    return calib_param


class Calibration(object):  # noqa: D205,D400
    """Get intrinsic and extrinsic param of camera

    """

    def __init__(
            self,
            calib_path: str,
            calib_param: dict = None,
    ):
        self.calib_path = calib_path
        self.calib_param = calib_param
        calib_param_file = os.path.join(
            self.calib_path, "calibration.json"
        )
        if os.path.exists(calib_param_file):
            with open(calib_param_file, "r") as f:
                self.calib_param_dict = json.load(f)

    @staticmethod
    def _get_T_lidar2vcs(
            lidar_param_file: str,
            camera_param_file: str,
    ):
        """Get lidar to vcs transform.

        Lidar param file is log_tran file and camera param file is yaml file.
        If both param files contain lidar2vcs, prefer to use lidar2vcs in
        camera param file.
        """
        with fsspec.open(camera_param_file, "r") as fid:
            content = fid.read()
        camera_params = yaml.safe_load(content)
        if "lidar2vcs" in camera_params:
            lidar2vcs = np.array(camera_params["lidar2vcs"]).reshape((2, 3))
        else:
            with open(lidar_param_file, "r") as f:
                lidar2vcs = f.readlines()
                for id, v in enumerate(lidar2vcs):
                    if "lidar2vcs" in v:
                        rpy_file = lidar2vcs[id + 1]
                        xyz_file = lidar2vcs[id + 2]
                        break

            rpy = rpy_file.split()
            xyz = xyz_file.split()
            lidar2vcs = np.zeros((2, 3))
            for idx, e in enumerate(rpy[1:]):
                lidar2vcs[0, idx] = float(e.split(",")[0])
            for idx, e in enumerate(xyz[1:]):
                lidar2vcs[1, idx] = float(e.split(",")[0])

        return lidar2vcs

    def _get_calib_parameters(
            self,
            camera_view_name: str,
            lidar_param_file: str = None,
            camera_param_file: str = None,
            calib_param_file: str = None,
            attribute_param_file: str = None,
            site_id: str = None,
    ):
        """Get calib params such as lidar extrinsics and camera intrinsics.

        Note that lidar extrinsics include lidar2vcs/lidar2cam transforms,
        camera intrinsics include K and distort coefficients.

        Args:
            camera_view_name str: camera view name, e.g., "camera_front".
            lidar_param_file str: params file for lidar, e.g.,
                "path/to/log_trans".
            camera_param_file str: params file for camera, e.g.,
                "path/to/camera_front.yaml".
            calib_param_file str: a calibration params json file, e.g.,
                "xxx/calibration.json", contains calibration parameters
                for lidar and cameras, refer to calibration params version
                in aidi data system.
            attribute_param_file: a attribute json, generated from the HDE-M,
                contains the pack's calibration and sync infomation.

        Returns:
            list array: vcs2cam, camera K, distort coeffs, cam2local eular,
                    cam2local_trans and T_local2vcs
        """
        if calib_param_file is not None and os.path.exists(calib_param_file):
            # unify camera name in calib_param_file
            camera_view_rename = {
                "camera_front_left": "camera_frontleft",
                "camera_front": "camera_front",
                "camera_front_right": "camera_frontright",
                "camera_rear_left": "camera_rearleft",
                "camera_rear": "camera_rear",
                "camera_rear_right": "camera_rearright",
                "fisheye_front": "camera_fisheye_front",
                "fisheye_rear": "camera_fisheye_rear",
                "fisheye_left": "camera_fisheye_left",
                "fisheye_right": "camera_fisheye_right",
                "camera_front_30fov": "camera_front_30fov",
                "camera_rear_wide": "camera_rear_wide",
            }

            # The calibration.json file may contains only "lidar_top_2_vcs"
            # or "lidar_2_vcs" or both.
            # (1) if "lidar_2_vcs" only, only use "lidar_2_vcs"
            # (2) if "lidar_2_vcs" and "lidar_top_2_vcs" both exists, the
            #     xyz in both is different, we use "lidar_top_2_vcs" to
            #     keep same to attribute.json file.
            calib_param = self.calib_param_dict
            if site_id in calib_param:
                calib_param = calib_param[site_id]
            lidar2vcs = calib_param.get("lidar_top_2_vcs", "lidar_2_vcs")
            R_lidar2vcs = (
                Rotation.from_euler(
                    "xyz",
                    lidar2vcs["rpy"],
                )
            ).as_matrix()
            t_lidar2vcs = np.array(
                lidar2vcs["xyz"],
            )
            T_lidar2cam = np.array(
                calib_param[
                    f"lidar_top_2_{camera_view_rename[camera_view_name]}"
                ]
            )
            K = np.array(
                calib_param[camera_view_rename[camera_view_name]]["K"]
            )
            d_coef = np.array(
                calib_param[camera_view_rename[camera_view_name]]["d"]
            )
        elif attribute_param_file is not None and os.path.exists(
                attribute_param_file
        ):
            # unify camera name in calib_param_file
            with open(attribute_param_file, "r") as f:
                attribute_param = json.load(f)
            calib_param = attribute_param["calibration"]
            lidar2vcs = np.array(
                calib_param["lidar_top_2_chassis"], dtype=np.float32
            )
            R_lidar2vcs = lidar2vcs[:3, :3].copy()
            t_lidar2vcs = lidar2vcs[:3, 3].copy()

            K = np.array(calib_param[camera_view_name]["K"], dtype=np.float32)
            d_coef = np.array(
                calib_param[camera_view_name]["d"], dtype=np.float32
            )

            if calib_param.get(f"lidar_top_2_{camera_view_name}", None):
                T_lidar2cam = np.array(
                    calib_param[f"lidar_top_2_{camera_view_name}"],
                    dtype=np.float32,
                )
            else:
                # use np.linalg.inv(T_local2vcs @ T_cam2local）to get T_vcs2cam
                # if "lidar_top_2_{camera_view_name}" not in attribute.json.
                T_vcs2cam = parse_extrinsicParam(calib_param[camera_view_name])

                return (
                    T_vcs2cam,
                    K,
                    d_coef,
                )
        else:
            assert os.path.exists(lidar_param_file), lidar_param_file
            assert os.path.exists(camera_param_file), camera_param_file

            T_lidar2vcs_file = self._get_T_lidar2vcs(
                lidar_param_file, camera_param_file
            )
            with open(camera_param_file, "r") as f:
                params = yaml.load(f, Loader=yaml.FullLoader)

            R_lidar2vcs = (
                Rotation.from_euler(
                    "xyz",
                    [
                        T_lidar2vcs_file[0, 0],
                        T_lidar2vcs_file[0, 1],
                        T_lidar2vcs_file[0, 2],
                    ],
                )
            ).as_matrix()
            t_lidar2vcs = np.array(
                [
                    T_lidar2vcs_file[1, 0],
                    T_lidar2vcs_file[1, 1],
                    T_lidar2vcs_file[1, 2],
                ]
            )

            # lidar to camera
            R0_lidar2cam = params["extrinsic"]["rotation0"]
            t0_lidar2cam = params["extrinsic"]["translation0"]

            R_lidar2cam = Rotation.from_quat(
                [
                    R0_lidar2cam["q.x"],
                    R0_lidar2cam["q.y"],
                    R0_lidar2cam["q.z"],
                    R0_lidar2cam["q.w"],
                ]
            ).as_matrix()
            t_lidar2cam = np.array(
                [t0_lidar2cam["x"], t0_lidar2cam["y"], t0_lidar2cam["z"]]
            )
            T_lidar2cam = np.zeros((4, 4))
            T_lidar2cam[:3, :3] = R_lidar2cam
            T_lidar2cam[3, 3] = 1
            T_lidar2cam[:3, 3] = t_lidar2cam

            K0 = params["intrinsic"]["cameraMatrix0"]
            d_coef = np.array(K0["distCoeffs"])
            K = np.array(
                [
                    [K0["ax"], 0, K0["ux"]],
                    [0, K0["ay"], K0["uy"]],
                    [0, 0, 1],
                ]
            )

        T_lidar2vcs = np.zeros((4, 4))
        T_lidar2vcs[:3, :3] = R_lidar2vcs
        T_lidar2vcs[:3, 3] = t_lidar2vcs
        T_lidar2vcs[3, 3] = 1

        T_vcs2cam = np.matmul(T_lidar2cam, np.linalg.inv(T_lidar2vcs))

        return (
            T_vcs2cam,
            K,
            d_coef,
        )

    def get_meta_info(self, camera_view_names, per_view_shape, frames):
        """Get calibration param used for calculate homooffset.

        or other used.
        """
        T_vcs2cams = {}
        intrinsics = {}
        distort_coeffs = {}
        img_shape = {}

        assert self.calib_path is not None or self.calib_param is not None
        assert len(camera_view_names) == len(per_view_shape), (
            "please provide ori image shape of each view"
            "to normalize homography matrix."
        )
        for sub_dir, cur_view_shape in zip(camera_view_names, per_view_shape):
            if self.calib_path is not None:
                lidar_param_file = os.path.join(self.calib_path, "log_trans")
                camera_param_file = os.path.join(
                    self.calib_path, sub_dir + ".yaml"
                )
                calib_param_file = os.path.join(
                    self.calib_path, "calibration.json"
                )
                attribute_param_file = os.path.join(
                    self.calib_path, "attribute.json"
                )
                (
                    T_vcs2cam,
                    K,
                    d_coef,
                ) = self._get_calib_parameters(
                    sub_dir,
                    lidar_param_file,
                    camera_param_file,
                    calib_param_file,
                    attribute_param_file,
                    frames[0]['pack_dir'].split("/")[0],
                )
            else:
                assert sub_dir in self.calib_param
                K = self.calib_param[sub_dir]["K"]
                d_coef = self.calib_param[sub_dir]["d_coef"]
                T_vcs2cam = self.calib_param[sub_dir]["T_vcs2cam"]

            T_vcs2cams[sub_dir] = T_vcs2cam[np.newaxis, ...].astype("float64")
            intrinsics[sub_dir] = K[np.newaxis, ...].astype("float64")
            if isinstance(d_coef, np.ndarray):
                # NOTE: here is a tricky implement for dostort_coeff paramter
                # the dostort_coeff in horizon calib is 4 or 8 params.
                # for batch collate and calculate, we pad 4 -> 8, in actually
                # calculate the pad `0` will not affect the calculation.
                assert d_coef.shape[0] in (4, 8)
                if d_coef.shape[0] == 4:
                    pad_d_coef = np.zeros((4,))
                    d_coef = np.concatenate((d_coef, pad_d_coef))
            distort_coeffs[sub_dir] = d_coef.astype("float64")
            img_shape[sub_dir] = np.array(list(cur_view_shape)).astype("float64")

        # all meta info are double data_type
        meta_info = {
            "extrinsic": T_vcs2cams,  # pose mat of the vcs -> camera
            "intrinsic": intrinsics,  # camera intrisics
            "distCoeffs": distort_coeffs,  # camera distort coeffs
            "img_shape": img_shape,  # original input image_size
        }

        meta_info['ego_id'] = self.encode_meta_info(meta_info)

        return meta_info

    def encode_meta_info(self, meta_info):
        def hash_data(data):
            if isinstance(data, dict):
                sorted_data = {k: hash_data(v) for k, v in sorted(data.items())}
                data_str = repr(sorted_data)
            else:
                data_str = repr(data)
            return hashlib.md5(data_str.encode()).hexdigest()

        data = copy.deepcopy(meta_info)
        data_hash = hash_data(data)
        return str(uuid.UUID(data_hash))
