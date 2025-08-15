import os
import copy
import glob
import logging
from math import pi
from typing import List, Optional
from shapely.geometry import Point, LineString
from shapely.ops import nearest_points, substring
import hashlib
import uuid
import cv2
import numpy as np
from PIL import Image
from task.base.util.head_util import vcs_to_img
from scipy.spatial.transform import Rotation as R
import torch.utils.data as data
from torchvision.transforms import Compose
from dataset.transform.builder import build_transform
from dataset.util.calibration import get_ego_pose, get_calib_param
from collections import defaultdict
from util.radar_util import MAX_RADAR_GT_OBJS, RADAR_ATTR_LEN, get_radar_objs
from task.map.preprocessor.map_preprocess_prior import MAX_MAP_PRIOR_OBJS, MapPreprocessPrior
from google.protobuf.json_format import MessageToDict
import bisect
from infra.pack_infer.dataset.pack_reader import RadarReader, MapReader, extrapolate_quaternion, interpolate_quaternion
from task.planning.preprocessor.planning_preprocessor import (
    get_points_by_roi_3,
    resampling
)
try:
    from tat._video import AVLogLevel, av_log_set_level
    from tat.matrix.msg.reader import MSGReader, TopicChannel
    from tat.matrix.pack_sdk import PackFileReader

    av_log_set_level(AVLogLevel.FATAL)
except ImportError:
    MSGReader = None
    TopicChannel = None
    PackFileReader = None

try:
    from tat._core import ColorRange, PixFormat
    from tat.video.image import convert_image

    PIXFORMAT = {
        "bgr": PixFormat.BGR,
        "rgb": PixFormat.BGR,  # Convert to RGB later.
        "nv12": PixFormat.NV12,
        "yu12": PixFormat.YU12,
        "yuv444p": PixFormat.YUV444P,
    }
    COLORRANGE = {
        "full": ColorRange.FULL,
        "limited": ColorRange.LIMITED,
    }
except ImportError:
    convert_image = None

from infra.pack_infer.dataset.util.virtual_camera import FisheyeCamera, PinholeCamera
from infra.pack_infer.dataset.pack_reader import RadarReader, MapReader

__all__ = ["PackDataset"]

logger = logging.getLogger(__name__)

PACK_CAMERA_PARAM_KEYS = [
    "camera_x",
    "camera_y",
    "camera_z",
    "pitch",
    "roll",
    "yaw",
    "center_u",
    "center_v",
    "distort",
    "focal_u",
    "focal_v",
    "type",
    "fov",
    "version",
    "vcs",
    "image_height",
    "image_width",
]

view_dicts = {
    0: "camera_front_right",
    1: "camera_rear_right",
    2: "camera_front_left",
    3: "camera_rear_left",
    4: "camera_rear",
    5: "camera_front",
    6: "fisheye_rear",
    7: "fisheye_front",
    8: "fisheye_left",
    9: "fisheye_right",
    10: "camera_front_30fov",
    13: "camera_rear_wide",
    198: 'odo',
}

navi_topic = {
    "new": "/ndm/road_nav_v4",
    "old": "/ndm/road_nav",
}
current_navi_topic = navi_topic["old"]

def encode_meta_info(meta_info):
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


class PackDataset(data.Dataset):
    """Dataset which gets img data from the packs.

    Args:
        pack_path: Pack path that contain multi views. Like
        "/bucket/auto_data/xxx/ADAS_xxx_$Index.pack", use $Index instead index.
        camera_view_names: Sub directory name of each view.
        start_idx: Index expected to start.
        virtual_camera_cfg: virtual camera config dict, eg:
            {
                "camera_front_30fov": {
                    "src_camera_name": "camera_front",
                    "focal_stride": 4,
                    "src_image_padding": (0, 0, 0, 0),
                }
            }
        pix_format: The pixel format, support "None", "bgr",
        "rgb"(convert to rgb by cv2), "nv12", "yu12", "yuv444p".
        color_range: The color range, support "full" and "limited".
        expect_length: Length of data expected to obtain.
        expect_timestamp: Select a timestamp of data expected to obtain.
        transform: List of transform.
        topic: Topic of timeline.
        to_buf: Whether convert img to buf.
        with_cam: Whether add cam to dataset.
        crop_roi: Whether add crop_roi to dataset.
        return_odometry: Whether add odometry (the vcs2global info) to dataset,
            the format of odometry is [x, y, yaw]. To ensure consistency with
            software implementation, the odo is calculated by interpolating
            the latest odometry info.
        interpolated_odometry: Whether interpolated odometry. If True, the
            odometry will be interpolated according the speed and yaw rate.
        return_pack_start_flag: Whether add pack start flag to dataset.
        return_pack_path: Whether add pack path to dataset.

    """

    def __init__(
            self,
            pack_path: str,
            input_size: dict,
            temporal_length: int = 1,
            start_idx: int = 0,
            virtual_camera_cfg=None,
            pix_format: str = None,
            color_range: str = "full",
            expect_length: int = None,
            expect_timestamp: List[int] = None,
            transform: Optional[List] = None,
            topic: tuple = ("image", 0),
            to_buf: bool = False,
            with_cam: bool = False,
            crop_roi: bool = False,
            interpolated_odometry: bool = False,
            return_pack_start_flag: bool = False,
            return_pack_path: bool = False,
            task_name_list: Optional[List] = None,
            with_radar_prior: bool = False,
            with_map_prior: bool = False,
            config: dict = None,
    ):
        super(PackDataset, self).__init__()
        self.pack_path = pack_path
        self.views = list(input_size.keys())
        self.input_size = input_size
        self.virtual_camera_cfg = virtual_camera_cfg
        if virtual_camera_cfg is not None:
            self.src_cam_name = [virtual_camera_cfg[i]["src_camera_name"] for i in virtual_camera_cfg]
            self.dst_cam_name = list(virtual_camera_cfg.keys())
        self.start_idx = start_idx
        self.pix_format = pix_format
        self.color_range = color_range
        self.expect_length = expect_length
        self.expect_timestamp = expect_timestamp
        self.transforms = Compose([build_transform(config) for config in transform.values()])
        self.topic = topic
        self.to_buf = to_buf
        self.frame_ts = None
        self._client = None
        self.with_cam = with_cam
        self.camera_calib_key = "camera_calib"
        self.crop_roi = crop_roi
        self.interpolated_odometry = interpolated_odometry
        self.return_pack_start_flag = return_pack_start_flag
        self.return_pack_path = return_pack_path
        self.task_name_list = task_name_list
        self.temporal_length = temporal_length
        self.use_navi_resample = True

        # hard code camera pack idxs
        self.camera_pack_idxs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13]
        odo_pack_path = glob.glob(
            self.pack_path.replace("$Index", "*").replace(
                "/ADAS_", "/ODOFRAME_"
            )
        )
        if odo_pack_path != []:
            self.odo_topic = '/ndm/odometry_2d'
        else:
            self.odo_topic = 'odometry'

        self.with_radar_prior = with_radar_prior
        self.with_map_prior = with_map_prior

        if self.with_map_prior:
            grid_conf = config['Global']['grid_conf']
            self.left, self.right = grid_conf['ybound'][1], grid_conf['ybound'][0]
            self.back, self.front = grid_conf['xbound'][0], grid_conf['xbound'][1]
            map_config = config['Task']['map']
            self.map_category_dict = map_config['category_dict']
            self.num_pts_per_polyline = map_config['head']['num_pts_per_polyline']
            self.max_map_prior_type_num = map_config['head']['max_prior_type_num']
            self.map_prior_dim = map_config['head']['map_prior_dim']
            self.map_prior_category_name_to_id = {}
            for key, value in map_config['category_dict'].items():
                for v in value:
                    self.map_prior_category_name_to_id[v] = key

            self.map_prior_type_name_to_id = defaultdict(dict)
            for attr, attr_config in map_config['attribute'].items():
                if attr.endswith('Type') and 'extra_attr_category_dict' in attr_config:
                    for_category_id = attr_config['for_category_id']
                    for key, value in attr_config['extra_attr_category_dict'].items():
                        for v in value:
                            self.map_prior_type_name_to_id[for_category_id][v] = key
            self.preprocess_map_prior_pipeline = MapPreprocessPrior(self.map_category_dict,
                                                                    point_level_attribute_dict=self.map_prior_type_name_to_id,
                                                                    num_pts_per_polyline=self.num_pts_per_polyline,
                                                                    front=self.front, back=self.back,
                                                                    left=self.left, right=self.right)

        assert (
                "$Index" in self.pack_path
        ), "Please replace pack index with $Index."
        assert self.start_idx >= 0

        if convert_image is None and self.pix_format is not None:
            # `pix_format` must be None when tat version lower than 0.2.1
            raise ImportError(
                "Unable to import convert_image from tat,"
                "please make sure the version horizon-tat>=0.2.1"
            )
        if convert_image is not None and self.pix_format is None:
            logger.warning(
                "`pix_format` is None, pack will return ImageFrame object"
            )

        (
            self.img_reader,
            self.param_reader,
            self.roi_reader,
            self.odo_reader,
            self.radar_reader,
            self.map_reader,
            self.navi_reader
        ) = self._get_reader()
        self.camera_params = self._get_camera_params()
        self.timelines, self.pack_frame_ids = self._build_timelines()
        self.pack_start_index, self.pack_end_index = self._get_pack_index()
        self.cameras_inst = self._get_cameras_inst()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("img_reader")
        state.pop("param_reader")
        state.pop("odo_reader")
        state.pop("camera_params")
        state.pop("pack_start_index")
        state.pop("pack_end_index")
        state.pop("roi_reader")
        state.pop("radar_reader")
        state.pop("map_reader")
        return state

    def __setstate__(self, state):
        self.__dict__ = state.copy()
        (
            self.img_reader,
            self.param_reader,
            self.roi_reader,
            self.odo_reader,
            self.radar_reader,
            self.map_reader
        ) = self._get_reader()
        self.camera_params = self._get_camera_params()
        self.pack_start_index, self.pack_end_index = self._get_pack_index()

    def _get_cameras_inst(self):
        cameras_inst = {}
        if isinstance(self.camera_params, dict):
            for view in self.camera_params:
                if "fisheye" not in view:
                    cameras_inst[view] = PinholeCamera.init_cam_param_by_dict(
                        self.camera_params[view]
                    )
                else:
                    self.camera_params[view]["distort"] = self.camera_params[
                                                              view
                                                          ]["distort"][:4]
                    cameras_inst[view] = FisheyeCamera.init_cam_param_by_dict(
                        self.camera_params[view]
                    )
        return cameras_inst

    def _get_pack_index(self):
        """Set start idx and end idx to sync frame in pack."""

        if not self.expect_timestamp:
            start_ts, end_ts = [], []
            for view in self.views:
                start_ts.append(self.timelines[view][0])
                end_ts.append(self.timelines[view][-1])

            start_ts, end_ts = max(start_ts), min(end_ts)
            ref_timeline = self.timelines[self.views[0]]
            ref_pack_frame_ids = self.pack_frame_ids[self.views[0]]
            start_index, _ = self.find_nearest_ts(
                start_ts, ref_timeline, ref_pack_frame_ids
            )
            end_index, _ = self.find_nearest_ts(
                end_ts, ref_timeline, ref_pack_frame_ids
            )
        else:
            start_ts = min(self.expect_timestamp)
            end_ts = max(self.expect_timestamp)
            start_index, end_index = 0, len(self.expect_timestamp) - 1
        assert end_index >= start_index
        return start_index, end_index

    def _get_reader(self):
        """Get the reader of each pack and cach it."""

        img_reader, param_reader, roi_reader = {}, {}, {}
        glob_pack_path = glob.glob(self.pack_path.replace("$Index", "*"))
        for pack_path in glob_pack_path:
            pack_idx = pack_path.split('_')[-1].split('.')[0]
            try:
                pack_idx = int(pack_idx)
            except:
                logging.warning(f"invalid pack path {pack_path}")
                continue
            else:
                if pack_idx not in self.camera_pack_idxs:
                    logging.warning(f"remove non camera pack {pack_path}")
                    continue
            try:
                cam_reader = MSGReader(
                    handle=PackFileReader(pack_path),
                    topic_channel=[
                        TopicChannel("camera_default", 0),
                    ],
                    decode_data=True,
                )
            except:
                logging.warning(f"invalid pack path {pack_path}")
                continue
            if not cam_reader.Read()["camera_default"]:
                logging.warning(f"The camera param of {pack_path} is None")
                continue
            proto = cam_reader.Read()["camera_default"][0].proto[0]
            fov, proto_type, yaw = (
                proto.fov,
                proto.type,
                proto.vcs.rotation[-1],
            )
            yaw %= 2 * pi
            if yaw < 0:
                yaw += 2 * pi

            view = view_dicts[pack_idx]
            if self.virtual_camera_cfg is not None and view in self.src_cam_name:
                src_id = self.src_cam_name.index(view)
                src_camera_name = view
                dst_camera_name = self.dst_cam_name[src_id]
                view = dst_camera_name
                param_reader[view] = cam_reader
                img_reader[view] = MSGReader(
                    handle=PackFileReader(pack_path),
                    topic_channel=[
                        TopicChannel("image", 0),
                    ],
                    decode_data=True,
                )
                roi_reader[view] = MSGReader(
                    handle=PackFileReader(pack_path),
                    topic_channel=[
                        TopicChannel("crop_roi", 0),
                    ],
                    decode_data=True,
                )
            else:
                dst_camera_name = None
            if dst_camera_name is not None:
                view = src_camera_name
            param_reader[view] = cam_reader
            img_reader[view] = MSGReader(
                handle=PackFileReader(pack_path),
                topic_channel=[
                    TopicChannel("image", 0),
                ],
                decode_data=True,
            )
            roi_reader[view] = MSGReader(
                handle=PackFileReader(pack_path),
                topic_channel=[
                    TopicChannel("crop_roi", 0),
                ],
                decode_data=True,
            )

            # load odometry message, saved in camera front pack
            if view == "camera_front":
                camera_front_pack_path = pack_path

        for view in self.views:
            assert (
                    view in img_reader
            ), f"Not found {view} pack, please check pack is fully prepared."

        # load odometry message, default saved in camera front pack, if
        # there is a "ODO" pack in the folder, use it instead.
        odo_pack_path = glob.glob(
            self.pack_path.replace("$Index", "*").replace(
                "/ADAS_", "/ODOFRAME_"
            )
        )

        if odo_pack_path == []:
            odo_pack_path = glob.glob(
                self.pack_path.replace("$Index", "*").replace(
                    "/ADAS_", "/ODO#_"
                )
            )

        if len(odo_pack_path) == 0:
            odo_pack_path = camera_front_pack_path
            logging.warning(
                "ODO pack not found, use the odometry in front pack,"
                + "which may be inconsistant with the odometry "
                + "applied in the software."
            )
        else:
            assert (
                    len(odo_pack_path) == 1
            ), "There should be only one ODO pack in the folder."
            odo_pack_path = odo_pack_path[0]

        odo_reader = MSGReader(
            handle=PackFileReader(odo_pack_path),
            topic_channel=[
                TopicChannel(self.odo_topic, 0),
            ],
            decode_data=True,
        )

        if self.with_radar_prior:
            # load radar message
            radar_pack_path = glob.glob(
                self.pack_path.replace("$Index", "*").replace(
                    "/ADAS_", "/RadarF#_"
                )
            )
            assert len(radar_pack_path) == 1, "There should be only one Radar pack in the folder."
            radar_pack_path = radar_pack_path[0]
            radar_reader = RadarReader(radar_pack_path)
        else:
            radar_reader = None

        if self.with_map_prior:
            # load map message
            ndmmap_pack_path = glob.glob(
                self.pack_path.replace("$Index", "*").replace(
                    "/ADAS_", "/NDMMAP_"
                )
            )
            ndmloc_pack_path = glob.glob(
                self.pack_path.replace("$Index", "*").replace(
                    "/ADAS_", "/NDMLOC_"
                )
            )
            if len(ndmmap_pack_path) == 0 or len(ndmloc_pack_path) == 0:
                map_reader = None
                logging.warning("No map prior.")
            else:
                assert len(ndmmap_pack_path) == 1 and len(
                    ndmloc_pack_path) == 1, "There should be only one Map pack in the folder."
                ndmmap_pack_path = ndmmap_pack_path[0]
                ndmloc_pack_path = ndmloc_pack_path[0]
                map_reader = MapReader(ndmmap_pack_path, ndmloc_pack_path)
        else:
            map_reader = None

        ndm_pack_path = glob.glob(
            self.pack_path.replace("$Index", "220").replace(
                "/ADAS_", "/NDMMAP_"
            )
        )

        if len(ndm_pack_path) == 0:
            navi_reader = None
            logging.warning(
                "NDMNAVI pack {} not found!".format(ndm_pack_path)
            )
        else:
            ndm_pack_path = ndm_pack_path[0]
            navi_reader  = MSGReader(PackFileReader(ndm_pack_path), [TopicChannel(current_navi_topic, 0)])


        return img_reader, param_reader, roi_reader, odo_reader, radar_reader, map_reader, navi_reader

    def _build_timelines(self):
        """Build timeline for reader."""
        self.timelines, self.pack_frame_ids = {}, {}

        def get_reader_timelines_and_pack_frame_ids(reader, topic_name):
            reader.pack_reader.SeekByIndex(0)
            pack_frame_ids = []
            timelines = []
            while True:
                pack_frame_idx = reader.pack_reader.TellIndex()
                try:
                    frame = reader.pack_reader.Read(need_data=False)
                    if not frame.valid:
                        break
                except RuntimeError as err:
                    logging.warning(
                        "Error while reading {} pack. ".format(view)
                        + "Error {}.".format(err)
                    )
                    break
                # if with_map_prior and topic_name in frame.topics.keys():
                if topic_name in frame.topics.keys():
                    ts = int(frame.timestamp)
                    timelines.append(ts)
                    pack_frame_ids.append(pack_frame_idx)
            return np.array(timelines, dtype=np.int64), pack_frame_ids

        for view in self.views:
            reader = self.img_reader[view]
            (
                timelines,
                pack_frame_ids,
            ) = get_reader_timelines_and_pack_frame_ids(reader, 'image')
            self.timelines[view] = timelines
            self.pack_frame_ids[view] = pack_frame_ids

        (
            odo_timeline,
            odo_pack_frame_ids,
        ) = get_reader_timelines_and_pack_frame_ids(self.odo_reader, self.odo_topic)
        self.timelines["odo"] = odo_timeline
        self.pack_frame_ids["odo"] = odo_pack_frame_ids

        if self.with_radar_prior:
            (
                radar_timeline,
                radar_pack_frame_ids,
            ) = get_reader_timelines_and_pack_frame_ids(self.radar_reader.reader, '/sensors/radar_f')  # todo
            self.timelines["radar"] = radar_timeline
            self.pack_frame_ids["radar"] = radar_pack_frame_ids

        if self.with_map_prior:
            if self.map_reader is None:
                ndmmap_timeline, ndmmap_pack_frame_ids, ndmloc_timeline, ndmloc_pack_frame_ids = [], [], [], []
            else:
                (
                    ndmmap_timeline,
                    ndmmap_pack_frame_ids,
                ) = get_reader_timelines_and_pack_frame_ids(self.map_reader.ndmmap_reader, '/ndm/ehr_map')
                (
                    ndmloc_timeline,
                    ndmloc_pack_frame_ids,
                ) = get_reader_timelines_and_pack_frame_ids(self.map_reader.ndmloc_reader, '/ndm/location')  # todo
            self.timelines["ndmmap"] = ndmmap_timeline
            self.pack_frame_ids["ndmmap"] = ndmmap_pack_frame_ids
            self.timelines["ndmloc"] = ndmloc_timeline
            self.pack_frame_ids["ndmloc"] = ndmloc_pack_frame_ids

        if self.navi_reader is not None:
            (
                navi_timeline,
                navi_pack_frame_ids,
            ) = get_reader_timelines_and_pack_frame_ids(self.navi_reader, current_navi_topic)
            self.timelines["navi"] = navi_timeline
            self.pack_frame_ids['navi'] = navi_pack_frame_ids
        return self.timelines, self.pack_frame_ids

    def _get_camera_params(self):
        camera_params = {}
        for view in self.views:
            if self.virtual_camera_cfg is not None and view in self.virtual_camera_cfg:
                src_camera_name = self.virtual_camera_cfg[view]["src_camera_name"]
                focal_stride = self.virtual_camera_cfg[view]["focal_stride"]
                dst_camera_name = view
                view = src_camera_name
            else:
                dst_camera_name = None
                focal_stride = None
            reader = self.param_reader[view]
            if dst_camera_name is not None:
                view = dst_camera_name
            camera_params[view] = self._extract_camera_params(reader)
            if focal_stride is not None:
                camera_params[view]["focal_u"] *= focal_stride
                camera_params[view]["focal_v"] *= focal_stride
        return camera_params

    def _extract_camera_params(self, reader):
        """Extract camera params from pack."""

        msgs = reader.Read()
        data = {}
        camera = msgs["camera_default"][0]

        # convert data type
        for key in PACK_CAMERA_PARAM_KEYS:
            value = getattr(camera.proto[0], key)
            if key == "distort":
                value = list(value.param)
                if len(value) != 8:  # fisheye
                    # For fisheye cam, calib distort has 4 params,
                    # corr. to the 4 inputs of cv2.fisheye.distortPoints.
                    # While for pinhole cam, calib distort has 8 params,
                    # corr. to the 8 inputs of cv2.projectPoints.
                    # Complete fisheye distort to 8 params for 10v batch
                    value += [0.0] * (8 - len(value))
            if key == "vcs":
                vcs_value = copy.deepcopy(value)
                value = {}
                for key_ in ["rotation", "translation"]:
                    value[key_] = list(getattr(vcs_value, key_))
            data[key] = value

        return data

    def find_nearest_ts(self, timestamp, timeline, pack_frame_ids):
        ts = int(timestamp)
        idx = np.argmin(np.abs(ts - timeline))
        return pack_frame_ids[idx], timeline[idx]

    def find_nearest_dual_ts(self, timestamp, timeline, pack_frame_ids):
        ts = int(timestamp)
        if timestamp in timeline:
            idx = np.where(timeline == ts)[0][0]
            return pack_frame_ids[idx], timeline[idx]
        timeline = np.sort(timeline)
        left_idx = bisect.bisect_left(timeline, ts)
        if left_idx > 1:
            return pack_frame_ids[left_idx - 2], timeline[left_idx - 2], pack_frame_ids[left_idx - 1], timeline[
                left_idx - 1]
        return None

    def odometry_interpolation(
            self, nearest_timestamp, target_timestamp, odo_msg
    ):
        # Interpolate odometry according speed, yaw rate and target timestamp.
        # x = odo_msg.proto[0].x
        # y = odo_msg.proto[0].y
        x = odo_msg.proto[0].odom.position.x  # odo_msg.proto[0].x,
        y = odo_msg.proto[0].odom.position.y
        yaw = odo_msg.proto[0].odom.rpy.z
        speed = odo_msg.proto[0].odom.linear_velocity
        yaw_rate = odo_msg.proto[0].odom.angular_velocity.z
        delta_time = (target_timestamp - nearest_timestamp) / 1000.0
        x = x + np.cos(yaw) * speed * delta_time
        y = y + np.sin(yaw) * speed * delta_time
        yaw = yaw + yaw_rate * delta_time
        return np.array([x, y, 0, 0, 0, yaw])

    def _get_aligned_navigation_info(self, current_timestamp, current_odo_info, use_navi_resample):
        """Get navigation information aligned to current timestamp.

        Args:
            current_timestamp: Current frame timestamp
            current_odo_info: Current odometry information

        Returns:
            ndarray: Processed navigation waypoints in current vehicle coordinate system
        """
        if self.navi_reader is None:
            return None

        # Find nearest navigation message
        navi_timeline = self.timelines["navi"]
        navi_frame_ids = self.pack_frame_ids["navi"]
        navi_frame_id, navi_timestamp = self.find_nearest_ts(
            current_timestamp, navi_timeline, navi_frame_ids
        )

        # Read navigation message
        self.navi_reader.SeekByIndex(navi_frame_id)
        navi_msgs = self.navi_reader.Read()

        # Get odometry at navigation timestamp for coordinate transformation
        odo_timeline = self.timelines["odo"]
        odo_frame_ids = self.pack_frame_ids["odo"]
        odo_frame_id, odo_timestamp = self.find_nearest_ts(
            navi_timestamp, odo_timeline, odo_frame_ids
        )

        # Get vehicle pose at navigation timestamp
        self.odo_reader.SeekByIndex(odo_frame_id)
        navi_time_odo = self.odo_reader.Read()["/ndm/odometry_2d"][0]
        navi_time_odo_info = self.odometry_interpolation(
            odo_timestamp, navi_timestamp, navi_time_odo
        )
        navi_time_pose = get_ego_pose(navi_time_odo_info)

        # Calculate transformation from navigation time to current time
        current_pose = get_ego_pose(current_odo_info)
        navi_to_current = np.linalg.inv(current_pose) @ navi_time_pose

        # Transform navigation waypoints to current coordinate system
        if use_navi_resample:
            return get_navi_line_resampling(navi_msgs, navi_to_current)
        else:
            return get_navi_line(navi_msgs, navi_to_current)

    def __getitem__(self, idx):
        """Get images from all views at one timestamp."""
        count = 0
        clip_data_dict = defaultdict(list)
        for index in range(idx * self.temporal_length, (idx + 1) * self.temporal_length):
            index = index * 3
            if index > self.pack_end_index:
                break
            if self.expect_timestamp is None:
                index += self.start_idx + self.pack_start_index
            else:
                self.frame_ts = self.expect_timestamp[index]

            images = []
            img_bufs = []
            image_name_list = []
            crop_roi = []
            synchronized = True
            for view in self.views:
                reader = self.img_reader[view]
                view_timeline = self.timelines[view]
                sub_roi_reader = self.roi_reader[view]
                if not self.frame_ts:
                    self.frame_ts = view_timeline[index]
                view_pack_frame_ids = self.pack_frame_ids[view]
                target_frame_id, nearest_ts = self.find_nearest_ts(
                    self.frame_ts, view_timeline, view_pack_frame_ids
                )
                if abs(self.frame_ts - nearest_ts) > 30:
                    synchronized = False
                    break

                reader.SeekByIndex(target_frame_id)
                msgs = reader.Read()
                img_msg = msgs["image"][0]

                if self.crop_roi is not None:
                    sub_roi_reader.SeekByIndex(target_frame_id)
                    roi_msgs = sub_roi_reader.Read()
                    if roi_msgs.get("crop_roi", None) is not None:
                        roi = roi_msgs["crop_roi"][0].proto[0].roi
                        crop_roi += [
                            (
                                int(roi.left),
                                int(roi.top),
                                int(roi.right),
                                int(roi.bottom),
                            )
                        ]
                    else:
                        crop_roi += [None]
                if self.pix_format is not None:
                    image = convert_image(
                        img_msg.data[0],
                        PIXFORMAT[self.pix_format],
                        COLORRANGE[self.color_range],
                    ).numpy()
                else:
                    image = img_msg.data[0]

                if self.pix_format == "rgb":
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB, image)
                if self.to_buf:
                    img_buf = cv2.imencode(".jpg", image)[1].tobytes()
                    img_bufs.append(img_buf)

                images.append(image)
                image_name_list.append(str(img_msg.frame.timestamp) + ".jpg")

            if synchronized:
                count += 1
                data_dict = {}
                data_dict["timestamp"] = np.array([self.frame_ts])
                data_dict["camera_list"] = self.views
                if self.with_cam:
                    data_dict["meta_info"] = {}
                    data_dict["meta_info"]["src_cam"] = copy.deepcopy(
                        self.cameras_inst
                    )
                    data_dict["meta_info"]["dst_cam"] = copy.deepcopy(
                        self.cameras_inst
                    )

                if self.to_buf:
                    data_dict["ori_img"] = (
                        images[0] if len(self.views) == 1 else images
                    )
                    data_dict["img_name"] = (
                        image_name_list[0] if len(self.views) == 1 else image_name_list
                    )
                    data_dict["layout"] = "hwc"
                    data_dict["img_shape"] = image.shape
                    data_dict["img_id"] = index
                    data_dict["img_buf"] = (
                        img_bufs[0] if len(self.views) == 1 else img_bufs
                    )
                else:
                    data_dict["img"] = images[0] if len(self.views) == 1 else images

                if len(self.views) == 1:
                    data_dict[self.camera_calib_key] = self.camera_params[
                        self.views[0]
                    ]
                else:
                    data_dict[self.camera_calib_key] = []
                    for view in self.views:
                        data_dict[self.camera_calib_key].append(
                            self.camera_params[view]
                        )
                if self.crop_roi:
                    if len(self.views) == 1:
                        if crop_roi[0] is not None:
                            data_dict["crop_roi"] = crop_roi[0]
                    else:
                        data_dict["crop_roi"] = []
                        for idx in range(len(self.views)):
                            if crop_roi[idx] is not None:
                                data_dict["crop_roi"] = crop_roi[idx]

                # load odo info
                odo_timeline = self.timelines["odo"]
                odo_pack_frame_ids = self.pack_frame_ids["odo"]
                # search the index of neastest timestamp and
                # calculate the odo info.
                target_frame_id, nearest_timestamp = self.find_nearest_ts(
                    self.frame_ts, odo_timeline, odo_pack_frame_ids
                )
                self.odo_reader.SeekByIndex(target_frame_id)
                odo_msgs = self.odo_reader.Read()
                odo_msg = odo_msgs[self.odo_topic][0]
                if self.interpolated_odometry:
                    odo_info = self.odometry_interpolation(
                        nearest_timestamp, self.frame_ts, odo_msg
                    )
                else:
                    if self.odo_topic == '/ndm/odometry_2d':
                        odo_info = np.array(
                            [
                                odo_msg.proto[0].odom.position.x,  # odo_msg.proto[0].x,
                                odo_msg.proto[0].odom.position.y,
                                odo_msg.proto[0].odom.position.z,
                                odo_msg.proto[0].odom.rpy.x,  # odo_msg.proto[0].roll,
                                odo_msg.proto[0].odom.rpy.y,  # odo_msg.proto[0].pitch,
                                odo_msg.proto[0].odom.rpy.z,
                            ]
                        )
                    else:
                        odo_info = np.array(
                            [
                                odo_msg.proto[0].x,
                                odo_msg.proto[0].y,
                                odo_msg.proto[0].z,
                                odo_msg.proto[0].roll,
                                odo_msg.proto[0].pitch,
                                odo_msg.proto[0].yaw,
                            ]
                        )
                data_dict["odo_info"] = odo_info
                data_dict["odo"] = {
                    'speed': odo_msg.proto[0].odom.linear_velocity,
                    'ax': odo_msg.proto[0].odom.acceleration.x,
                    'ay': odo_msg.proto[0].odom.acceleration.y
                }
                # load navi
                if self.navi_reader is not None:
                    data_dict["navi_info"] = self._get_aligned_navigation_info(
                        self.frame_ts,
                        odo_info,
                        use_navi_resample=False
                    )
                    data_dict["navi_info_resample"] = self._get_aligned_navigation_info(
                        self.frame_ts,
                        odo_info,
                        use_navi_resample=True
                    )

                # load radar info
                if self.with_radar_prior:
                    radar_timeline = self.timelines["radar"]
                    radar_pack_frame_ids = self.pack_frame_ids["radar"]
                    # search the index of neastest timestamp and
                    # calculate the radar info.
                    target_frame_id, nearest_timestamp = self.find_nearest_ts(
                        self.frame_ts, radar_timeline, radar_pack_frame_ids
                    )
                    radar_msg = self.radar_reader.read_index(target_frame_id)
                    tracks = self.radar_reader.parse(radar_msg)
                    radar_info = {'radar_f': {'tracks': tracks}}
                else:
                    radar_info = {'radar_f': {'tracks': []}}
                data_dict["radar"] = radar_info

                if self.with_map_prior:
                    map_objs = []
                    if self.map_reader is not None:
                        ndmloc_timeline = self.timelines["ndmloc"]
                        ndmloc_pack_frame_ids = self.pack_frame_ids["ndmloc"]
                        # # search the index of neastest timestamp and
                        # # calculate the odo info.
                        ndmloc_dual_ts = self.find_nearest_dual_ts(
                            self.frame_ts, ndmloc_timeline, ndmloc_pack_frame_ids
                        )
                        pose = None
                        if ndmloc_dual_ts is not None:
                            if len(ndmloc_dual_ts) == 2:
                                ndmloc_msg = self.map_reader.read_ndmloc_index(ndmloc_dual_ts[0])
                                ndmloc, state = self.map_reader.parse_ndmloc(ndmloc_msg)
                                if state == 100:
                                    pose = defaultdict(dict)
                                    pose['position']['x'] = ndmloc['position']['x']
                                    pose['position']['y'] = ndmloc['position']['y']
                                    pose['position']['z'] = ndmloc['position']['z']
                                    quat = [ndmloc['quaternion']['x'], ndmloc['quaternion']['y'],
                                            ndmloc['quaternion']['z'], ndmloc['quaternion']['w']]
                                    r = R.from_quat(quat)
                                    roll, pitch, yaw = r.as_euler('xyz', degrees=False)
                                    # Assign the interpolated quaternion components to location_frame
                                    pose['euler_angles']['roll'] = roll
                                    pose['euler_angles']['pitch'] = pitch
                                    pose['euler_angles']['yaw'] = yaw
                            elif abs(ndmloc_dual_ts[1] - self.frame_ts) < 200:
                                ndmloc_target_frame_id_1, ndmloc_nearest_timestamp_1, ndmloc_target_frame_id_2, ndmloc_nearest_timestamp_2 = ndmloc_dual_ts
                                ndmloc_msg_1 = self.map_reader.read_ndmloc_index(ndmloc_target_frame_id_1)
                                ndmloc_1, state_1 = self.map_reader.parse_ndmloc(ndmloc_msg_1)
                                ndmloc_msg_2 = self.map_reader.read_ndmloc_index(ndmloc_target_frame_id_2)
                                ndmloc_2, state_2 = self.map_reader.parse_ndmloc(ndmloc_msg_2)
                                if state_1 == 100 and state_2 == 100:
                                    dt = ndmloc_nearest_timestamp_2 - ndmloc_nearest_timestamp_1
                                    t = (self.frame_ts - ndmloc_nearest_timestamp_1) / dt
                                    pose = defaultdict(dict)
                                    pose['position']['x'] = ndmloc_1['position']['x'] * (1.0 - t) + \
                                                            ndmloc_2['position']['x'] * t
                                    pose['position']['y'] = ndmloc_1['position']['y'] * (1.0 - t) + \
                                                            ndmloc_2['position']['y'] * t
                                    pose['position']['z'] = ndmloc_1['position']['z'] * (1.0 - t) + \
                                                            ndmloc_2['position']['z'] * t
                                    # Prepare the quaternions in the format [x, y, z, w]
                                    q1_quat = [ndmloc_1['quaternion']['x'], ndmloc_1['quaternion']['y'],
                                               ndmloc_1['quaternion']['z'], ndmloc_1['quaternion']['w']]
                                    q2_quat = [ndmloc_2['quaternion']['x'], ndmloc_2['quaternion']['y'],
                                               ndmloc_2['quaternion']['z'], ndmloc_2['quaternion']['w']]
                                    if 0 <= t <= 1:
                                        quat = interpolate_quaternion(q1_quat, q2_quat, t)
                                    else:
                                        quat = extrapolate_quaternion(q1_quat, q2_quat, t)
                                    r = R.from_quat(quat)
                                    roll, pitch, yaw = r.as_euler('xyz', degrees=False)
                                    # Assign the interpolated quaternion components to location_frame
                                    pose['euler_angles']['roll'] = roll
                                    pose['euler_angles']['pitch'] = pitch
                                    pose['euler_angles']['yaw'] = yaw

                        if pose is not None:
                            ndmmap_timeline = self.timelines["ndmmap"]
                            ndmmap_pack_frame_ids = self.pack_frame_ids["ndmmap"]
                            target_frame_id, nearest_timestamp = self.find_nearest_ts(
                                self.frame_ts, ndmmap_timeline, ndmmap_pack_frame_ids
                            )
                            if abs(self.frame_ts - nearest_timestamp) < 1100:
                                ndmmap_msg = self.map_reader.read_ndmmap_index(target_frame_id)
                                map_objs = self.map_reader.parse_ndmmap(ndmmap_msg, pose)
                                # print('*' * 100)
                                # print(self.frame_ts)
                                # print(f"map_objs: {map_objs}")
                                # roi = [self.left, self.front, self.right, self.back]
                                # resoltion = 0.1
                                # h = int((roi[1] - roi[3]) / resoltion)
                                # w = int((roi[0] - roi[2]) / resoltion)
                                # canvas = np.zeros((h, w, 3), dtype=np.uint8)
                                # categories = set()
                                # for objs in map_objs:
                                #     categories.add(objs['category'])
                                #     pts = objs['pts']
                                #     pts = np.array(pts)
                                #     pts = pts[:, :2]
                                #     u = (self.left - pts[:, 1]) / resoltion
                                #     v = (self.front - pts[:, 0]) / resoltion
                                #     p = np.stack([u, v], axis=1).astype(np.int32)
                                #     cv2.polylines(canvas, [p], isClosed=False, color=(0, 255, 0), thickness=2)
                                # cv2.imwrite(f'{self.frame_ts}.jpg', canvas)
                                # print(f"categories: {categories}")
                                if map_objs != []:
                                    print(f"map_objs: {map_objs}")
                    data_dict["map_prior"] = map_objs

                if self.return_pack_start_flag:
                    if self.expect_length is None:
                        if index == self.start_idx + self.pack_start_index:
                            return_pack_start_flag = True
                        else:
                            return_pack_start_flag = False
                    elif index == 0:
                        return_pack_start_flag = True
                    else:
                        return_pack_start_flag = False
                    data_dict["pack_start_flag"] = return_pack_start_flag
                if self.return_pack_path:
                    data_dict["pack_path"] = self.pack_path

                data_dict['task_name_list'] = self.task_name_list
                data_dict = self.parse_data(data_dict)
                for key, value in data_dict.items():
                    clip_data_dict[key].append(value)

            self.frame_ts = None

        tmp_clip_data_dict = {}
        if count > 0:
            for key, value in clip_data_dict.items():
                if key in ['adjusted_calibration', 'camera_view_names', 'task_name_list', 'mask']:
                    tmp_clip_data_dict[key] = value[0]
                elif key in ['navi_info', 'ego_info', 'navi_info_resample']:
                    tmp_clip_data_dict[key] = np.stack(value)
                elif key == 'metadata':
                    tmp_clip_data_dict[key] = {'frame_metadata': value}
                else:
                    tmp_clip_data_dict[key] = value

            if "radar" in tmp_clip_data_dict:
                radar_list = []
                for r in tmp_clip_data_dict["radar"]:
                    radar_res = get_radar_objs(r)
                    filtered_radar_res = []
                    for radar_res_item in radar_res:
                        radar_x, radar_y = radar_res_item[0], radar_res_item[1]
                        if self.back <= radar_x <= self.front and self.right <= radar_y <= self.left:
                            filtered_radar_res.append(radar_res_item)

                    filtered_radar_res += [[-999] * RADAR_ATTR_LEN] * (MAX_RADAR_GT_OBJS - len(filtered_radar_res))
                    radar_list.append(np.array(filtered_radar_res))
                tmp_clip_data_dict["radar"] = vcs_to_img(np.stack(radar_list),
                                                         [self.left, self.front, self.right, self.back])

            if 'map_prior' in tmp_clip_data_dict:
                map_prior_list = []
                num_map_categories = len(self.map_category_dict)
                for cur_map_prior in tmp_clip_data_dict["map_prior"]:
                    cur_map_prior_objs = self.preprocess_map_prior_pipeline(cur_map_prior, extra_args={})
                    pt_prior = np.zeros((MAX_MAP_PRIOR_OBJS, self.num_pts_per_polyline[-1] * 2))
                    type_prior = np.zeros((MAX_MAP_PRIOR_OBJS, self.max_map_prior_type_num + 1))
                    category_prior = np.zeros((MAX_MAP_PRIOR_OBJS, num_map_categories + 1))
                    cur_map_prior_objs.sort(
                        key=lambda obj: 0 if obj['category'] in self.map_prior_category_name_to_id else 1)
                    for idx, cur_map_prior_obj in enumerate(cur_map_prior_objs):
                        if idx >= MAX_MAP_PRIOR_OBJS:
                            break
                        cat_id = self.map_prior_category_name_to_id.get(cur_map_prior_obj["category"],
                                                                        num_map_categories)
                        category_prior[idx, cat_id] = 1
                        pts = vcs_to_img(cur_map_prior_obj['pts'][:, :2],
                                         [self.left, self.front, self.right, self.back])
                        pt_prior[idx, :] = pts.reshape(-1)
                        type_id = self.map_prior_type_name_to_id[cat_id].get(cur_map_prior_obj["type"])
                        assert type_id is None or type_id < self.max_map_prior_type_num, f"type id : {type_id} exceeds max type num: {self.max_prior_type_num}"
                        type_id = self.max_map_prior_type_num if type_id is None else type_id
                        type_prior[idx, type_id] = 1

                    map_prior = np.concatenate([category_prior, pt_prior, type_prior], axis=-1)
                    assert map_prior.shape[1] == self.map_prior_dim
                    real_map_prior_num = min(len(cur_map_prior_objs), MAX_MAP_PRIOR_OBJS)
                    map_prior[real_map_prior_num:] = -999
                    map_prior_list.append(map_prior)
                tmp_clip_data_dict["map_prior"] = np.stack(map_prior_list, axis=0)

            if self.transforms:
                tmp_clip_data_dict = self.transforms(tmp_clip_data_dict)
        return tmp_clip_data_dict

    def parse_data(self, data):
        data_dict = {}
        task_name_list = data['task_name_list']
        timestamp = data['timestamp'][0].item()
        camera_list = data['camera_list']
        imgs = data['img']
        camera_calib = data[self.camera_calib_key]
        odo_info = data['odo_info'].squeeze()
        cur_odo = data['odo']

        calib = [get_calib_param(cam_calib) for cam_calib in camera_calib]
        # calibration
        calib_dict = defaultdict(dict)
        for i, (cam, cal) in enumerate(zip(camera_list, calib)):
            for key, value in cal.items():
                calib_dict[key][cam] = value
            calib_dict['img_shape'][cam] = np.array([self.input_size[cam][0], self.input_size[cam][1]]).astype(
                np.float64)

        ego_id = encode_meta_info(calib_dict)
        calib_dict['ego_id'] = ego_id
        data_dict['adjusted_calibration'] = calib_dict

        # metadata
        metadata = {
            'frame_id': f'{timestamp}',
            'timestamp': f'{timestamp}',
            'clip_id': f'{timestamp}',
        }
        data_dict['metadata'] = metadata

        # image
        data_dict['pil_imgs'] = [Image.fromarray(img) for img in imgs]

        # task name list
        data_dict['task_name_list'] = task_name_list

        # ego pose
        data_dict['pose'] = get_ego_pose(odo_info).astype(np.float64)

        data_dict['camera_view_names'] = camera_list

        data_dict['mask'] = defaultdict(dict)
        for task in task_name_list:
            data_dict['mask'][task] = {'mask': np.ones((self.temporal_length, 900), dtype=np.float32)}

        if self.with_radar_prior:
            data_dict['radar'] = data['radar']
        if self.with_map_prior:
            data_dict['map_prior'] = data['map_prior']

        # navi info
        data_dict['navi_info'] = data['navi_info']
        data_dict['navi_info_resample'] = data['navi_info_resample']

        # ego_info
        ego_info = np.zeros(16)
        speed = cur_odo['speed']
        ax = cur_odo['ax']
        ay = cur_odo['ay']
        acc = np.sqrt(ax**2 + ay**2)
        ego_info[1] = speed
        ego_info[2] = acc
        data_dict['ego_info'] = ego_info
        return data_dict

    def __len__(self):
        if self.expect_length is not None:
            return self.expect_length
        length = self.pack_end_index - self.pack_start_index + 1
        length = length - self.start_idx
        if self.temporal_length > length:
            self.temporal_length = length
        return length // self.temporal_length

    def __repr__(self):
        return "PackDataset"


def get_navi_line(ndm_msg, relative_pose, num_points=1024, navi_rescale_factor=0.01):
    """Extract and process navigation line waypoints from NDM message.

    Returns:
        np.ndarray: Array of shape (32,8) containing processed navigation info
                   Each row contains [start_x, start_y, end_x, end_y, cos_yaw, sin_yaw, 0, valid_flag]
    """
    navi_info = np.zeros([num_points, 3])
    waypoints = np.array([])
    ndm_msg = ndm_msg[current_navi_topic]

    if ndm_msg is not None:
        ndm_msg_dict = MessageToDict(ndm_msg[0].proto[0])
        # Extract waypoints from guidance if available
        if 'guidence' in ndm_msg_dict:
            ori_waypoints = []
            guidences = ndm_msg_dict['guidence']

            for guidence in guidences:
                for pt in guidence['waypoints']:
                    vcs_x, vcs_y = pt['vcsX'], pt['vcsY']
                    if vcs_x != 'NaN' and vcs_y != 'NaN':
                        ori_waypoints.append([vcs_x, vcs_y])

            if ori_waypoints != []:
                points = np.array(ori_waypoints)
                # motion transformation
                points = np.concatenate([points, np.zeros([len(points), 1]), np.ones([len(points), 1])], axis=1)
                aligned_points = points @ relative_pose.T
                aligned_points = aligned_points[:,:2]

                points_roi = get_points_by_roi_3(aligned_points, front=200, back=20)
                waypoints= resampling(points_roi, num_points)
                # # Resample waypoints with 0.1 spacing
                # waypoints = resampling(aligned_points, dist=0.1)

                # # Find closest waypoint to ego vehicle and start navigation line slightly behind it
                # # This provides ~20m of history while avoiding deprecated far-back waypoints
                # waypoints_array = np.array(waypoints)
                # distances = np.sqrt(np.sum(waypoints_array**2, axis=1))
                # closest_idx = np.argmin(distances)
                # drop_idx_start = max(closest_idx-20, 0)
                # waypoints = waypoints[drop_idx_start:]

                # # Resample waypoints with 10m spacing
                # waypoints = resampling(waypoints, dist=10)

    if not np.array_equal(waypoints, np.array([])):
        navi_info[:, :2] = waypoints * navi_rescale_factor
        navi_info[:, -1] = 1


    return navi_info

def split_line_at_point(line: LineString, point: Point) -> tuple:
    """安全分割线段为前后两部分"""
    # 计算投影点在线段上的精确位置
    dist = line.project(point)

    # 处理端点情况
    if dist <= 1e-9:  # 接近起点
        return None, line
    if abs(dist - line.length) <= 1e-9:  # 接近终点
        return line, None

    # 精确分割线段
    return (
        substring(line, 0, dist),  # 前段
        substring(line, dist, line.length)  # 后段
    )

def resample_segment(segment: LineString, step: float) -> list:
    """等间距重采样"""
    if segment.length == 0:
        return []

    # 计算采样点数量（至少包含端点）
    num = max(2, int(np.ceil(segment.length / step)) + 1)

    # 生成采样距离
    distances = np.linspace(0, segment.length, num)
    return [segment.interpolate(d) for d in distances]

def get_retained_segment(segment, max_length, is_reverse=False, step=10):
    """截取保留区间并重采样"""
    if segment is None or segment.length == 0:
        return []

    # 截取有效长度
    retain_length = min(segment.length, max_length)

    # 确定截取区间
    if is_reverse:
        # 反向截取：从末端向前保留max_length
        sub_line = substring(segment, segment.length - retain_length, segment.length)
        points = resample_segment(sub_line, step)
        points.reverse()  # 确保顺序从旧到新（远离投影点）
    else:
        # 正向截取
        sub_line = substring(segment, 0, retain_length)
        points = resample_segment(sub_line, step)

    return list(reversed(points)) if is_reverse else points

def resamples_navi_points(points, navi_roi):
    kResamplesStep = 10 # m
    kMinDistanceIgnore = 1 # m
    # Create a LineString from input points
    line = LineString(points)
    # 目标投影点
    target = Point(0, 0)
    # 1. 找到最近投影点
    nearest_point = nearest_points(line, target)[0]

    # 2. 分割线段为前后两部分
    before_part, after_part = split_line_at_point(line, nearest_point)

    # 3：截取并重采样
    before_points = get_retained_segment(before_part, navi_roi[1], is_reverse=True)
    after_points = get_retained_segment(after_part, navi_roi[0])

    # 5. 合并结果点
    all_points = list(before_points) + [nearest_point] + list(after_points)

    # 6. 拐点过滤逻辑
    simplified_coords = []
    for i in range(len(all_points)):
        if i == 0 or i == len(all_points)-1:
            simplified_coords.append(all_points[i])
        else:
            prev_dist = all_points[i].distance(all_points[i-1])
            if prev_dist >= kMinDistanceIgnore:
                simplified_coords.append(all_points[i])

    # 7. 构建最终线段
    return np.array(LineString(simplified_coords).coords).tolist()


def get_navi_line_resampling(ndm_msg, relative_pose, num_points=25, navi_rescale_factor=0.01, fix_num=1024):
    """Extract and process navigation line waypoints from NDM message.

    Returns:
        np.ndarray: Array of shape (32,8) containing processed navigation info
                   Each row contains [start_x, start_y, end_x, end_y, cos_yaw, sin_yaw, 0, valid_flag]
    """
    navi_roi=[200, 30]
    navi_info = np.zeros([num_points, 3])
    waypoints = np.array([])
    ndm_msg = ndm_msg[current_navi_topic]

    resamples_points = []
    if ndm_msg is not None:
        ndm_msg_dict = MessageToDict(ndm_msg[0].proto[0])
        # Extract waypoints from guidance if available
        if 'guidence' in ndm_msg_dict:
            ori_waypoints = []
            guidences = ndm_msg_dict['guidence']

            for guidence in guidences:
                for pt in guidence['waypoints']:
                    vcs_x, vcs_y = pt['vcsX'], pt['vcsY']
                    if vcs_x != 'NaN' and vcs_y != 'NaN':
                        ori_waypoints.append([vcs_x, vcs_y])

            if len(ori_waypoints) >= 2:
                points = np.array(ori_waypoints)
                navi_code = ndm_msg_dict.get('navi_code', '##')
                # if navi_code != '##' and navi_code == 0:
                resamples_points = resamples_navi_points(points, navi_roi)

    resamples_points = np.array(resamples_points)[:num_points, ...]
    point_num = resamples_points.shape[0]
    min_point_num = min(point_num, num_points)
    if min_point_num > 0:
        navi_info[:min_point_num, :2] = resamples_points * navi_rescale_factor
        navi_info[:min_point_num, -1] = 1

    # padding 最后一个点
    padding_n = num_points - min_point_num
    if 0 < padding_n < num_points and len(resamples_points) > 0:
        for i in range(min_point_num, num_points):
            navi_info[i][:2] = resamples_points[-1][:2]  * navi_rescale_factor
            navi_info[i][2] = 0
    return navi_info