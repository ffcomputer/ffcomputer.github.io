import copy
from google.protobuf.json_format import MessageToDict
import math
from typing import Dict, Tuple
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from dataset.util.load_util import parse_map_prior

try:
    # from pack_sdk import PackFileReader, MSGReader, TopicChannel
    from tat._video import AVLogLevel, av_log_set_level
    from tat.matrix.msg.reader import MSGReader, TopicChannel
    from tat.matrix.pack_sdk import PackFileReader

except ImportError:
    PackFileReader = None
    MSGReader = None
    TopicChannel = None

RADAR_TOPIC = {
    'v2': 'radar',
    'v3': '/sensors/radar_f'
}


class RadarReader:
    def __init__(self, radar_pack_path):
        handler = PackFileReader(radar_pack_path, cache_frame_num=1)
        version = 'v2'
        for topic in handler.topics:
            # if '/sensors/radar_f' == topic[0]:
            if '/sensors/radar_f' == topic:
                version = 'v3'
                break
        self.version = version
        self.topic = RADAR_TOPIC[version]
        self.reader = MSGReader(
            handle=handler,
            # handle=PackFileReader(radar_pack_path),
            topic_channel=[
                TopicChannel(self.topic, 0),
            ]
        )

    # def read_frame(self, frame):
    # return self.reader.read(frame)[self.topic][0].decode_proto
    # self.reader.SeekByIndex(frame)
    # msg = self.reader.Read()[self.topic][0]
    # return MessageToDict(msg.proto[0], preserving_proto_field_name=True)

    def read_index(self, index):
        self.reader.SeekByIndex(index)
        msg = self.reader.Read()[self.topic][0]
        return MessageToDict(msg.proto[0], preserving_proto_field_name=True)

    def parse(self, msg):
        tracks = []
        obj = {
            'object': {
                'pos': {
                    'x': 0,
                    'y': 0,
                },
                'velocity': {
                    'x': 0,
                    'y': 0
                },
                'relFlag': 0,
                'id': 0,
                'type': 0
            }
        }
        if self.version == 'v3':
            for track in msg['radar_objects']:
                cur_obj = copy.deepcopy(obj)
                cur_obj['object']['pos']['x'] = track['pos']['x']
                cur_obj['object']['pos']['y'] = track['pos']['y']
                cur_obj['object']['velocity']['x'] = track['vel']['x']
                cur_obj['object']['velocity']['y'] = track['vel']['y']
                cur_obj['object']['id'] = track['id']
                cur_obj['object']['type'] = track['object_type']
                tracks.append(cur_obj)
        else:
            for track in msg['tracks']:
                cur_obj = copy.deepcopy(obj)
                cur_obj['object']['pos']['x'] = track['object']['pos']['x']
                cur_obj['object']['pos']['y'] = track['object']['pos']['y']
                cur_obj['object']['velocity']['x'] = track['object']['velocity']['x']
                cur_obj['object']['velocity']['y'] = track['object']['velocity']['y']
                cur_obj['object']['id'] = track['object']['id']
                cur_obj['object']['type'] = track['object']['type']
                tracks.append(cur_obj)
        return tracks


class MapReader:
    def __init__(self, ndmmap_pack_path, ndmloc_pack_path):
        self.ndmmap_topic = '/ndm/ehr_map'
        self.ndmloc_topic = '/ndm/location'

        self.ndmmap_reader = MSGReader(
            handle=PackFileReader(ndmmap_pack_path),
            topic_channel=[
                TopicChannel(self.ndmmap_topic, 0),
            ]
        )
        self.ndmloc_reader = MSGReader(
            handle=PackFileReader(ndmloc_pack_path),
            topic_channel=[
                TopicChannel(self.ndmloc_topic, 0),
            ]
        )

    def read_ndmmap_index(self, index):
        self.ndmmap_reader.SeekByIndex(index)
        msg = self.ndmmap_reader.Read()[self.ndmmap_topic][0]
        return MessageToDict(msg.proto[0], preserving_proto_field_name=True)

    def read_ndmloc_index(self, index):
        self.ndmloc_reader.SeekByIndex(index)
        msg = self.ndmloc_reader.Read()[self.ndmloc_topic][0]
        return MessageToDict(msg.proto[0], preserving_proto_field_name=True)

    def parse_ndmmap(self, msg, pose):
        objs = []
        if msg is not None:
            anno = msg['physical_layer']
            align_anno = transform_coordinates(anno, pose)
            objs = parse_map_prior(align_anno)
        return objs

    def parse_ndmloc(self, msg):
        if msg is not None:
            odom = msg['location']['odom']
            state = msg['location']['main_state']
        return odom, state

    def read_frame(self, frame):
        return []

    # def read_index(self, index):
    #     return self.read_frame(self.reader.seek_by_index(index))


def transform_point(x, y, dx, dy, yaw):
    x_new = (x - dx) * math.cos(yaw) + (y - dy) * math.sin(yaw)
    y_new = -(x - dx) * math.sin(yaw) + (y - dy) * math.cos(yaw)
    return x_new, y_new


def convert_coordinates(point, pose):
    x = point['x']
    y = point['y']
    x_new, y_new = transform_point(x, y, pose['position']['x'], pose['position']['y'], pose['euler_angles']['yaw'])
    return {
        "x": x_new,
        "y": y_new,
        "z": point["z"],
    }


def transform_coordinates(data, pose):
    if isinstance(data, dict):
        if all(k in data for k in ("x", "y", "z")):
            return convert_coordinates(data, pose)
        return {key: transform_coordinates(value, pose) for key, value in data.items()}
    elif isinstance(data, list):
        return [transform_coordinates(item, pose) for item in data]
    else:
        return data


def interpolate_quaternion(q1_quat, q2_quat, t):
    # Define the timestamps for the keyframes
    times = [0, 1]
    # Create a Slerp object with the rotations and times
    slerp = Slerp(times, R.from_quat([q1_quat, q2_quat]))
    # Perform SLERP at the desired interpolation parameter t
    q_interp = slerp([t])
    # Extract the interpolated quaternion components
    quat_interp = q_interp.as_quat()[0]  # as_quat() returns an array; we take the first element
    return quat_interp


def extrapolate_quaternion(q1_quat, q2_quat, t):
    # Create Rotation objects
    q1 = R.from_quat(q1_quat)
    q2 = R.from_quat(q2_quat)

    # Compute the relative rotation from q1 to q2
    q_rel = q1.inv() * q2  # Relative rotation

    # Convert to rotation vector (axis-angle)
    rotvec_rel = q_rel.as_rotvec()

    # Compute the angle and axis
    angle = np.linalg.norm(rotvec_rel)
    if angle == 0:
        # No rotation between frames; return the same orientation
        return np.array(q1_quat)

    axis = rotvec_rel / angle
    # Extrapolate rotation angle
    angle_extrap = angle * t

    # Wrap the angle to the range [0, 2*pi] if necessary
    angle_extrap = np.mod(angle_extrap, 2 * np.pi)

    # Compute the extrapolated rotation vector
    rotvec_extrap = axis * angle_extrap

    # Compute the extrapolated rotation
    q_extrap_rel = R.from_rotvec(rotvec_extrap)
    q_extrap = q1 * q_extrap_rel  # Apply to q1

    # Return the quaternion
    return q_extrap.as_quat()
