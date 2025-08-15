from enum import Enum
import json

MAX_RADAR_GT_OBJS = 200
RADAR_ATTR_LEN = 7


class RadarObstacleType(Enum):
    RADAR_OBSTACLE_UNCERTAIN = 0  # 不确定
    RADAR_OBSTACLE_TRUCK = 1  # 卡车
    RADAR_OBSTACLE_CAR = 2  # 汽车
    RADAR_OBSTACLE_BICYCLE = 3  # 自行车
    RADAR_OBSTACLE_PEDESTRAIN = 4  # 行人
    RADAR_OBSTACLE_GENERAL = 5  # 一般物体
    RADAR_OBSTACLE_ANIMAL = 6  # 动物
    RADAR_OBSTACLE_MOTORBIKE = 7  # 摩托车
    RADAR_OBSTACLE_VAN = 8  # 厢式车
    RADAR_OBSTACLE_DYNAMIC = 9  # 动态目标
    RADAR_OBSTACLE_INIT = 10  # 初始状态
    RADAR_OBSTACLE_BARRIER = 11  # 栅栏
    RADAR_OBSTACLE_MULTIPATH = 12  # 多径
    RADAR_OBSTACLE_MANHOLE = 13  # 井盖
    RADAR_OBSTACLE_TRAFFICSIGN = 14  # 标志牌


class EmptyRadarReader(object):
    def read(self, key):
        empty = {"tracks": []}
        return json.dumps(empty)


def filter_radar_objs(objs, view):
    keep = []
    skip_id = 0 if view == "radar_f" else 127
    for obj in objs:
        if obj['object']['id'] == skip_id:
            continue
        if isinstance(obj['object']['type'], str):
            obj['object']['type'] = RadarObstacleType[obj['object']['type']].value
        if obj['object']['type'] == 0 or obj['object']['type'] >= 10:
            continue
        keep.append(obj)
    return keep


def get_radar_objs(radar_result):
    assert len(radar_result) == 1
    results = []
    for radar_view in radar_result:
        radar_objs = radar_result[radar_view].get('tracks', [])
        radar_objs = filter_radar_objs(radar_objs, radar_view)
        for obj in radar_objs:
            is_ref_vx = obj['object']['relFlag'] & (1 << 4)
            results.append(
                [obj['object']['pos']['x'], obj['object']['pos']['y'],
                 obj['object']['velocity']['x'], obj['object']['velocity']['y'],
                 obj['object']['id'], obj['object']['type'],
                 is_ref_vx
                 ]
            )
    return results
