class Bbox3D:
    LOC_START = 0
    LOC_END = 3
    SIZE_START = 3
    SIZE_END = 6
    YAW_START = 6
    YAW_END = 8  # 2 channels
    Occlusion_START = 8
    Occlusion_END = 13
    ViewAngle_START = 13
    ViewAngle_END = 15
    VEL_START = 15
    VEL_END = 17  # vx and vy


class LastFrameInfo:
    def __init__(self, ego_pose, anchor, instance_feature, confidence):
        self.ego_pose = ego_pose
        self.anchor = anchor
        self.instance_feature = instance_feature
        self.confidence = confidence
        # for tracking
        self.instance_id = None
        self.prev_id = 0
        self.temp_confidence = None
