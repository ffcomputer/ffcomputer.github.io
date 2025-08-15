map_prior_lane_marking_type_dict = {
    0: {
        "english": "LaneMarkingType_UNKNOWN",
        "chinese": "未知类型",
        "project": "other",
    },
    1: {
        "english": "LaneMarkingType_ARROW_LEFT",
        "chinese": "左转",
        "project": "Turnleft",
    },
    2: {
        "english": "LaneMarkingType_ARROW_FORWARD",
        "chinese": "直行",
        "project": "Straight",
    },
    3: {
        "english": "LaneMarkingType_ARROW_RIGHT",
        "chinese": "右转",
        "project": "Turnright",
    },
    4: {
        "english": "LaneMarkingType_ARROW_LEFT_AND_FORWARD",
        "chinese": "左转或直行",
        "project": "Straight_Turnleft",
    },
    5: {
        "english": "LaneMarkingType_ARROW_RIGHT_AND_FORWARD",
        "chinese": "右转或直行",
        "project": "Straight_Turnright",
    },
    6: {
        "english": "LaneMarkingType_ARROW_LEFT_AND_RIGHT",
        "chinese": "左转或右转",
        "project": "Turnleft_Turnright",
    },
    7: {
        "english": "LaneMarkingType_ARROW_U_TURN",
        "chinese": "掉头",
        "project": "Turnoff",
    },
    8: {
        "english": "LaneMarkingType_ARROW_U_TURN_AND_FORWARD",
        "chinese": "直行或掉头",
        "project": "Straight_Turnoff",
    },
    9: {
        "english": "LaneMarkingType_ARROW_U_TURN_AND_LEFT",
        "chinese": "左转或掉头",
        "project": "Turnoff_Turnleft",
    },
    10: {
        "english": "LaneMarkingType_ARROW_MERGE_LEFT",
        "chinese": "左合流",
        "project": "Mergeleft",
    },
    11: {
        "english": "LaneMarkingType_ARROW_MERGE_RIGHT",
        "chinese": "右合流",
        "project": "Mergeright",
    },
    12: {
        "english": "LaneMarkingType_CROSSWALK_NOTICE",
        "chinese": "人行横道提示",
        "project": "none",
    },
    13: {
        "english": "LaneMarkingType_SPEED_LIMIT_LOW",
        "chinese": "最低限速",
        "project": "none",
    },
    14: {
        "english": "LaneMarkingType_SPEED_LIMIT_HIGH",
        "chinese": "最高限速",
        "project": "none",
    },
    15: {
        "english": "LaneMarkingType_ARROW_NO_LEFT_TURN",
        "chinese": "禁止左转",
        "project": "No_Turnleft",
    },
    16: {
        "english": "LaneMarkingType_ARROW_NO_RIGHT_TURN",
        "chinese": "禁止右转",
        "project": "No_Turnright",
    },
    17: {
        "english": "LaneMarkingType_ARROW_NO_U_TURN",
        "chinese": "禁止掉头",
        "project": "No_Turnoff",
    },
    18: {
        "english": "LaneMarkingType_ARROW_FORWARD_AND_LEFT_AND_RIGHT",
        "chinese": "直行或左转或右转",
        "project": "Straight_Turnright_Turnleft",
    },
    19: {
        "english": "LaneMarkingType_ARROW_FORWARD_AND_U_TURN_AND_LEFT",
        "chinese": "直行或掉头或左转",
        "project": "Straight_Turnoff_Turnleft",  # new
    },
    20: {
        "english": "LaneMarkingType_ARROW_RIGHT_AND_U_TURN",
        "chinese": "右转或掉头",
        "project": "none",
    },
    21: {
        "english": "LaneMarkingType_TEXT",
        "chinese": "文字类地面标志",
        "project": "none",
    },
    22: {
        "english": "LaneMarkingType_TIME",
        "chinese": "时间类地面标志",
        "project": "none",
    },
    23: {
        "english": "LaneMarkingType_CHECK_FOLLOWING_DISTANCE",
        "chinese": "车距确认线",
        "project": "none",
    },
    24: {
        "english": "LaneMarkingType_STOP_TO_GIVE_WAY",
        "chinese": "停车让行",
        "project": "none",
    },
    25: {
        "english": "LaneMarkingType_SLOWDOWN_TO_GIVE_WAY",
        "chinese": "减速让行",
        "project": "none",
    },
    26: {
        "english": "LaneMarkingType_STOP_MARK",
        "chinese": "停车标志",
        "project": "none",
    },
    27: {
        "english": "LaneMarkingType_NETS",
        "chinese": "地面网格线",
        "project": "none",
    }
}

map_prior_category_dict = {
    0: "UnKnown",
    1: "TrafficSign",  # "交通标志"
    2: "TrafficLight",  # "交通信号灯",
    3: "TrafficLightBulb",  # "信号灯灯泡",
    4: "LaneMarking",  # "车道标线",
    5: "StopLine",  # "停止线",
    6: "SpeedBump",  # "减速带",
    7: "Pole",  # "杆/柱",
    8: "CrossWalk",  # "人行横道",
    9: "Zone",  # "区域",
    10: "ParkingSlot",  # "停车位",
    11: "TrafficCone",  # "交通锥",
    12: "ParkingLockClose",  # "停车锁（关闭）",
    13: "ParkingLockOpen",  # "停车锁（打开）",
    14: "ParkingColumn",  # "停车柱",
    15: "ParkingAFrameSign",  # "停车A型标志",
    16: "Junction",  # "路口",
    17: "ParkingLock",  # "停车锁",
    18: "CementColumn_Yes",  # "水泥柱（是）",
    19: "CementColumn_No",  # "水泥柱（否）",
    20: "ParkingRod",  # 停车杆
    21: "NSObject"
}

map_prior_line_subtype_projection = {
    'LineMarking_Unknown': "none",  # 未知线型
    'LineMarking_SolidLine': "solid",  # 实线
    'LineMarking_DashedLine': "dashed",  # 虚线
    'LineMarking_ShortDashedLine': "dashed",  # 短宽虚线
    'LineMarking_DoubleSolidLine': "solid",  # 双实线
    'LineMarking_DoubleDashedLine': "dashed",  # 双虚线
    'LineMarking_LeftSolidRightDashed': "solid",  # 左实右虚
    'LineMarking_RightSolidLeftDashed': "solid",  # 左虚右实
    'LineMarking_ShadedArea': "none",  # 导流线
    'LineMarking_LaneVirtualMarking': 'none',  # 道路边缘虚拟线
    'LineMarking_IntersectionVirualMarking': 'none',  # 道中心虚拟线
    'LineMarking_CurbVirtualMarking': 'none',  # 非封闭道路线
    'LineMarking_UnclosedRoad': 'none',  # 道中心虚拟线
    'LineMarking_RoadVirtualLine': 'none',  # 道路虚拟线
    'LineMarking_DecelerationSolidLine': "solid",  # 减速实线
    'LineMarking_DecelerationDahLine': "dashed",  # 减速虚线
}

map_prior_gt_color_dict = {-1: 'unknown',  # LineColor_Unknown
                           0: 'unknown',  # LineColor_Unknown
                           2: 'white',  # LineColor_WHITE
                           4: 'yellow',  # LineColor_YELLOW
                           8: 'orange',  # LineColor_ORANGE
                           16: 'bulue',  # LineColor_BLUE
                           32: 'green',  # LineColor_GREEN
                           64: 'gray',  # LineColor_GRAY
                           128: 'unknown',  # LineColor_LETF_GRAY_RIGHT_YELLOW
                           256: 'unknown'  # LineColor_LETF_YELLOW_RIGHT_WHITE
                           }

map_prior_map_key_word_projection = {
    'CrossWalk': 'crosswalk', 'LaneMarking': 'arrow', 'StopLine': 'stopline', 'SpeedBump': 'speedbump', "Zone": 'zone',
    "ParkingSlot": 'parkingslot'}

map_prior_roadedge_list = ["LineType_Unknown", "LineType_Curb", "LineType_Guardrail",
                           "LineType_ConcreteBarrier", "LineType_Fence",
                           "LineType_Wall", "LineType_Canopy",
                           "LineType_Cone", "LineType_GroundSide",
                           "LineType_WaterHorse", "LineType_RoadEdgeUnknown"]

map_prior_roadedge_subtype = {
    "LineType_Unknown": "other",  # other
    "LineType_Curb": "roadside",  # 路沿石
    "LineType_Guardrail": "guardrail",  # 护栏
    "LineType_ConcreteBarrier": "cone",  # 障碍物连线
    "LineType_Fence": "guardrail",  # 围栏/围墙
    "LineType_Wall": 'other',  # 平地路沿（草地、砂石、路面积雪边缘）
    "LineType_Canopy": "other",  # 棚
    "LineType_Cone": "cone",  # 锥桶连线
    "LineType_GroundSide": "groundside",  # 地面侧
    "LineType_WaterHorse": "water_horse",  # 水马
    "LineType_RoadEdgeUnknown": "other"
}

map_prior_line_type_dict = {
    -1: {
        "english": "LineType_Unknown",
        "chinese": "未知类型"
    },
    0: {
        "english": "LineType_Unknown",
        "chinese": "未知类型"
    },
    2: {
        "english": "LineType_LaneLine",
        "chinese": "车道线"
    },
    4: {
        "english": "LineType_Curb",
        "chinese": "路缘石 / 路牙"
    },
    8: {
        "english": "LineType_Center",
        "chinese": "中线 / 中央分割线"
    },
    16: {
        "english": "LineType_Guardrail",
        "chinese": "护栏"
    },
    32: {
        "english": "LineType_ConcreteBarrier",
        "chinese": "混凝土防护栏"
    },
    64: {
        "english": "LineType_Fence",
        "chinese": "围栏 / 栅栏"
    },
    128: {
        "english": "LineType_Wall",
        "chinese": "墙"
    },
    256: {
        "english": "LineType_Canopy",
        "chinese": "顶篷 / 遮棚"
    },
    512: {
        "english": "LineType_Virtual",
        "chinese": "虚拟线"
    },
    1024: {
        "english": "LineType_Cone",
        "chinese": "路锥 / 锥形桶"
    },
    2024: {
        "english": "LineType_WaterHorse",
        "chinese": "水马"
    },
    4096: {
        "english": "LineType_GroundSide",
        "chinese": "地面侧"
    },
    8192: {
        "english": "LineType_RoadEdgeUnknown",
        "chinese": "未知路缘"
    }
}
