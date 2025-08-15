import torch
from torch import nn


class ScenarioParser(nn.Module):
    def __init__(self, config):
        super(ScenarioParser, self).__init__()
        self.obstacle_y = None
        self.obstalce_query = None
        self.map_y = None
        self.map_query = None

        self.obstacle_feature = None
        self.map_feature = None
        self.ego_feature = None
        self.navi_feature = None
        self.driving_action_feature = None

        self.valid_obstacle_num = config["valid_obstacle_num"]
        self.valid_map_num = config["valid_map_num"]
        self.eps = 1e-8

    def pack_obstacle_features(self, obstacle_data_dict):
        self.obstacle_y = obstacle_data_dict.get("preds")  # list 4 X (bs, 600, 2927)
        self.obstacle_query = obstacle_data_dict.get("query")  # list 4 X (bs, 600, 256)
        # TODO(huikun.bi): tmp
        self.obstacle_feature = self.obstacle_query[-1][:, : self.valid_obstacle_num, :]

    def pack_ego_features(self, ego_info):
        self.ego_feature = ego_info

    def pack_map_features(self, map_data_dict):
        self.map_y = map_data_dict.get("preds")  # list 4 X (bs, 100, 30, 57)
        self.map_query = map_data_dict.get("query")  # list 4 X (bs, 100, 256)
        # TODO(huikun.bi): tmp
        self.map_feature = self.map_query[-1][:, : self.valid_map_num, :]

    def pack_navi_features_v132(self, navi_info):
        navi_pos = navi_info[..., 0:2]  # B, 1024, 2
        navi_pos_valid = navi_info[:, :-1, 0:2]  # B, 1023, 2
        navi_vecs_end = navi_pos[:, 1:, :]  # B, 1023, 2
        navi_vecs_start = navi_pos[:, :-1, :]  # B, 1023, 2
        navi_vecs = navi_vecs_end - navi_vecs_start  # B, 1023, 2
        cos_a2 = self._get_cos(navi_vecs, navi_pos_valid)  # B, 1023
        sin_a2 = self._get_sin(navi_vecs, navi_pos_valid)  # B, 1023
        navi_ang = torch.stack([cos_a2, sin_a2], dim=-1)  # B, 1023, 2
        self.navi_feature = torch.cat([navi_pos_valid, navi_vecs, navi_ang], dim=-1)

    def pack_navi_features_v131(self, navi_info):
        self.navi_feature = navi_info

    def pack_driving_action_features(self, driving_action):
        self.driving_action_feature = driving_action

    def forward(
        self,
        fusion_feature,
    ):
        guideline_output = None

        return guideline_output

    def _get_cos(self, v1, v2):
        v1_norm = v1.norm(dim=-1)
        v2_norm = v2.norm(dim=-1)
        v1_x, v1_y = v1[..., 0], v1[..., 1]
        v2_x, v2_y = v2[..., 0], v2[..., 1]
        cos_dang = (v1_x * v2_x + v1_y * v2_y) / (v1_norm * v2_norm + self.eps)
        return cos_dang

    def _get_sin(self, v1, v2):
        v1_norm = v1.norm(dim=-1)
        v2_norm = v2.norm(dim=-1)
        v1_x, v1_y = v1[..., 0], v1[..., 1]
        v2_x, v2_y = v2[..., 0], v2[..., 1]
        sin_dang = (v1_x * v2_y - v1_y * v2_x) / (v1_norm * v2_norm + self.eps)
        return sin_dang
