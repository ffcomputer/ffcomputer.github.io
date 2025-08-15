from model.base_module import BaseModule
from task.base.builder import HEAD
from task.planning.modules.planning_decoder import PlanningDecoder
from task.planning.modules.planning_encoder import PlanningEncoder
from task.planning.modules.scenario_parser import ScenarioParser


@HEAD.register()
class PlanningHeadPnP(BaseModule):
    def __init__(self, vcs_range, attributes, config):
        super().__init__()
        self.head_config = config["Task"]["planning"]["head"]
        self.stage = config["Global"]["stage"]
        self.d_model = self.head_config["d_model"]
        self.scenario_parser = ScenarioParser(config=self.head_config["ScenarioParser"])
        self.encoder = PlanningEncoder(
            head_config=self.head_config, stage=self.stage
        )
        self.decoder = PlanningDecoder(
            head_config=self.head_config,
        )

    def forward(self, data_dict, compile_model=False):
        (
            bev_feature,
            obstacles_dict,
            map_dict,
            ego_info,
            navi_info,
            driving_action,
        ) = self.extract_inputs(data_dict=data_dict)

        self.parse_scenario(
            obstacle_data_dict=obstacles_dict,
            ego_info=ego_info,
            map_data_dict=map_dict,
            navi_info=navi_info,
            driving_action=driving_action,
        )
        hs, init_reference, inter_reference = self.encoder(
            bev_feature,  # bs, 256, 340, 280
            ego_info,  # bs, 1, 16
            self.scenario_parser.obstacle_feature,  # bs, 600, 256
            self.scenario_parser.map_feature,  # bs, 100, 256
            self.scenario_parser.navi_feature,  # bs, 1024, 3
            self.scenario_parser.driving_action_feature,  # None
        )
        multi_layer_preds = self.decoder(hs, compile_model)
        preds_dict = self.multi_layer_list_to_dict(multi_layer_preds)
        if compile_model:
            return preds_dict
        return hs, preds_dict, {}

    def extract_inputs(self, data_dict):
        bev_feature = data_dict.get("bev_feature")  # bs, 256, 340, 280
        obstacle_data = data_dict.get("obstacle")
        map_data = data_dict.get("map")
        ego_info = data_dict.get("ego_info")  # bs, 16
        navi_info = data_dict.get("navi_info")  # bs, 1024, 3
        driving_action = data_dict.get("driving_action")
        return (
            bev_feature,
            obstacle_data,
            map_data,
            ego_info,
            navi_info,
            driving_action,
        )

    def parse_scenario(
        self, obstacle_data_dict, ego_info, map_data_dict, navi_info, driving_action
    ):
        # prepare obstacle features
        if obstacle_data_dict is not None:
          self.scenario_parser.pack_obstacle_features(
              obstacle_data_dict=obstacle_data_dict
          )
        # prepare ego features
        self.scenario_parser.pack_ego_features(ego_info=ego_info)
        # prepare map features
        if map_data_dict is not None:
            self.scenario_parser.pack_map_features(map_data_dict=map_data_dict)
        # prepare navi features
        # TODO(houpeng.tang): Resolve hardcode
        if self.head_config["in_navi"] == 3:
            self.scenario_parser.pack_navi_features_v131(navi_info=navi_info)
        elif self.head_config["in_navi"] == 6:
            self.scenario_parser.pack_navi_features_v132(navi_info=navi_info)
        self.scenario_parser.pack_driving_action_features(driving_action=driving_action)
