import copy

import torch
from torch import nn
from torch.quantization import DeQuantStub


class PlanningDecoder(nn.Module):

    def __init__(self, head_config):
        super().__init__()
        self.head_config = head_config
        self.only_last_layer = (
            self.head_config["only_last_layer"]
            if "only_last_layer" in self.head_config
            else False
        )
        self.num_fc = self.head_config["num_fc"]
        self.d_model = self.head_config["d_model"]
        self.num_pts_per_trajectory = head_config["num_pts_per_trajectory"]
        if self.only_last_layer:
            num_out_decoder_layers = 1
        else:
            num_out_decoder_layers = self.head_config["num_decoder_layers"]
        self.with_speed = (
            self.head_config["with_speed"]
            if "with_speed" in self.head_config
            else False
        )
        self.num_trajectory = self.head_config["num_trajectory"]
        self.deploy = False

        cls_branch = []
        for _ in range(self.num_fc):
            cls_branch.append(nn.Linear(self.d_model, self.d_model))
            cls_branch.append(nn.LayerNorm(self.d_model))
            cls_branch.append(nn.ReLU(inplace=True))
        cls_branch.append(nn.Linear(self.d_model, 1))
        cls_branch = nn.Sequential(*cls_branch)
        self.cls_branches = nn.ModuleList(
            [copy.deepcopy(cls_branch) for _ in range(num_out_decoder_layers)]
        )

        pts_branch = []
        for _ in range(self.num_fc):
            pts_branch.append(nn.Linear(self.d_model, self.d_model))
            pts_branch.append(nn.LayerNorm(self.d_model))
            pts_branch.append(nn.ReLU(inplace=True))
        pts_branch.append(nn.Linear(self.d_model, self.num_pts_per_trajectory * 2))
        pts_branch = nn.Sequential(*pts_branch)
        self.pts_branches = nn.ModuleList(
            [copy.deepcopy(pts_branch) for _ in range(num_out_decoder_layers)]
        )

        if self.with_speed:
            speed_branch = []
            for _ in range(self.num_fc):
                speed_branch.append(nn.Linear(self.d_model, self.d_model))
                speed_branch.append(nn.LayerNorm(self.d_model))
                speed_branch.append(nn.ReLU(inplace=True))
            speed_branch.append(
                nn.Linear(self.d_model, self.num_pts_per_trajectory * 1)
            )
            speed_branch = nn.Sequential(*speed_branch)
            self.speed_branch = nn.ModuleList(
                [copy.deepcopy(speed_branch) for _ in range(num_out_decoder_layers)]
            )
        else:
            self.speed_branch = None

        for i in range(num_out_decoder_layers):
            self.add_module(f"pts_out_dequant{i}", DeQuantStub())
            self.add_module(f"cls_out_dequant{i}", DeQuantStub())

    def forward(self, hs, compile_model):
        outputs = []
        if self.only_last_layer:
            bs = hs[0].shape[0]
            cls_out = self.cls_branches[0](hs[-1])
            cls_out = getattr(self, f"cls_out_dequant{0}")(cls_out)
            if self.deploy:
                pts_out = getattr(self, "pts_branches_output")[0](hs[-1])
            else:
                pts_out = self.pts_branches[0](hs[-1])
            pts_out = getattr(self, f"pts_out_dequant0")(pts_out)

            if self.speed_branch:
                speed_out = self.speed_branch[0]((hs[-1]))
                speed_out = speed_out.view(
                    bs, self.num_trajectory, self.num_pts_per_trajectory, 1
                )
            cls_out = cls_out.view(bs, self.num_trajectory, -1)
            pts_out = pts_out.view(
                bs, self.num_trajectory, self.num_pts_per_trajectory, 2
            )

            # 暂时打桩保持输出是4个，实际只使用 前面 2个， x, y
            if self.with_speed:
                pts_out = torch.cat([pts_out, speed_out, speed_out], dim=-1)
            else:
                pts_out = torch.cat([pts_out, pts_out], dim=-1)
            pts_out = pts_out.view(bs, self.num_trajectory, -1)  # bs,N,mx4
            y = torch.cat([pts_out, cls_out], dim=-1)  # bs,N,mx4+1
            outputs.append(y)
            return outputs

        for lvl in range(len(hs)):  # hs: 6,bs,nq,256
            bs = hs[lvl].shape[0]
            # cls
            cls_out = self.cls_branches[lvl](hs[lvl])  # bs,N,1
            cls_out = getattr(self, f"cls_out_dequant{lvl}")(cls_out)
            # speed
            if self.speed_branch:
                speed_out = self.speed_branch[lvl]((hs[lvl]))
                speed_out = speed_out.view(bs, self.num_trajectory, -1)
            # points
            if self.deploy:
                pts_out = getattr(self, "pts_branches_output")[lvl](hs[lvl])
            else:
                pts_out = self.pts_branches[lvl](hs[lvl])
            pts_out = getattr(self, f"pts_out_dequant{lvl}")(pts_out)

            if compile_model:
                if self.analysis_calib:
                    cls_out = cls_out.view(bs, self.num_trajectory, -1)
                    pts_out = pts_out.view(
                        bs, self.num_trajectory, self.num_pts_per_trajectory, 2
                    )
                    pts_out = torch.cat([pts_out, pts_out], dim=-1)
                    analysis_calib_out_list = [cls_out.sigmoid(), pts_out]
                    outputs.append(analysis_calib_out_list)
                else:
                    out_list = [cls_out, pts_out]
                    outputs.append(out_list)
            else:
                cls_out = cls_out.view(bs, self.num_trajectory, -1)
                pts_out = pts_out.view(
                    bs, self.num_trajectory, self.num_pts_per_trajectory, 2
                )

                if self.with_speed:
                    pts_out = torch.cat([pts_out, speed_out, speed_out], dim=-1)
                else:
                    pts_out = torch.cat([pts_out, pts_out], dim=-1)
                pts_out = pts_out.view(bs, self.num_trajectory, -1)  # bs,N,mx4
                y = torch.cat([pts_out, cls_out], dim=-1)  # bs,N,mx4+1
                outputs.append(y)
        return outputs
