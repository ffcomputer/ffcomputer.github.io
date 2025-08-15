import torch
import torch.nn.functional as F
from torch import nn
from task.base.base_head import BaseHead
from task.map.head.builder import MAPHEAD
from torch.quantization import DeQuantStub
from model.backbone.base_henet_block import ConvModule2d


@MAPHEAD.register()
class MapSegHead(BaseHead):
    def __init__(self, vcs_range, attributes, config):
        super().__init__(vcs_range, attributes, config)

        head_config = config['Task']['map']['head']
        d_model = head_config['d_model']
        self.aux_seg = head_config.get('aux_seg', None)
        self.output_seg = head_config.get('output_seg', None)
        assert self.aux_seg is not None or self.output_seg is not None

        # init aug branches
        if 'bev_seg' not in self.aux_seg and 'pv_seg' not in self.aux_seg:
            raise ValueError('aux_seg must have bev_seg or pv_seg')
        if 'bev_seg' in self.aux_seg:
            self.seg_branch = nn.Sequential(
                nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(d_model),
                nn.ReLU(inplace=True),
                nn.Conv2d(d_model, self.aux_seg['seg_classes'], kernel_size=1, padding=0)
            )
        if 'pv_seg' in self.aux_seg:
            neck_out_channel = head_config.get("neck_out_channel", d_model)
            self.pv_seg_branch = nn.Sequential(
                nn.Conv2d(neck_out_channel, d_model, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(d_model),
                nn.ReLU(inplace=True),
                nn.Conv2d(d_model, self.aux_seg['seg_classes'], kernel_size=1, padding=0)
            )

        if self.output_seg is not None:
            self.map_conv = ConvModule2d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=3,
                padding=1,
                bias=False)
            self.map_cls_head = nn.Sequential(
                ConvModule2d(
                    in_channels=d_model,
                    out_channels=64,
                    kernel_size=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                ConvModule2d(
                    in_channels=64,
                    out_channels=self.output_seg['seg_classes'],
                    kernel_size=1)
            )
            if self.output_seg['predict_offsets']:
                self.map_offset_head = nn.Sequential(
                    ConvModule2d(
                        in_channels=d_model,
                        out_channels=64,
                        kernel_size=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    ConvModule2d(
                        in_channels=64,
                        out_channels=len(self.output_seg['offset_range']),
                        kernel_size=1)
                )
            if self.output_seg['instance_embed'] > 0:
                self.map_ins_head = nn.Sequential(
                    ConvModule2d(
                        in_channels=d_model,
                        out_channels=64,
                        kernel_size=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    ConvModule2d(
                        in_channels=64,
                        out_channels=self.output_seg['instance_embed'],
                        kernel_size=1)
                )

        self.init_weights()
        self.bev_feature_dequant = DeQuantStub()
        self.bev_encoded_feature_dequant = DeQuantStub()
        self.cls_output_dequant = DeQuantStub()
        self.offset_output_dequant = DeQuantStub()
        self.ins_output_dequant = DeQuantStub()

        num_cams = len(config['Global']['input_size'])
        for i in range(num_cams):
            self.add_module(
                "pv_feature_dequant%d" % i, DeQuantStub()
            )

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, data_dict, compile_model):
        output_dict = {}
        if not compile_model:
            if 'bev_seg' in self.aux_seg:
                bev_feature = data_dict['bev_feature']
                bev_feature = self.bev_feature_dequant(bev_feature)
                output_dict['bev_seg_output'] = self.seg_branch(bev_feature)

            if 'pv_seg' in self.aux_seg:
                pv_feature = data_dict['pv_feature']
                for index, (cam_name, cam_pv_feat) in enumerate(pv_feature.items()):
                    cam_pv_feat_dequant = getattr(self, "pv_feature_dequant%d" % (index))(cam_pv_feat[-1])
                    output_dict['pv_seg_output_' + cam_name] = self.pv_seg_branch(cam_pv_feat_dequant)

        if self.output_seg is not None:
            map_feat = self.map_conv(data_dict['bev_encoded_feature'])
            cls_output = self.cls_output_dequant(self.map_cls_head(map_feat))
            map_out = []
            map_out.append(cls_output)
            if self.output_seg['predict_offsets']:
                offset_output = self.offset_output_dequant(self.map_offset_head(map_feat))
                map_out.append(offset_output)
            if self.output_seg['instance_embed'] > 0:
                ins_output = self.map_ins_head(map_feat)
                ins_output = self.ins_output_dequant(F.normalize(ins_output, p=2, dim=1))
                map_out.append(ins_output)
            if not compile_model:
                map_out = torch.cat(map_out, dim=1)
            output_dict['map_seg'] = map_out

        return output_dict
