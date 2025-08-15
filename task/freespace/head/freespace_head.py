import torch
from torch import nn
from task.base.base_head import BaseHead
from task.base.builder import HEAD
from model.backbone.base_henet_block import ConvModule2d
from torch.quantization import DeQuantStub
from horizon_plugin_pytorch.quantization import QuantStub


@HEAD.register()
class FreespaceHead(BaseHead):
    def __init__(self, vcs_range, attributes, config):
        super().__init__(vcs_range, attributes, config)

        head_config = config['Task']['freespace']['head']
        quant_input = head_config.get('quant_input', False)
        self.quant = QuantStub() if quant_input else None
        if 'roi' in head_config:
            roi = head_config['roi']
            assert roi[0] <= vcs_range[0] and roi[1] <= vcs_range[1] and roi[2] >= vcs_range[2] and roi[3] >= vcs_range[3]
            bev_size = config['Global']['bev_size']
            self.crop = [int((vcs_range[1] - roi[1]) * bev_size[0] / (vcs_range[1] - vcs_range[3])),
                            int((vcs_range[3] - roi[3]) * bev_size[0] / (vcs_range[1] - vcs_range[3])),
                            int((vcs_range[0] - roi[0]) * bev_size[1] / (vcs_range[0] - vcs_range[2])),
                            int((vcs_range[2] - roi[2]) * bev_size[1] / (vcs_range[0] - vcs_range[2]))]
        else:
            self.crop = None
        d_model = head_config['d_model']
        output_channels = head_config['out_c']
        self.head_out_vismask = head_config['head_output_vismask']
        vismask_output_channels = head_config['vismask_out_c']
        self.head_out_height = head_config['head_output_height']
        height_output_channels = head_config['height_out_c']
        self.height_out_with_reg = head_config['height_out_with_reg']

        self.fs_out_layer = nn.Sequential(
            ConvModule2d(in_channels=d_model, out_channels=d_model,
                         kernel_size=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
            ConvModule2d(in_channels=d_model, out_channels=output_channels[0],
                         kernel_size=1)
        )

        if self.head_out_height:
            self.height_out_cls_layer = ConvModule2d(
                in_channels=d_model,
                out_channels=height_output_channels[0],
                kernel_size=1)
            if self.height_out_with_reg:
                assert len(height_output_channels) == 2
                self.height_out_reg_layer = ConvModule2d(
                    in_channels=d_model,
                    out_channels=height_output_channels[1],
                    kernel_size=1)

        if self.head_out_vismask:
            self.vismask_out_layer = ConvModule2d(
                in_channels=d_model,
                out_channels=vismask_output_channels[0],
                kernel_size=1)

        self.fs_feat_dequant = DeQuantStub()
        self.height_feat_dequant_cls = DeQuantStub()
        self.height_feat_dequant_reg = DeQuantStub()
        self.vismask_feat_dequant = DeQuantStub()

    def forward(self, data_dict, compile_model):
        bev = data_dict['bev_encoded_feature']
        if self.quant is not None:
            bev = self.quant(bev)
        if self.crop is not None:
            bev = bev[:, :, self.crop[0]:self.crop[1], self.crop[2]:self.crop[3]]
        fs_feat = self.fs_feat_dequant(self.fs_out_layer(bev))

        if self.head_out_height:
            height_feat_cls = self.height_feat_dequant_cls(self.height_out_cls_layer(bev))
            if self.height_out_with_reg:
                height_feat_reg = self.height_feat_dequant_reg(self.height_out_reg_layer(bev))
            else:
                height_feat_reg = None
        else:
            height_feat_cls = None
            height_feat_reg = None

        if self.head_out_vismask:
            vismask_feat = self.vismask_feat_dequant(self.vismask_out_layer(bev))
        else:
            vismask_feat = None

        features = [feat for feat in [fs_feat, height_feat_cls, height_feat_reg,
                                      vismask_feat] if feat is not None]
        if compile_model:
            outputs = [features]
        else:
            outputs = [torch.cat(features, dim=1)]
        
        if self.quant is not None:
            return outputs[-1]
        pred_dict = self.multi_layer_list_to_dict(outputs)
        if compile_model:
            return pred_dict
        return None, pred_dict, {}
