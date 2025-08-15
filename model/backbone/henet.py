import os
import logging
import torch
import torch.nn as nn
from util.config_util import load_yaml
from typing import Sequence, Tuple
from model.base_module import BaseModule
from model.builder import BACKBONE
from model.backbone.base_henet_block import BasicHENetStageBlock, S2DDown, ConvModule2d
import horizon_plugin_pytorch.nn as hnn
from horizon_plugin_pytorch.quantization import QuantStub
from torch.quantization import DeQuantStub


class UpdateHeNet(BaseModule):
    def __init__(
            self,
            in_channels: int,
            block_nums: Tuple[int],
            embed_dims: Tuple[int],
            attention_block_num: Tuple[int],
            mlp_ratios: Tuple[int] = (2, 2, 2, 2),
            mlp_ratio_attn: int = 2,
            act_layer: Tuple[str] = ("nn.ReLU", "nn.ReLU", "nn.ReLU", "nn.ReLU"),
            use_layer_scale: Tuple[bool] = (True, True, True, True),
            layer_scale_init_value: float = 1e-5,
            num_classes: int = 1000,
            flat_output: bool = True,
            extra_act: Tuple[bool] = (False, False, False, False),
            final_expand_channel: int = 0,
            feature_mix_channel: int = 0,
            block_cls: Tuple[str] = ("DWCB", "DWCB", "DWCB", "DWCB"),
            down_cls: Tuple[str] = ("S2DDown", "S2DDown", "S2DDown", "None"),
            patch_embed: str = "origin",
            quant_input: bool = True,
            stage_out_norm: bool = False,
    ):
        super().__init__()

        self.final_expand_channel = final_expand_channel
        self.feature_mix_channel = feature_mix_channel
        self.stage_out_norm = stage_out_norm

        self.block_cls = block_cls
        self.flat_output = flat_output

        if patch_embed in ["origin"]:
            self.patch_embed = nn.Sequential(
                ConvModule2d(
                    in_channels,
                    embed_dims[0] // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    norm_layer=nn.BatchNorm2d(embed_dims[0] // 2),
                    act_layer=nn.ReLU(),
                ),
                ConvModule2d(
                    embed_dims[0] // 2,
                    embed_dims[0],
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    norm_layer=nn.BatchNorm2d(embed_dims[0]),
                    act_layer=nn.ReLU(),
                ),
            )
        elif patch_embed in ["conv_k5_s4"]:
            self.patch_embed = nn.Sequential(
                ConvModule2d(
                    in_channels,
                    embed_dims[0],
                    kernel_size=5,
                    stride=4,
                    padding=2,
                    norm_layer=nn.BatchNorm2d(embed_dims[0]),
                    act_layer=nn.ReLU(),
                ),
            )
        elif patch_embed in ["conv_4_s4"]:
            self.patch_embed = nn.Sequential(
                ConvModule2d(
                    in_channels,
                    embed_dims[0],
                    kernel_size=4,
                    stride=4,
                    padding=0,
                    norm_layer=nn.BatchNorm2d(embed_dims[0]),
                    act_layer=nn.ReLU(),
                ),
            )

        stages = []
        downsample_block = []
        for block_idx, block_num in enumerate(block_nums):
            stages.append(
                BasicHENetStageBlock(
                    in_dim=embed_dims[block_idx],
                    block_num=block_num,
                    attention_block_num=attention_block_num[block_idx],
                    mlp_ratio=mlp_ratios[block_idx],
                    mlp_ratio_attn=mlp_ratio_attn,
                    act_layer=act_layer[block_idx],
                    use_layer_scale=use_layer_scale[block_idx],
                    layer_scale_init_value=layer_scale_init_value,
                    extra_act=extra_act[block_idx],
                    block_cls=block_cls[block_idx],
                )
            )
            if block_idx < len(block_nums) - 1:
                assert eval(down_cls[block_idx]) in [S2DDown], down_cls[
                    block_idx
                ]
                downsample_block.append(
                    eval(down_cls[block_idx])(
                        patch_size=2,
                        in_dim=embed_dims[block_idx],
                        out_dim=embed_dims[block_idx + 1],
                    )
                )
        self.stages = nn.ModuleList(stages)
        self.downsample_block = nn.ModuleList(downsample_block)

        stage_norm = []
        for embed_dim in embed_dims:
            if self.stage_out_norm is True:
                stage_norm.append(nn.BatchNorm2d(embed_dim))
            else:
                stage_norm.append(nn.Identity())
        self.stage_norm = nn.ModuleList(stage_norm)
        self.quant = QuantStub() if quant_input else None

    def forward(self, x):
        if self.quant is not None:
            x = self.quant(x)
        if isinstance(x, Sequence) and len(x) == 1:
            x = x[0]

        x = self.patch_embed(x)
        outs = []
        for idx in range(len(self.stages)):
            x = self.stages[idx](x)
            if idx > 0:
                x_normed = self.stage_norm[idx - 1](x)
                outs.append(x_normed)
            if idx < len(self.stages) - 1:
                x = self.downsample_block[idx](x)

        return outs


@BACKBONE.register()
class HeNet(BaseModule):
    def __init__(self, config, group):
        super().__init__()

        backbone_config = config['Backbone'][group]
        backbone_sub_type = backbone_config['sub_type']
        config_dir = os.path.abspath(os.path.dirname(__file__))
        self.config = load_yaml(
            os.path.join(config_dir, f'dds_baselines/henet/{backbone_sub_type}.yaml'))
        self.truck = UpdateHeNet(**self.config['HENET'])
        # load pretrained weight
        self.load_pretrain()
        # only 3 stages used by fpn, del to avoid unused parameter
        del self.truck.stage_norm[0]
        self.dequant_output = backbone_config.get('dequant_output', False)
        self.dequant = DeQuantStub() if self.dequant_output else None


    def load_pretrain(self):
        state_dict = torch.load(self.config['WEIGHTS_FILE'], map_location='cpu')['state_dict']
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = '.'.join(key.split('.')[1:])
            new_state_dict[new_key] = value
        missing_keys, unexpected_keys = self.truck.load_state_dict(new_state_dict, strict=False)
        if missing_keys:
            logging.warning(f"\n{'*' * 100} \n Missing keys: {missing_keys} \n{'*' * 100}")
        if unexpected_keys:
            logging.warning(f"\n{'*' * 100} \n Unexpected keys: {unexpected_keys} \n{'*' * 100}")

    def forward(self, x):
        if self.dequant_output:
            output = []
            for i in self.truck(x):
                output.append(self.dequant(i))
            return output
        else:
            return self.truck(x)
