from torch import nn
import copy
import torch.nn.functional as F
from model.base_module import BaseModule
from model.base_module import BilinearUpsample
from model.base_module import BilinearDownsample
from model.builder import NECK
from model.neck.fpn_layers import ConvBn
from model.backbone.base_henet_block import GroupDWCB
from model.builder import BACKBONE_OUT_CHANNELS_DICT
from torch.nn.quantized import FloatFunctional
from horizon_plugin_pytorch.quantization import QuantStub
from torch.quantization import DeQuantStub


class BiFPNBlock(nn.Module):
    def __init__(self, num_channel, num_input_levels, output_levels_index, with_bn):
        super(BiFPNBlock, self).__init__()
        self.top_down = nn.ModuleList(
            [ConvBn(num_channel, num_channel, 1, 1, 0, with_bn=with_bn) for _ in range(num_input_levels - 1)])
        self.num_input_levels = num_input_levels
        self.output_levels_index = output_levels_index
        self.max_output_level_index = max(output_levels_index)
        assert self.max_output_level_index < num_input_levels
        self.bottom_up = nn.ModuleList(
            [ConvBn(num_channel, num_channel, 1, 1, 0, with_bn=with_bn) for _ in range(self.max_output_level_index)])

        self.upsample = BilinearUpsample(True, num_channel)
        self.downsample = BilinearDownsample(True, num_channel)

        self.ff1 = FloatFunctional()
        self.ff2 = FloatFunctional()
        self.ff3 = FloatFunctional()
        self.deploy = False

    def set_qat_output(self):
        self.deploy = True
        self.upsample1 = copy.deepcopy(self.upsample)
        self.upsample2 = copy.deepcopy(self.upsample)
        self.upsample3 = copy.deepcopy(self.upsample)

    def forward(self, inputs):
        x = inputs[-1]
        top_down_features = [x]

        if self.deploy:
            x = self.ff1.add(inputs[2], self.upsample1(x))
        else:
            x = self.ff1.add(inputs[2], self.upsample(x))
        x = self.top_down[2](x)
        top_down_features.insert(0, x)

        if self.deploy:
            x = self.ff2.add(inputs[1], self.upsample2(x))
        else:
            x = self.ff2.add(inputs[1], self.upsample(x))
        x = self.top_down[1](x)
        top_down_features.insert(0, x)
        
        if self.deploy:
            x = self.ff3.add(inputs[0], self.upsample3(x))
        else:
            x = self.ff3.add(inputs[0], self.upsample(x))
        x = self.top_down[0](x)
        top_down_features.insert(0, x)

        x = top_down_features[0]
        bottom_up_features = [x]
        for i in range(1, self.max_output_level_index + 1):
            x = self.downsample(x)
            x = x + top_down_features[i] + inputs[i]
            x = self.bottom_up[i - 1](x)
            bottom_up_features.append(x)

        return [bottom_up_features[i] for i in self.output_levels_index]


@NECK.register()
class BiFPN(BaseModule):
    def __init__(self, config, group):
        super().__init__()

        neck_config = config['Neck'][group]
        output_channel = neck_config['output_channel']
        backbone_type = neck_config['backbone_type']
        dequant_output = neck_config.get('dequant_output', False)
        quant_input = neck_config.get('quant_input', False)
        input_channels = BACKBONE_OUT_CHANNELS_DICT[backbone_type]
        output_levels_index = neck_config['output_levels_index']
        num_input_levels = len(input_channels)
        self.with_p6 = True
        with_bn = True
        self.quant = QuantStub() if quant_input else None
        self.dequant = DeQuantStub() if dequant_output else None

        self.input_projections = nn.ModuleList(
            [ConvBn(input_channel, output_channel, 1, 1, 0, with_bn=with_bn) for input_channel in input_channels])
        if self.with_p6:
            input_channel = input_channels[-1]
            self.p6_projection = ConvBn(input_channel, output_channel, 3, 2, 1, with_bn=with_bn)
            num_input_levels += 1

        self.bifpn = BiFPNBlock(output_channel, num_input_levels, output_levels_index, with_bn)
        self.output_projections = nn.ModuleList([
            GroupDWCB(
                dim=output_channel,
                hidden_dim=output_channel,
                kernel_size=3,
                act_layer="nn.ReLU"
            ) for _ in range(len(output_levels_index))
        ])

        self.init_weights()

    def set_qat_output(self):
        self.bifpn.set_qat_output()

    def init_weights(self):
        super().init_weights()
        for module in self.bifpn.modules():
            if isinstance(module, BilinearUpsample):
                module.init_weights()
            if isinstance(module, BilinearDownsample):
                module.init_weights()

    def forward(self, x):
        if self.quant is not None:
            for idx, i  in enumerate(x):
                x[idx] = self.quant(i)
        
        proj_x = [self.input_projections[i](x[i]) for i in range(len(x))]
        if self.with_p6:
            proj_x.append(self.p6_projection(x[-1]))

        bifpn_output = self.bifpn(proj_x)
        output = [self.output_projections[i](bifpn_output[i]) for i in range(len(bifpn_output))]
        if self.dequant is not None:
            for idx, i  in enumerate(output):
                output[idx] = self.dequant(i)
        return output
