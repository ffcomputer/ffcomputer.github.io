from torch import nn
from model.base_module import BaseModule
from model.builder import BEVENCODER
from model.backbone.base_henet_block import GroupDWCB, ConvModule2d
from horizon_plugin_pytorch.quantization import QuantStub
from torch.quantization import DeQuantStub

@BEVENCODER.register()
class BevEncoder(BaseModule):
    def __init__(self, config):
        super().__init__()
        bev_encoder_config = config['BevEncoder']
        quant_input = bev_encoder_config.get("quant_input", False)
        dequant_output = bev_encoder_config.get("dequant_output", False)
        d_model = bev_encoder_config['d_model']
        if 'output_dim' in config['BevUpsample']:
            input_channel = config['BevUpsample']['output_dim']
        else:
            input_channel = config['BevUpsample']['d_model']
        if d_model != input_channel:
            self.bev_down_channel = ConvModule2d(in_channels=input_channel,
                                                 out_channels=d_model,
                                                 kernel_size=1)
        else:
            self.bev_down_channel = None
        self.bev_encoder = nn.Sequential(
            GroupDWCB(
                dim=d_model,
                hidden_dim=d_model,
                kernel_size=3,
                act_layer="nn.ReLU"
            ),
            GroupDWCB(
                dim=d_model,
                hidden_dim=d_model,
                kernel_size=3,
                act_layer="nn.ReLU"
            ),
            GroupDWCB(
                dim=d_model,
                hidden_dim=d_model,
                kernel_size=3,
                act_layer="nn.ReLU"
            )
        )
        self.quant = QuantStub() if quant_input else None
        self.dequant = DeQuantStub() if dequant_output else None

    def forward(self, x):
        if self.quant is not None:
            x = self.quant(x)
        if self.bev_down_channel is not None:
            x = self.bev_down_channel(x)
        if self.dequant is not None:
            return self.dequant(self.bev_encoder(x))
        return self.bev_encoder(x)
