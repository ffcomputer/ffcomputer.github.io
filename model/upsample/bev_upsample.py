from torch import nn
import numpy as np
from model.backbone.base_henet_block import GroupDWCB
from model.base_module import BaseModule
from model.base_module import BilinearUpsample
from model.backbone.base_henet_block import ConvModule2d
from model.builder import BEVUPSAMPLE
from horizon_plugin_pytorch.quantization import QuantStub
from torch.quantization import DeQuantStub


@BEVUPSAMPLE.register()
class BevUpsample(BaseModule):
    def __init__(self, config):
        super().__init__()

        bev_upsample_config = config['BevUpsample']
        quant_input = bev_upsample_config.get("quant_input", False)
        dequant_output = bev_upsample_config.get("dequant_output", False)
        upsample_ratio = bev_upsample_config['upsample']
        assert upsample_ratio in [1, 2, 4, 8]
        d_model = bev_upsample_config['d_model']
        upsample_times = int(np.log2(upsample_ratio))
        upsample_module = []
        for _ in range(upsample_times):
            upsample_module.append(BilinearUpsample(True, d_model))
            upsample_module.append(
                GroupDWCB(
                    dim=d_model,
                    hidden_dim=d_model,
                    kernel_size=3,
                    act_layer="nn.ReLU"
                )
            )
        if 'output_dim' in config['BevUpsample'] and config['BevUpsample']['output_dim'] != d_model:
            upsample_module.append(
                ConvModule2d(in_channels=d_model,
                             out_channels=config['BevUpsample']['output_dim'],
                             kernel_size=1
                )
            )
        self.upsample_module = nn.Sequential(*upsample_module)
        self.init_weights()
        self.quant = QuantStub() if quant_input else None
        self.dequant = DeQuantStub() if dequant_output else None

    def init_weights(self):
        super().init_weights()
        for module in self.upsample_module.modules():
            if isinstance(module, BilinearUpsample):
                module.init_weights()

    def forward(self, x):
        if self.quant is not None:
            x = self.quant(x)
        if self.dequant is not None:
            return self.dequant(self.upsample_module(x))
        return self.upsample_module(x)
