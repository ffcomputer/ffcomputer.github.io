import math
import torch
import torch.nn as nn


class BaseModule(nn.Module):
    def __init__(self):
        super().__init__()

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, a=math.sqrt(5))
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    @staticmethod
    def multi_layer_list_to_dict(multi_layer_preds):
        preds_dict = {}
        for layer_idx in range(len(multi_layer_preds)):
            layer_key = 'layer_%d' % layer_idx
            preds_dict[layer_key] = multi_layer_preds[layer_idx]
        return preds_dict
    

class BilinearDownsample(nn.Module):
    def __init__(self, freeze, channels):
        super(BilinearDownsample, self).__init__()
        
        self.freeze = freeze
        self.channels = channels
        self.downsample = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=2,
            stride=2,
            padding=0,
            bias=False,
            groups=channels  # Depthwise convolution
        )
        
        self.init_weights()
        
    def init_weights(self):
        kernel = torch.ones(2, 2, dtype=torch.float) / 4.0
        weight = torch.zeros((self.channels, 1, 2, 2))
        for i in range(self.channels):
            weight[i, 0] = kernel
        
        with torch.no_grad():
            self.downsample.weight.copy_(weight)
        if self.freeze:
            self.downsample.weight.requires_grad = False
    
    def forward(self, x):
        return self.downsample(x)


class BilinearUpsample(nn.Module):
    def __init__(self, freeze, channels):
        super(BilinearUpsample, self).__init__()
        
        self.freeze = freeze
        self.channels = channels
        self.upsample = nn.ConvTranspose2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=4,
            stride=2,
            padding=1,
            bias=False,
            groups=channels  # Depthwise convolution
        )
        
        self.init_weights()
        
    def init_weights(self):
        kernel_size = 4
        factor = (kernel_size + 1) // 2
        center = factor - 0.5

        grid_y, grid_x = torch.meshgrid(torch.arange(kernel_size), torch.arange(kernel_size))
        kernel = (1 - torch.abs(grid_y - center) / factor) * \
                 (1 - torch.abs(grid_x - center) / factor)
        
        weight = torch.zeros((self.channels, 1, kernel_size, kernel_size))
        for i in range(self.channels):
            weight[i, 0] = kernel
        
        with torch.no_grad():
            self.upsample.weight.copy_(weight)
        if self.freeze:
            self.upsample.weight.requires_grad = False
    
    def forward(self, x):
        return self.upsample(x)
