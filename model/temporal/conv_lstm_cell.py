import torch
from torch import nn


class ConvLSTMCell(nn.Module):
    def __init__(self, in_c, hidden_c, kernel, stride):
        super().__init__()

        self.hidden_c = hidden_c
        self.sigmoid_fg = nn.Sigmoid()
        self.sigmoid_ig = nn.Sigmoid()
        self.sigmoid_og = nn.Sigmoid()
        self.sigmoid = nn.Sigmoid()

        self.tanh_gg = nn.Tanh()
        self.tanh_cs = nn.Tanh()
        padding = (kernel - 1) // 2

        self.conv = nn.Conv2d(in_channels=in_c + hidden_c,
                              out_channels=4 * hidden_c,
                              kernel_size=kernel,
                              stride=stride,
                              padding=padding)

        self.init_weights()

    def init_weights(self):
        nn.init.kaiming_normal_(self.conv.weight)
        if self.conv.bias is not None:
            nn.init.constant_(self.conv.bias, 0)

    def forward(self, x, prev_h, prev_c):
        combined_x = torch.cat((x, prev_h), 1)
        fg, ig, gg, og = torch.split(self.conv(combined_x), self.hidden_c, dim=1)

        fg = self.sigmoid_fg(fg)
        ig = self.sigmoid_ig(ig)
        gg = self.tanh_gg(gg)
        og = self.sigmoid_og(og)

        cs = fg * prev_c + ig * gg
        hs = og * self.tanh_cs(cs)
        return hs, cs
