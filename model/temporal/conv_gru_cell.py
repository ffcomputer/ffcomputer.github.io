import torch
from torch import nn
import torch.nn.functional as F

class ConvGRUCell(nn.Module):
    def __init__(self, in_c, hidden_c, kernel=3, stride=1):
        super().__init__()
        padding = (kernel - 1) // 2
        self.convz = nn.Conv2d(in_c + hidden_c, 
            hidden_c, kernel_size=kernel, stride=stride, padding=padding, bias=False)
        self.convr = nn.Conv2d(in_c + hidden_c, 
            hidden_c, kernel_size=kernel, stride=stride, padding=padding, bias=False)
        self.convq = nn.Conv2d(in_c + hidden_c, 
            hidden_c, kernel_size=kernel, stride=stride, padding=padding, bias=False)
        self.ln = nn.LayerNorm(hidden_c)
        self.zero_out = nn.Conv2d(hidden_c, hidden_c, 1, 1, bias=True)
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
        nn.init.zeros_(self.zero_out.weight)
        nn.init.zeros_(self.zero_out.bias)

    def forward(self, x, prev_h):
        combined_x = torch.cat([x, prev_h], dim=1)
        z = torch.sigmoid(self.convz(combined_x))
        r = torch.sigmoid(self.convr(combined_x))
        new_x = torch.cat([x, r * prev_h], dim=1)
        q = torch.tanh(self.convq(new_x))

        out = (1 - z) * prev_h + z * q
        out = self.ln(out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        out = self.zero_out(out)
        out = out + x
        return out
