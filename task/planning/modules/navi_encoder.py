from torch import nn

from task.planning.modules.layers import PointAggregateBlock


class NaviNet(nn.Module):
    def __init__(self, in_size=3, hidden_size=128, dropout=0.1):
        super(NaviNet, self).__init__()

        self.proj = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(inplace=True),
        )
        self.aggre1 = PointAggregateBlock(
            hidden_size=hidden_size, aggre_out=False, dropout=dropout
        )
        self.aggre2 = PointAggregateBlock(
            hidden_size=hidden_size, aggre_out=True, dropout=dropout
        )

    def forward(self, feats):
        x = self.proj(feats)
        x = self.aggre1(x)
        x = self.aggre2(x)
        return x
