import torch
from torch_geometric_temporal.nn.recurrent import TGAT


class FraudModel(torch.nn.Module):
    def __init__(self, node_features, out_channels):
        super().__init__()
        self.tgat = TGAT(in_channels=node_features, out_channels=out_channels)

    def forward(self, x, edge_index, edge_weight=None):
        return self.tgat(x, edge_index, edge_weight)
