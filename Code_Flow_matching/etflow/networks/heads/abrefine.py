"""ABRefine SO(2) graph attention output head: spherical latents -> [N,3]."""
import torch
from torch import nn

from etflow.networks.representations.abrefine_ops.so3 import checkpoint_so3


class ABRefineVectorHead(nn.Module):
    def __init__(self, attention, checkpoint_attention=False):
        super().__init__()
        self.attention = attention
        self.checkpoint_attention = checkpoint_attention

    def forward(self, context, z):
        spherical, edge_features, edge_index = context
        if self.checkpoint_attention and self.training and torch.is_grad_enabled():
            result = checkpoint_so3(self.attention, spherical, self.attention.SO3_rotation,
                                    z, edge_features, edge_index)
        else:
            result = self.attention(spherical, z, edge_features, edge_index)
        return result.embedding[:, 1:4, 0]
