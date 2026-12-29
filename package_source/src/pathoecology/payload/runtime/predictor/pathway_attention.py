"""Pathway and patch attention for the joint spatial and slide predictor.

The attention pattern and its source are documented in THIRD_PARTY.md.
"""
import torch
from torch import Tensor, nn


class _TokenExchange(nn.Module):
    """Attend over the observed token pairs without building a patch-by-patch matrix."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if heads <= 0 or width <= 0 or width % heads:
            raise ValueError("The embedding width must be a positive multiple of the head count.")
        self.heads = heads
        self.head_width = width // heads
        self.to_qkv = nn.Linear(width, 3 * width, bias=False)
        # The checkpoint stores one length-33 filter per head, spanning the token axis.
        self.res_conv = nn.Conv2d(heads, heads, (33, 1), padding=(16, 0), groups=heads, bias=False)

    def forward(self, tokens: Tensor, n_pathways: int) -> Tensor:
        projections = self.to_qkv(tokens).unflatten(-1, (3, self.heads, self.head_width))
        query, key, value = projections.permute(2, 0, 3, 1, 4).unbind(0)
        query = query * (self.head_width ** -0.5)
        pathway_keys = key[:, :, :n_pathways].transpose(-1, -2)
        patch_keys = key[:, :, n_pathways:].transpose(-1, -2)

        # A patch reads pathways only. A pathway reads both token sets with one
        # shared normalization. Keep the two products separate for reproducibility.
        patch_weights = (query[:, :, n_pathways:] @ pathway_keys).softmax(-1)
        patch_context = patch_weights @ value[:, :, :n_pathways]
        pathway_queries = query[:, :, :n_pathways]
        scores = torch.cat((pathway_queries @ pathway_keys, pathway_queries @ patch_keys), dim=-1)
        pathway_context = scores.softmax(-1) @ value
        context = torch.cat((pathway_context, patch_context), dim=2)
        return (context + self.res_conv(value)).transpose(1, 2).flatten(2)


class PathwayPatchAttention(nn.Module):
    """Return updated pathway and patch representations in their input order."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attn = _TokenExchange(width, heads)

    def forward(self, pathways: Tensor, patches: Tensor) -> tuple[Tensor, Tensor]:
        n = pathways.size(1)
        if n == 0:
            raise ValueError("Pathway attention needs at least one pathway.")
        tokens = self.norm(torch.cat((pathways, patches), dim=1))
        updated = self.attn(tokens, n)
        return updated[:, :n], updated[:, n:]
