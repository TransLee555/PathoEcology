"""Check the pathway attention pattern using a small dense reference."""
from pathlib import Path
import sys
import unittest

import torch

RUNTIME = Path(__file__).resolve().parents[1] / "package_source/src/pathoecology/payload/runtime"
sys.path.insert(0, str(RUNTIME))
from experiments.bowel_baseline.pathway_attention import PathwayPatchAttention


class PathwayAttentionTests(unittest.TestCase):
    def test_attention_against_dense_mask(self):
        # A dense mask is convenient here. The workbench avoids its quadratic cost.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            layer = PathwayPatchAttention(12, 3).double()
            for n, m in ((5, 2), (1, 8), (7, 1), (3, 0)):
                with self.subTest(pathways=n, patches=m):
                    tokens = torch.randn(2, n + m, 12, dtype=torch.float64, requires_grad=True)
                    actual = torch.cat(layer(tokens[:, :n], tokens[:, n:]), dim=1)
                    projected = layer.attn.to_qkv(layer.norm(tokens))
                    q, k, v = [x.view(2, n + m, 3, 4).transpose(1, 2)
                               for x in projected.chunk(3, dim=-1)]
                    logits = (q @ k.transpose(-1, -2)) / 2
                    logits[:, :, n:, n:] = -torch.inf
                    dense = logits.softmax(dim=-1) @ v + layer.attn.res_conv(v)
                    expected = dense.transpose(1, 2).reshape_as(tokens)
                    torch.testing.assert_close(actual, expected)
                    delta = torch.randn_like(tokens)
                    inputs = (tokens, *layer.parameters())
                    observed_grads = torch.autograd.grad(actual, inputs, delta)
                    expected_grads = torch.autograd.grad(expected, inputs, delta)
                    torch.testing.assert_close(observed_grads, expected_grads)

    def test_checkpoint_parameters(self):
        shapes = {name: tuple(t.shape) for name, t in PathwayPatchAttention(384, 8).state_dict().items()}
        self.assertEqual(shapes, {
            "norm.weight": (384,), "norm.bias": (384,),
            "attn.to_qkv.weight": (1152, 384), "attn.res_conv.weight": (8, 1, 33, 1),
        })

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            PathwayPatchAttention(12, 5)
        with self.assertRaises(ValueError):
            PathwayPatchAttention(12, 3)(torch.empty(2, 0, 12), torch.randn(2, 4, 12))


if __name__ == "__main__":
    unittest.main()
