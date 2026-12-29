from __future__ import annotations

from typing import Any, Dict, List

import torch


def collate_graph_batch(batch):
    return [item for item in batch if item is not None]


def _flatten_sample_batch(batch: Any) -> List[Dict[str, torch.Tensor]]:
    if batch is None:
        return []
    if isinstance(batch, dict):
        return [batch]
    return [item for item in batch if item]
