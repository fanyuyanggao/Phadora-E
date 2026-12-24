"""Subset-lattice encoder.

Every sub-alloy of the query (pairs, triples, ...) gets a hidden state built from the states
of its parents, i.e. the same sub-alloy with one element removed.  The state of the complete
composition, plus a learned unary mixture, gives C11, C12 and C44.
"""
from __future__ import annotations

import functools
import itertools

import numpy as np
import torch
from torch import nn

from .descriptors import PROPERTIES, BaseFeatures

MAX_ELEMENTS = 8


@functools.lru_cache(maxsize=None)
def _lattice(n: int, device: str):
    """Subsets of size k = 2..n and the positions of their parents in level k-1."""
    levels, previous = [], [(i,) for i in range(n)]
    for k in range(2, n + 1):
        subsets = list(itertools.combinations(range(n), k))
        position = {s: i for i, s in enumerate(previous)}
        parents = [[position[s[:j] + s[j + 1:]] for j in range(k)] for s in subsets]
        levels.append((k, torch.tensor(subsets, device=device), torch.tensor(parents, device=device)))
        previous = subsets
    return levels


class SubsetEncoder(nn.Module):
    def __init__(self, features: BaseFeatures, width: int):
        super().__init__()
        self.register_buffer("physical", torch.as_tensor(np.array(features.physical), dtype=torch.float32))
        self.register_buffer("seen", torch.tensor([e in features.seen for e in features.elements], dtype=torch.float32))
        self.property_net = nn.Sequential(nn.Linear(2 * len(PROPERTIES), width), nn.GELU(), nn.Linear(width, width))
        self.element_bias = nn.Embedding(len(features.elements), width)
        nn.init.zeros_(self.element_bias.weight)
        self.message = nn.Sequential(nn.Linear(width * 3, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        self.norm = nn.LayerNorm(width)
        self.unary_head = nn.Linear(width + 7, 3)

    def forward(self, ids, x, conditions):
        n = x.shape[1]
        if n > MAX_ELEMENTS:
            raise ValueError(f"The encoder supports at most {MAX_ELEMENTS} elements per sub-alloy")
        e = self.property_net(self.physical[ids]) + self.element_bias(ids) * self.seen[ids, None]
        repeated = conditions[:, None, :].expand(-1, n, -1)
        unary = (self.unary_head(torch.cat([e, repeated], -1)) * x[..., None]).sum(1)
        count = (x > 0).sum(1)
        state = e * (x > 0)[..., None]
        root = state[:, 0] * (count == 1).to(x.dtype)[:, None]
        for k, subsets, parents in _lattice(n, str(x.device)):
            local = x[:, subsets]
            mass = local.sum(-1, keepdim=True)
            p = local / mass.clamp_min(1e-20)
            present = (local > 0).all(-1)
            members = e[:, subsets]
            mean = (members * p[..., None]).sum(-2)
            spread = torch.sqrt(((members - mean[..., None, :]).square() * p[..., None]).sum(-2) + 1e-8)
            weight = (mass - local) / ((k - 1) * mass).clamp_min(1e-20)
            parent = (state[:, parents] * weight[..., None]).sum(-2)
            mixing = 2 * (1 - p.square().sum(-1))
            update = self.message(torch.cat([mean, spread, parent], -1))
            state = self.norm(parent + mixing[..., None] * update) * present[..., None]
            root = root + state[:, 0] * (count == k)[:, None]
        return root, unary


class EncoderNet(nn.Module):
    def __init__(self, features: BaseFeatures, width: int):
        super().__init__()
        self.width = width
        self.encoder = SubsetEncoder(features, width)
        self.head = nn.Sequential(nn.Linear(width + 7, width), nn.GELU(), nn.Linear(width, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, ids, x, conditions):
        root, unary = self.encoder(ids, x, conditions)
        mixing = 2 * (1 - x.square().sum(-1))
        return unary + mixing[:, None] * self.head(torch.cat([root, conditions], -1))


class Encoder:
    """A trained network together with the scaling of its inputs and outputs."""

    def __init__(self, features: BaseFeatures, net: EncoderNet, max_order: int, device="cpu"):
        self.features, self.max_order, self.device = features, int(max_order), str(device)
        self.net = net.to(self.device).eval()

    @staticmethod
    def _tensors(features, rows, device):
        n = max(r.order for r in rows)
        ids = np.zeros((len(rows), n), dtype=np.int64)
        x = np.zeros((len(rows), n), dtype=np.float32)
        for i, row in enumerate(rows):
            for j, (element, amount) in enumerate(row.composition.items()):
                ids[i, j], x[i, j] = features.index[element], amount
        conditions = np.array([features.conditions(r) for r in rows], dtype=np.float32)
        return tuple(torch.as_tensor(a, device=device) for a in (ids, x, conditions))

    @classmethod
    def fit(cls, rows, weights, seed, width=32, epochs=60, batch_size=256, learning_rate=1e-3,
            weight_decay=1e-4, device="cpu", on_epoch=None) -> "Encoder":
        features = BaseFeatures.fit(rows)
        torch.manual_seed(seed)
        net = EncoderNet(features, width).to(device)
        inputs = cls._tensors(features, rows, device)
        y = torch.as_tensor(features.scale_targets([r.y for r in rows]), dtype=torch.float32, device=device)
        w = torch.as_tensor(weights, dtype=torch.float32, device=device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=weight_decay)
        rng = np.random.default_rng(seed)
        net.train()
        for epoch in range(epochs):
            order = rng.permutation(len(rows))
            total = 0.0
            for start in range(0, len(rows), batch_size):
                ix = torch.as_tensor(order[start:start + batch_size], device=device)
                error = (net(*(t[ix] for t in inputs)) - y[ix]).square().mean(-1)
                loss = (w[ix] * error).sum() / w[ix].sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError("The encoder loss is not finite; check the training labels")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()
                total += float(loss.detach()) * len(ix)
            if on_epoch:
                on_epoch(epoch + 1, epochs, total / len(rows))
        return cls(features, net, max(r.order for r in rows), device)

    @torch.no_grad()
    def predict(self, rows) -> np.ndarray:
        # Rows of equal size are evaluated together: no padding, far fewer subsets.
        out = np.empty((len(rows), 3))
        by_order = {}
        for i, row in enumerate(rows):
            by_order.setdefault(row.order, []).append(i)
        for positions in by_order.values():
            for start in range(0, len(positions), 1024):
                part = positions[start:start + 1024]
                z = self.net(*self._tensors(self.features, [rows[i] for i in part], self.device))
                out[part] = z.cpu().numpy()
        return self.features.unscale_targets(out)

    def state(self) -> dict:
        arrays = {"feature." + k: v for k, v in self.features.state().items()}
        arrays.update({"net." + k: v.detach().cpu().numpy() for k, v in self.net.state_dict().items()})
        return arrays

    @classmethod
    def from_state(cls, arrays, seen, width, max_order, device="cpu") -> "Encoder":
        features = BaseFeatures(seen=seen, **{k[8:]: v for k, v in arrays.items() if k.startswith("feature.")})
        net = EncoderNet(features, width)
        net.load_state_dict({k[4:]: torch.from_numpy(np.array(v)) for k, v in arrays.items() if k.startswith("net.")})
        return cls(features, net, max_order, device)
