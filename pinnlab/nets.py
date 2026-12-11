"""Fully connected network used by every PINN and by the data-only regression baseline."""
from __future__ import annotations

import torch
import torch.nn as nn

ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid, "silu": nn.SiLU}


class MLP(nn.Module):
    """Feed-forward network: `hidden_layers` hidden layers of `width` neurons with the chosen activation."""

    def __init__(self, in_dim: int, out_dim: int, hidden_layers: int = 4, width: int = 50,
                 activation: str = "tanh"):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation '{activation}', choose from {list(ACTIVATIONS)}")
        dims = [in_dim] + [width] * hidden_layers + [out_dim]
        layers: list[nn.Module] = []
        gain = nn.init.calculate_gain(activation) if activation in ("tanh", "relu") else 1.0
        for i in range(len(dims) - 1):
            lin = nn.Linear(dims[i], dims[i + 1])
            nn.init.xavier_normal_(lin.weight, gain=gain)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            if i < len(dims) - 2:
                layers.append(ACTIVATIONS[activation]())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """d(sum(outputs))/d(inputs) keeping the graph. Returns zeros when outputs do not depend on inputs.

    The 'unused' case happens for the second derivative of a ReLU network, which is identically zero.
    """
    g = torch.autograd.grad(outputs.sum(), inputs, create_graph=True, allow_unused=True)[0]
    return torch.zeros_like(inputs) if g is None else g
