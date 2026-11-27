"""LoRA weight parametrization from the paired clinical trainer."""

import math
import torch
from torch import nn
import torch.nn.utils.parametrize as parametrize


class LoRADelta(nn.Module):
    """Parametrization W -> W + scale * B @ A (B zero-initialised, so the start equals the pretrained W)."""

    def __init__(self, out_features: int, in_features: int, rank: int, alpha: float) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = float(alpha) / float(rank)

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight + self.scale * (self.B @ self.A).to(dtype=weight.dtype)


def add_lora(model: nn.Module, rank: int, alpha: float) -> list[str]:
    names = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            delta = LoRADelta(module.out_features, module.in_features, rank, alpha).to(
                device=module.weight.device, dtype=module.weight.dtype
            )
            parametrize.register_parametrization(module, "weight", delta)
            names.append(name)
    return names


def merge_lora(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.Linear) and parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
