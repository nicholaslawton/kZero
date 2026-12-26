"""State-dict checkpoint format shared by training, resume, and conversion.

Checkpoints are stored as plain CPU state dicts and loaded with
``torch.load(..., weights_only=True)``.  The canonical filename is
``network.state.pt``.
"""

import os
import tempfile
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn

CHECKPOINT_FILENAME = "network.state.pt"


def state_dict_to_cpu(network: nn.Module) -> OrderedDict[str, torch.Tensor]:
    state_dict = network.state_dict()
    result: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Unexpected non-tensor value for state_dict[{key!r}]: {type(value)!r}")
        result[key] = value.detach().to("cpu").contiguous().clone()
    return result


def save_state_dict(state_dict: OrderedDict[str, torch.Tensor], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        torch.save(state_dict, temp_path)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def load_state_dict(path: str | Path) -> OrderedDict[str, torch.Tensor]:
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict) or not all(isinstance(value, torch.Tensor) for value in state_dict.values()):
        raise ValueError(f"Checkpoint {path} does not contain a tensor state dict")
    return state_dict  # type: ignore[return-value]


def save_network_checkpoint(network: nn.Module, path: str | Path) -> OrderedDict[str, torch.Tensor]:
    state_dict = state_dict_to_cpu(network)
    if not state_dict:
        raise ValueError("Refusing to save an empty state dict")
    save_state_dict(state_dict, path)
    return state_dict


def load_network_checkpoint(network: nn.Module, path: str | Path) -> None:
    network.load_state_dict(load_state_dict(path), strict=True)
