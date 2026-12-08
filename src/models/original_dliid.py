"""Faithful PyTorch reconstruction of the Khan et al. (2025) DL-IID architecture.

Supports two modes:
- `original_double_softmax=True`: Exact architectural match to `ahwarkhan/DL-IID`
  where `forward()` returns `Softmax(logits)` prior to `nn.CrossEntropyLoss`.
- `original_double_softmax=False`: Clean logit output for mathematically proper
  `CrossEntropyLoss` optimization and calibrated softmax probabilities.
"""

from __future__ import annotations

import copy
import io
import os
import tempfile
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.reproducibility import configure_quantization_engine


class DNNBiLSTM(nn.Module):
    """Hybrid DNN-BiLSTM (DLB) architecture from Khan et al. (IEEE Access, 2025).

    Architecture (Table 5 & ahwarkhan/DL-IID):
        FC(input_size -> 128) -> ReLU
        FC(128 -> 64) -> ReLU
        Unsqueeze(dim=1) -> (batch, 1, 64)
        BiLSTM(input_size=64, hidden_size=64, num_layers=1, bidirectional=True) -> (batch, 1, 128)
        Select last step [:, -1, :] -> (batch, 128)
        FC(128 -> output_size)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        lstm_layers: int = 1,
        output_size: int = 2,
        dropout: float = 0.0,
        original_double_softmax: bool = False,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers
        self.output_size = output_size
        self.original_double_softmax = original_double_softmax

        self.fc1 = nn.Linear(input_size, 128)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.fc3 = nn.Linear(hidden_size * 2, output_size)
        self.softmax = nn.Softmax(dim=1)

    def extract_representation(self, x: torch.Tensor) -> torch.Tensor:
        """Return penultimate 128-dim BiLSTM representation for drift monitoring."""
        x = x.float()
        x = self.drop1(self.relu1(self.fc1(x)))
        x = self.drop2(self.relu2(self.fc2(x)))
        x = x.unsqueeze(1)
        lstm_out, _ = self.lstm(x)
        return lstm_out[:, -1, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rep = self.extract_representation(x)
        logits = self.fc3(rep)
        if self.original_double_softmax:
            return self.softmax(logits)
        return logits

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray | torch.Tensor) -> np.ndarray:
        """Return calibrated class probabilities (compatible with LIME/SHAP)."""
        self.eval()
        t = torch.as_tensor(x, dtype=torch.float32)
        out = self.forward(t)
        if self.original_double_softmax:
            # Output is already softmax probabilities (avoid original double-softmax bug unless requested)
            return out.cpu().numpy()
        return F.softmax(out, dim=1).cpu().numpy()


def quantize_dliid_dynamic(
    model: nn.Module,
    quantize_linear: bool = False,
) -> nn.Module:
    """Apply PyTorch post-training INT8 dynamic quantization on CPU.

    Matches Khan et al. (2025) (`{nn.LSTM}`) by default, with optional
    `{nn.LSTM, nn.Linear}` mode for even smaller edge footprints.
    """
    configure_quantization_engine()
    cpu_model = copy.deepcopy(model).cpu().eval()
    target_layers: set[type[nn.Module]] = {nn.LSTM, nn.Linear} if quantize_linear else {nn.LSTM}
    return torch.ao.quantization.quantize_dynamic(
        cpu_model,
        target_layers,
        dtype=torch.qint8,
    )


def measure_model_size_kb(model: nn.Module) -> float:
    """Measure serialized PyTorch state_dict size on disk in KB (matching Khan et al.)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1024.0


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in an FP32 model."""
    return sum(p.numel() for p in model.parameters())
