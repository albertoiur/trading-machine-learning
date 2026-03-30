"""
LSTM opcional: previsão de regime/volatilidade (PyTorch).
Arquitetura: LSTM -> Dense -> Output.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from models.base_model import BaseModel

logger = logging.getLogger(__name__)


class LSTMModel(BaseModel):
    """
    LSTM simples para prever regime ou volatilidade futura.
    Input: sequência de features (janela temporal). Output: classe ou valor.
    """

    def __init__(
        self,
        input_size: int = 10,
        hidden_size: int = 32,
        num_layers: int = 2,
        output_size: int = 1,
        sequence_length: int = 20,
        dropout: float = 0.2,
        max_epochs: int = 50,
        lr: float = 1e-3,
        device: Optional[str] = None,
    ):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.sequence_length = sequence_length
        self.dropout = dropout
        self.max_epochs = max_epochs
        self.lr = lr
        self.device = device
        self.model: Any = None
        self.feature_names_: Optional[list[str]] = None
        self.scaler_mean: Optional[np.ndarray] = None
        self.scaler_std: Optional[np.ndarray] = None

    def _get_device(self) -> str:
        if self.device:
            return self.device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        **kwargs: Any,
    ) -> None:
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
        except ImportError:
            raise ImportError("Instale PyTorch: pip install torch")

        self.feature_names_ = list(X_train.columns)
        F = len(self.feature_names_)
        self.input_size = F
        seq_len = self.sequence_length
        X = X_train.values.astype(np.float32)
        y = y_train.values.astype(np.float32).reshape(-1, 1)
        # Normalizar
        self.scaler_mean = np.nanmean(X, axis=0)
        self.scaler_std = np.nanstd(X, axis=0) + 1e-8
        X = (X - self.scaler_mean) / self.scaler_std
        X = np.nan_to_num(X, nan=0.0)
        # Criar sequências
        X_seq, y_seq = [], []
        for i in range(seq_len, len(X)):
            X_seq.append(X[i - seq_len:i])
            y_seq.append(y[i])
        X_seq = np.stack(X_seq).astype(np.float32)
        y_seq = np.stack(y_seq).astype(np.float32)
        device = self._get_device()
        t_X = torch.tensor(X_seq)
        t_y = torch.tensor(y_seq)
        dataset = TensorDataset(t_X, t_y)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)

        H, L, out_sz = self.hidden_size, self.num_layers, self.output_size
        drop = self.dropout if L > 1 else 0

        class _LSTM(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(F, H, L, batch_first=True, dropout=drop)
                self.fc = nn.Linear(H, out_sz)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1])

        self.model = _LSTM().to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        self.model.train()
        for _ in range(self.max_epochs):
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                optimizer.zero_grad()
                loss = criterion(self.model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
        logger.info("LSTM treinado (%d epochs).", self.max_epochs)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Modelo não treinado.")
        try:
            import torch
        except ImportError:
            raise ImportError("PyTorch não instalado")
        X = X[self.feature_names_] if self.feature_names_ else X
        X = (X.values.astype(np.float32) - self.scaler_mean) / self.scaler_std
        X = np.nan_to_num(X, nan=0.0)
        seq_len = self.sequence_length
        if len(X) < seq_len:
            return np.zeros(len(X))
        X_seq = np.stack([X[i - seq_len:i] for i in range(seq_len, len(X) + 1)])
        if len(X_seq) == 0:
            return np.zeros(len(X))
        # Última janela para cada passo: alinhar com índice original
        preds = []
        device = self._get_device()
        self.model.eval()
        with torch.no_grad():
            for i in range(seq_len, len(X) + 1):
                seq = X[i - seq_len:i].astype(np.float32)
                t = torch.tensor(seq[np.newaxis]).to(device)
                p = self.model(t).cpu().numpy().ravel()
                preds.append(p[0])
        # Preencher início com NaN ou primeira pred
        prefix = [preds[0]] * (seq_len - 1) if preds else []
        return np.array(prefix + preds)[: len(X)]

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        import joblib
        import torch
        joblib.dump({
            "state_dict": self.model.state_dict() if self.model is not None else None,
            "feature_names": self.feature_names_,
            "scaler_mean": self.scaler_mean,
            "scaler_std": self.scaler_std,
            "config": {
                "input_size": self.input_size,
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
                "output_size": self.output_size,
                "sequence_length": self.sequence_length,
            },
        }, path)

    @classmethod
    def load(cls, path: Path | str) -> "LSTMModel":
        import joblib
        obj = joblib.load(path)
        cfg = obj.get("config", {})
        m = cls(
            input_size=cfg.get("input_size", 10),
            hidden_size=cfg.get("hidden_size", 32),
            num_layers=cfg.get("num_layers", 2),
            output_size=cfg.get("output_size", 1),
            sequence_length=cfg.get("sequence_length", 20),
        )
        m.feature_names_ = obj.get("feature_names")
        m.scaler_mean = obj.get("scaler_mean")
        m.scaler_std = obj.get("scaler_std")
        if obj.get("state_dict") is not None:
            import torch
            import torch.nn as nn
            F = cfg.get("input_size", 10)
            class _LSTM(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.lstm = nn.LSTM(F, m.hidden_size, m.num_layers, batch_first=True, dropout=m.dropout if m.num_layers > 1 else 0)
                    self.fc = nn.Linear(m.hidden_size, m.output_size)
                def forward(self, x):
                    out, _ = self.lstm(x)
                    return self.fc(out[:, -1])
            m.model = _LSTM()
            m.model.load_state_dict(obj["state_dict"])
        return m
