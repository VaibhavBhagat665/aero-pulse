"""TCN-BiLSTM deep model for temporal RUL prediction."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import structlog
from typing import Optional, Tuple

logger = structlog.get_logger()


class TemporalBlock(nn.Module):
    """Temporal convolutional block with residual connection."""

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(
            n_inputs,
            n_outputs,
            kernel_size,
            padding=(kernel_size - 1) * dilation,
            dilation=dilation,
        )
        self.conv2 = nn.Conv1d(
            n_outputs,
            n_outputs,
            kernel_size,
            padding=(kernel_size - 1) * dilation,
            dilation=dilation,
        )
        self.weight_norm1 = nn.utils.weight_norm(self.conv1)
        self.weight_norm2 = nn.utils.weight_norm(self.conv2)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        
        # Residual connection
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None

    def forward(self, x):
        # Causal convolution (remove future padding)
        out = self.weight_norm1(x)
        out = out[:, :, :x.size(2)]  # Causal truncation
        out = self.relu(out)
        out = self.dropout(out)
        
        out = self.weight_norm2(out)
        out = out[:, :, :x.size(2)]
        out = self.relu(out)
        out = self.dropout(out)
        
        # Residual
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCN_BiLSTM(nn.Module):
    """TCN-BiLSTM model for RUL prediction."""

    def __init__(
        self,
        input_dim: int,
        tcn_channels: int = 64,
        tcn_kernel: int = 3,
        tcn_dilations: list = [1, 2, 4],
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        mlp_hidden: list = [64, 32],
        dropout: float = 0.2,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        
        # TCN blocks
        self.tcn_blocks = nn.ModuleList()
        in_channels = input_dim
        for dilation in tcn_dilations:
            self.tcn_blocks.append(
                TemporalBlock(
                    in_channels,
                    tcn_channels,
                    tcn_kernel,
                    dilation,
                    dropout,
                )
            )
            in_channels = tcn_channels
        
        # BiLSTM
        self.lstm = nn.LSTM(
            tcn_channels,
            lstm_hidden,
            lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0,
        )
        
        # Attention
        self.attention = nn.Linear(lstm_hidden * 2, 1)
        
        # MLP head
        mlp_layers = []
        in_dim = lstm_hidden * 2
        for hidden_dim in mlp_hidden:
            mlp_layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim
        mlp_layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, x):
        """Forward pass.

        Args:
            x: (batch, seq_len, input_dim)

        Returns:
            RUL predictions (batch, 1)
        """
        # TCN expects (batch, channels, seq_len)
        x = x.transpose(1, 2)
        
        # TCN blocks
        for block in self.tcn_blocks:
            x = block(x)
        
        # Back to (batch, seq_len, channels)
        x = x.transpose(1, 2)
        
        # BiLSTM
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, lstm_hidden * 2)
        
        # Temporal attention
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)  # (batch, seq_len, 1)
        context = torch.sum(attn_weights * lstm_out, dim=1)  # (batch, lstm_hidden * 2)
        
        # MLP head
        out = self.mlp(context)  # (batch, 1)
        
        # Scale output (multiply by 125 for RUL range)
        out = out * 125
        
        return out.squeeze(-1)


class PHMLoss(nn.Module):
    """PHM asymmetric loss for PyTorch."""

    def __init__(self, early_alpha: float = 13, late_alpha: float = 10):
        super().__init__()
        self.early_alpha = early_alpha
        self.late_alpha = late_alpha

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        d = y_pred - y_true
        d = torch.clamp(d, -60, 60)
        
        # PHM loss
        loss = torch.where(
            d < 0,
            torch.exp(-d / self.early_alpha) - 1,
            torch.exp(d / self.late_alpha) - 1,
        )
        
        return loss.mean()


class TCN_BiLSTM_Trainer:
    """Trainer for TCN-BiLSTM model."""

    def __init__(
        self,
        model: TCN_BiLSTM,
        learning_rate: float = 0.001,
        device: str = "cpu",
        phm_weight: float = 0.7,
    ):
        self.model = model.to(device)
        self.device = device
        self.phm_weight = phm_weight
        
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        self.phm_loss = PHMLoss()
        self.huber_loss = nn.HuberLoss()
        
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            self.optimizer.zero_grad()
            
            y_pred = self.model(X_batch)
            
            # Mixed loss: PHM + Huber for stability
            loss = (
                self.phm_weight * self.phm_loss(y_pred, y_batch) +
                (1 - self.phm_weight) * self.huber_loss(y_pred, y_batch)
            )
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def evaluate(self, val_loader):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                y_pred = self.model(X_batch)
                loss = self.phm_loss(y_pred, y_batch)
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
