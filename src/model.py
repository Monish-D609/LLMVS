"""
Global Context Aggregator — the ONLY trainable module.
Added LayerNorm on input to handle LLM embedding scale.
"""
import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=10000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])


class GlobalContextAggregator(nn.Module):
    def __init__(
        self,
        llm_hidden_dim: int   = 5120,
        hidden_dim    : int   = 2048,
        num_heads     : int   = 2,
        num_layers    : int   = 3,
        dropout       : float = 0.1,
    ):
        super().__init__()

        # Normalize LLM embeddings before projection (critical for stability)
        self.input_norm = nn.LayerNorm(llm_hidden_dim)

        # Input MLP: D → M
        self.input_mlp = nn.Sequential(
            nn.Linear(llm_hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # Positional encoding
        self.pos_enc = PositionalEncoding(hidden_dim, dropout)

        # Self-attention blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = hidden_dim,
            nhead           = num_heads,
            dim_feedforward = hidden_dim * 2,
            dropout         = dropout,
            batch_first     = True,
            norm_first      = True,   # pre-norm for stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers = num_layers,
            norm       = nn.LayerNorm(hidden_dim),
        )

        # Output MLP: M → 1
        self.output_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x_pool: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x_pool).unsqueeze(0)  # [1, T, D]
        x = self.input_mlp(x)                      # [1, T, M]
        x = self.pos_enc(x)                        # [1, T, M]
        x = self.transformer(x)                    # [1, T, M]
        s = self.output_mlp(x)                     # [1, T, 1]
        return s.squeeze(0).squeeze(-1)            # [T]