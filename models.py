"""
=============================================================
BirdCLEF 2026 — 深度学习模型定义 (models.py)
=============================================================

包含三种模型架构:

1. BirdCNN     — 卷积神经网络，以 log-mel 频谱图为输入
2. BirdLSTM    — 双向LSTM + 注意力机制，以 MFCC 序列为输入
3. BirdTransformer — Transformer 编码器，以 MFCC 序列为输入
=============================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ══════════════════════════════════════════════════════════
# 1. CNN 模型  （Log-Mel Spectrogram → Class）
# ══════════════════════════════════════════════════════════

class ConvBlock(nn.Module):
    """
    标准卷积块: Conv2d → BatchNorm → ReLU → MaxPool

    BatchNorm 加速收敛并缓解梯度消失；
    MaxPool 降低空间分辨率，同时提取位置不变特征。
    """
    def __init__(self, in_ch, out_ch, pool=(2, 2)):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(pool),
            nn.Dropout2d(0.1),
        )

    def forward(self, x):
        return self.conv(x)


class BirdCNN(nn.Module):
    """
    鸟类声音 CNN 识别网络。

    架构:
      输入: (B, 1, 128, 500)  ← (batch, channel, mel_bins, time_frames)
      ├── ConvBlock(1→32,   pool=2×2)  → (B, 32,  64, 250)
      ├── ConvBlock(32→64,  pool=2×2)  → (B, 64,  32, 125)
      ├── ConvBlock(64→128, pool=2×2)  → (B, 128, 16,  62)
      ├── ConvBlock(128→256,pool=2×4)  → (B, 256,  8,  15)
      ├── Global Average Pooling        → (B, 256)
      ├── FC(256→512) + BN + ReLU + Dropout
      └── FC(512→n_classes)

    全局平均池化 (GAP) 替代全连接层展平，
    大幅减少参数并提升泛化能力。
    """

    def __init__(self, n_classes: int, n_mels: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1,   32,  pool=(2, 2)),
            ConvBlock(32,  64,  pool=(2, 2)),
            ConvBlock(64,  128, pool=(2, 2)),
            ConvBlock(128, 256, pool=(2, 4)),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)   # 任意输入尺寸 → (B, 256, 1, 1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, n_classes),
        )

    def forward(self, x):
        """
        x: (B, 1, n_mels, T)
        返回: logits (B, n_classes)
        """
        x = self.features(x)   # (B, 256, H', W')
        x = self.gap(x)        # (B, 256, 1, 1)
        return self.classifier(x)

    def get_embedding(self, x):
        """提取瓶颈特征向量（512维），用于可视化/迁移学习"""
        x = self.features(x)
        x = self.gap(x)
        x = x.flatten(1)
        for layer in list(self.classifier.children())[:-1]:
            x = layer(x)
        return x


# ══════════════════════════════════════════════════════════
# 2. LSTM 模型  （MFCC 序列 → Class）
# ══════════════════════════════════════════════════════════

class AttentionPooling(nn.Module):
    """
    注意力时间池化层。

    将变长时间序列的所有隐状态加权聚合为一个向量。
    权重由可学习的线性层打分，通过 softmax 归一化。
    
    相比简单的均值/最大池化，注意力机制能聚焦于
    最具判别力的时间段（如鸟鸣关键音节）。
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """
        x: (B, T, H)
        返回: (B, H)
        """
        scores = self.attn(x)          # (B, T, 1)
        weights = F.softmax(scores, dim=1)  # (B, T, 1) 归一化
        out = (x * weights).sum(dim=1) # (B, H) 加权求和
        return out


class BirdLSTM(nn.Module):
    """
    鸟类声音双向 LSTM 模型。

    架构:
      输入: (B, T, n_mfcc)  ← (batch, time_steps, mfcc_features)
      ├── Linear 映射 (n_mfcc → 128)
      ├── BiLSTM Layer 1: hidden=256 (双向→512)
      ├── Dropout(0.3)
      ├── BiLSTM Layer 2: hidden=256 (双向→512)
      ├── 注意力池化: (B, T, 512) → (B, 512)
      ├── FC(512→256) + ReLU + Dropout
      └── FC(256→n_classes)

    双向LSTM 同时考虑前向（过去）和后向（未来）上下文，
    对于鸟鸣模式识别更有效。
    """

    def __init__(self, n_classes: int, n_mfcc: int = 40,
                 hidden_dim: int = 256, num_layers: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(n_mfcc, 128)
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if num_layers > 1 else 0.0,
        )
        self.attn_pool = AttentionPooling(hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        """
        x: (B, T, n_mfcc)
        返回: logits (B, n_classes)
        """
        x = self.input_proj(x)         # (B, T, 128)
        x, _ = self.lstm(x)            # (B, T, 512)
        x = self.attn_pool(x)          # (B, 512)
        return self.classifier(x)


# ══════════════════════════════════════════════════════════
# 3. Transformer 模型  （MFCC 序列 → Class）
# ══════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    """
    正弦/余弦位置编码。

    Transformer 本身无时序感知能力，
    位置编码通过注入时间步信息弥补这一缺陷。
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model: int, max_len: int = 600, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        """x: (B, T, d_model)"""
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class BirdTransformer(nn.Module):
    """
    鸟类声音 Transformer 编码器模型。

    架构:
      输入: (B, T, n_mfcc)
      ├── Linear 映射 (n_mfcc → d_model=256)
      ├── 位置编码
      ├── TransformerEncoder × 4层
      │     (d_model=256, nhead=8, dim_ff=1024, dropout=0.1)
      ├── 全局均值池化: (B, T, 256) → (B, 256)
      ├── FC(256→128) + ReLU + Dropout
      └── FC(128→n_classes)

    Self-Attention 机制使每个时间步能关注序列中所有其他
    时间步，捕捉长距离的时频依赖关系。
    """

    def __init__(self, n_classes: int, n_mfcc: int = 40,
                 d_model: int = 256, nhead: int = 8,
                 num_layers: int = 4, dim_feedforward: int = 1024,
                 dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0, "d_model 必须能被 nhead 整除"

        self.input_proj = nn.Linear(n_mfcc, d_model)
        self.pos_enc    = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer,
                                               num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        """
        x: (B, T, n_mfcc)
        返回: logits (B, n_classes)
        """
        x = self.input_proj(x)    # (B, T, d_model)
        x = self.pos_enc(x)       # (B, T, d_model) + 位置信息
        x = self.encoder(x)       # (B, T, d_model) self-attention
        x = x.mean(dim=1)         # (B, d_model) 均值池化
        return self.classifier(x)


# ══════════════════════════════════════════════════════════
# 4. 工具函数
# ══════════════════════════════════════════════════════════

def count_parameters(model: nn.Module) -> str:
    """返回模型参数量（人类可读格式）"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"总参数: {total:,}  可训练: {trainable:,}"


def model_summary(model: nn.Module, input_shape: tuple, device: str = 'cpu'):
    """打印模型结构和参数量"""
    print(f"\n{'='*50}")
    print(f"模型: {model.__class__.__name__}")
    print(f"{'-'*50}")
    print(model)
    print(f"{'-'*50}")
    print(count_parameters(model))

    # 测试前向传播
    x = torch.randn(2, *input_shape).to(device)
    with torch.no_grad():
        out = model.to(device)(x)
    print(f"输入 shape: {(2, *input_shape)}")
    print(f"输出 shape: {out.shape}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    n_cls = 30

    # CNN
    cnn = BirdCNN(n_classes=n_cls)
    model_summary(cnn, (1, 128, 500))

    # LSTM
    lstm = BirdLSTM(n_classes=n_cls)
    model_summary(lstm, (500, 40))

    # Transformer
    tf = BirdTransformer(n_classes=n_cls)
    model_summary(tf, (500, 40))
