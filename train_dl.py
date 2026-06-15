"""
=============================================================
BirdCLEF 2026 — 深度学习训练模块 (train_dl.py)
=============================================================

实现统一的训练/验证/测试循环，支持:
  - BirdCNN  (log-mel → class)
  - BirdLSTM (mfcc_seq → class)
  - BirdTransformer (mfcc_seq → class)

特性:
  - 混合精度训练 (AMP) [GPU加速]
  - Cosine Annealing 学习率调度
  - 标签平滑损失 (Label Smoothing)
  - 早停 (Early Stopping)
  - 训练曲线可视化
=============================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import json
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from config import (DEVICE, BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE,
                    WEIGHT_DECAY, EARLY_STOPPING_PAT, MODEL_DIR,
                    OUTPUT_DIR, RANDOM_STATE)
from models import BirdCNN, BirdLSTM, BirdTransformer


# ──────────────────────────────────────────────────────────
# A. 损失函数
# ──────────────────────────────────────────────────────────

class LabelSmoothingCrossEntropy(nn.Module):
    """
    标签平滑交叉熵损失。
    
    将硬标签 (0/1) 替换为软标签:
      hard: [0, 0, 1, 0, ...]
      soft: [ε/K, ε/K, 1-ε+ε/K, ε/K, ...]  (ε=smoothing)

    好处：防止模型过于自信，提升泛化能力，
    特别适合类别间存在视觉/声学相似性的场景（如近似鸟鸣）。
    """
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing
        self.ce = nn.CrossEntropyLoss()

    def forward(self, pred, target):
        n_cls = pred.size(1)
        smooth_target = torch.zeros_like(pred).scatter_(
            1, target.unsqueeze(1), 1.0
        )
        smooth_target = smooth_target * (1 - self.smoothing) + \
                        self.smoothing / n_cls
        log_prob = torch.log_softmax(pred, dim=1)
        loss = -(smooth_target * log_prob).sum(dim=1).mean()
        return loss


# ──────────────────────────────────────────────────────────
# B. 训练 / 验证单个 Epoch
# ──────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion,
                    scaler: GradScaler = None) -> dict:
    """
    训练一个 epoch。

    使用自动混合精度 (AMP)：在 float16 下进行前向传播，
    在 float32 下累积梯度，减少显存占用并加速训练。
    """
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in loader:
        if isinstance(batch[0], (list, tuple)):
            inputs, labels = batch[0], batch[1]
        else:
            inputs, labels = batch[0], batch[1]

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        if scaler is not None:            # GPU + AMP
            with autocast():
                logits = model(inputs)
                loss   = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:                             # CPU or 无 AMP
            logits = model(inputs)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item() * len(labels)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    n = len(loader.dataset)
    return {
        'loss': total_loss / n,
        'acc':  accuracy_score(all_labels, all_preds),
        'f1':   f1_score(all_labels, all_preds, average='macro',
                         zero_division=0)
    }


@torch.no_grad()
def validate(model, loader, criterion) -> dict:
    """验证集评估（不更新参数）"""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in loader:
        inputs, labels = batch[0].to(DEVICE), batch[1].to(DEVICE)
        logits = model(inputs)
        loss   = criterion(logits, labels)

        total_loss += loss.item() * len(labels)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    n = len(loader.dataset)
    return {
        'loss': total_loss / n,
        'acc':  accuracy_score(all_labels, all_preds),
        'f1':   f1_score(all_labels, all_preds, average='macro',
                         zero_division=0),
        'y_pred':  np.array(all_preds),
        'y_true':  np.array(all_labels)
    }


# ──────────────────────────────────────────────────────────
# C. 完整训练流程
# ──────────────────────────────────────────────────────────

def train_model(model, train_loader, val_loader,
                model_name: str = "model",
                n_epochs: int = NUM_EPOCHS,
                lr: float = LEARNING_RATE,
                weight_decay: float = WEIGHT_DECAY,
                patience: int = EARLY_STOPPING_PAT,
                label_smoothing: float = 0.1,
                class_weights: torch.Tensor = None) -> dict:
    """
    完整训练循环，包含:
      - Cosine Annealing LR 调度（周期性降低学习率避免局部最优）
      - 早停（val_f1 不提升则停止，防止过拟合）
      - 训练历史记录与可视化

    参数:
      model         : nn.Module 实例
      train_loader  : 训练集 DataLoader
      val_loader    : 验证集 DataLoader
      model_name    : 用于保存文件的名称
      n_epochs      : 最大训练轮数
      lr            : 初始学习率
      weight_decay  : L2 正则化系数
      patience      : 早停等待轮数
      label_smoothing: 标签平滑系数
      class_weights : 类别权重张量（处理不均衡）
    """
    model = model.to(DEVICE)

    # 优化器: AdamW（带权重衰减的 Adam，比 Adam + L2 更正确）
    optimizer = optim.AdamW(model.parameters(), lr=lr,
                             weight_decay=weight_decay)

    # 学习率调度器: Cosine Annealing with Warm Restarts
    # T_0 次 epoch 后重启，每次重启周期翻倍
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )

    # 损失函数
    criterion = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
    if class_weights is not None:
        # 混合加权 CE（处理类别不均衡）
        weighted_ce = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))

    # AMP Scaler（仅在 CUDA 可用时启用）
    scaler = GradScaler() if DEVICE.type == 'cuda' else None

    # 训练历史
    history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [],
        'val_loss':   [], 'val_acc':   [], 'val_f1':   [],
        'lr': []
    }

    best_val_f1    = -1.0
    best_epoch     = 0
    patience_count = 0
    best_model_path = MODEL_DIR / f"{model_name}_best.pth"

    print(f"\n{'='*60}")
    print(f"训练模型: {model.__class__.__name__}  设备: {DEVICE}")
    print(f"{'='*60}")

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(model, train_loader,
                                         optimizer, criterion, scaler)
        val_metrics   = validate(model, val_loader, criterion)

        scheduler.step()

        # 记录历史
        for key in ['loss', 'acc', 'f1']:
            history[f'train_{key}'].append(train_metrics[key])
            history[f'val_{key}'].append(val_metrics[key])
        history['lr'].append(optimizer.param_groups[0]['lr'])

        elapsed = time.time() - t0
        print(f"Epoch {epoch:03d}/{n_epochs} | "
              f"Train Loss: {train_metrics['loss']:.4f} "
              f"Acc: {train_metrics['acc']:.4f} "
              f"F1: {train_metrics['f1']:.4f} | "
              f"Val Loss: {val_metrics['loss']:.4f} "
              f"Acc: {val_metrics['acc']:.4f} "
              f"F1: {val_metrics['f1']:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f} | "
              f"{elapsed:.1f}s")

        # 早停
        if val_metrics['f1'] > best_val_f1:
            best_val_f1   = val_metrics['f1']
            best_epoch    = epoch
            patience_count = 0
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_f1': best_val_f1,
            }, best_model_path)
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"\n⏹  早停触发 @ epoch {epoch} "
                      f"(最优 epoch {best_epoch}, "
                      f"val_f1={best_val_f1:.4f})")
                break

    print(f"\n✅ 训练结束  最优 Val F1: {best_val_f1:.4f} "
          f"@ epoch {best_epoch}")

    # 保存训练历史
    hist_path = OUTPUT_DIR / f"{model_name}_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    # 绘制训练曲线
    plot_training_curves(history, model_name)

    # 加载最优权重
    ckpt = torch.load(best_model_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state'])

    return {
        'model':        model,
        'history':      history,
        'best_val_f1':  best_val_f1,
        'best_epoch':   best_epoch,
        'model_name':   model_name,
        'val_y_pred':   val_metrics['y_pred'],
        'val_y_true':   val_metrics['y_true'],
    }


# ──────────────────────────────────────────────────────────
# D. 可视化
# ──────────────────────────────────────────────────────────

def plot_training_curves(history: dict, model_name: str):
    """绘制 Loss、Accuracy、F1 和学习率曲线"""
    epochs = range(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"训练曲线 — {model_name}", fontsize=14)

    # Loss
    ax = axes[0, 0]
    ax.plot(epochs, history['train_loss'], label='Train Loss', color='steelblue')
    ax.plot(epochs, history['val_loss'],   label='Val Loss',   color='darkorange')
    ax.set_title("Loss")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Accuracy
    ax = axes[0, 1]
    ax.plot(epochs, history['train_acc'], label='Train Acc', color='steelblue')
    ax.plot(epochs, history['val_acc'],   label='Val Acc',   color='darkorange')
    ax.set_title("Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # F1
    ax = axes[1, 0]
    ax.plot(epochs, history['train_f1'], label='Train F1', color='steelblue')
    ax.plot(epochs, history['val_f1'],   label='Val F1',   color='darkorange')
    ax.set_title("F1 Score (macro)")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # LR
    ax = axes[1, 1]
    ax.plot(epochs, history['lr'], color='green')
    ax.set_title("Learning Rate (Cosine Annealing)")
    ax.set_xlabel("Epoch")
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = OUTPUT_DIR / f"{model_name}_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  训练曲线已保存: {save_path}")
    plt.close()


def compare_dl_models(results: list, save_path=None):
    """对比多个深度学习模型的验证性能"""
    names    = [r['model_name'] for r in results]
    best_f1s = [r['best_val_f1'] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['steelblue', 'darkorange', 'green', 'red']
    bars = ax.bar(names, best_f1s, color=colors[:len(names)])
    ax.set_ylabel("最优验证 F1 (macro)")
    ax.set_title("深度学习模型性能对比")
    ax.set_ylim(0, 1.0)
    for bar, f1 in zip(bars, best_f1s):
        ax.text(bar.get_x() + bar.get_width()/2, f1 + 0.01,
                f'{f1:.4f}', ha='center', fontsize=11)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ──────────────────────────────────────────────────────────
# 独立运行入口
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dataset import build_dataset_df, BirdAudioDataset, get_label_weights
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, Subset

    print("=" * 60)
    print("BirdCLEF 2026 — 深度学习训练")
    print("=" * 60)

    # 1. 数据集
    df, l2i, i2l = build_dataset_df()
    n_classes = len(l2i)

    train_idx, val_idx = train_test_split(
        range(len(df)), test_size=0.2, stratify=df['label_idx'],
        random_state=RANDOM_STATE
    )

    # ── CNN (log-mel)
    print("\n[1/3] 训练 CNN ...")
    train_ds_cnn = BirdAudioDataset(df.iloc[train_idx], mode='logmel', augment=True)
    val_ds_cnn   = BirdAudioDataset(df.iloc[val_idx],   mode='logmel', augment=False)
    train_loader = DataLoader(train_ds_cnn, batch_size=BATCH_SIZE,
                               shuffle=True, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds_cnn,   batch_size=BATCH_SIZE,
                               shuffle=False, num_workers=4)
    cnn = BirdCNN(n_classes=n_classes)
    cnn_result = train_model(cnn, train_loader, val_loader, "BirdCNN")

    # ── LSTM (mfcc_seq)
    print("\n[2/3] 训练 LSTM ...")
    train_ds_seq = BirdAudioDataset(df.iloc[train_idx], mode='mfcc_seq', augment=True)
    val_ds_seq   = BirdAudioDataset(df.iloc[val_idx],   mode='mfcc_seq', augment=False)
    train_loader2 = DataLoader(train_ds_seq, batch_size=BATCH_SIZE,
                                shuffle=True, num_workers=4, pin_memory=True)
    val_loader2   = DataLoader(val_ds_seq,   batch_size=BATCH_SIZE,
                                shuffle=False, num_workers=4)
    lstm = BirdLSTM(n_classes=n_classes)
    lstm_result = train_model(lstm, train_loader2, val_loader2, "BirdLSTM")

    # ── Transformer (mfcc_seq)
    print("\n[3/3] 训练 Transformer ...")
    tf = BirdTransformer(n_classes=n_classes)
    tf_result = train_model(tf, train_loader2, val_loader2, "BirdTransformer")

    # 对比
    compare_dl_models(
        [cnn_result, lstm_result, tf_result],
        save_path=str(OUTPUT_DIR / "dl_comparison.png")
    )
    print("\n✅ 深度学习训练完成！")
