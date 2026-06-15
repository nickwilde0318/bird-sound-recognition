"""
=============================================================
BirdCLEF 2026 — 数据集加载模块 (dataset.py)
=============================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
import torch

from config import (TRAIN_CSV, TAXONOMY_CSV, TRAIN_AUDIO_DIR,
                    TOP_N_CLASSES, MAX_SAMPLES_PER_CLASS, RANDOM_STATE,
                    LABEL2IDX, IDX2LABEL, N_MELS)
from feature_extraction import (load_audio, extract_log_mel_spectrogram,
                                  extract_mfcc_sequence, apply_spec_augment,
                                  augment_audio)


# ──────────────────────────────────────────────────────────
# A. 元数据加载与标签构建
# ──────────────────────────────────────────────────────────

def build_dataset_df(top_n: int = TOP_N_CLASSES,
                     max_per_class: int = MAX_SAMPLES_PER_CLASS,
                     random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """
    从 train.csv 构建数据集 DataFrame。

    流程:
      1. 读取 train.csv
      2. 过滤：只保留前 top_n 个最常见物种
      3. 每类随机抽取最多 max_per_class 个样本
      4. 添加 label_idx 列（整数标签）
      5. 添加 filepath 列（本地音频路径）

    返回:
      DataFrame 含列: [filename, primary_label, label_idx,
                        filepath, common_name, class_name]
    """
    df = pd.read_csv(TRAIN_CSV)

    # ① 过滤顶N物种
    if top_n is not None:
        top_labels = df['primary_label'].value_counts().head(top_n).index
        df = df[df['primary_label'].isin(top_labels)].copy()

    # ② 每类限制样本数
    if max_per_class is not None:
        df = (df.groupby('primary_label', group_keys=False)
               .apply(lambda g: g.sample(
                   min(len(g), max_per_class), random_state=random_state))
               .reset_index(drop=True))

    # ③ 构建标签映射
    unique_labels = sorted(df['primary_label'].unique())
    label2idx = {lbl: i for i, lbl in enumerate(unique_labels)}
    idx2label  = {i: lbl for lbl, i in label2idx.items()}

    # 更新全局映射
    LABEL2IDX.update(label2idx)
    IDX2LABEL.update(idx2label)

    df['label_idx'] = df['primary_label'].map(label2idx)
    df['filepath']  = df['filename'].apply(
        lambda f: TRAIN_AUDIO_DIR / f
    )

    print(f"[Dataset] 物种数: {len(unique_labels)}  |  样本总数: {len(df)}")
    return df, label2idx, idx2label


def get_label_weights(df: pd.DataFrame, n_classes: int) -> torch.Tensor:
    """
    计算类别权重（用于处理类别不均衡），
    权重 = total_samples / (n_classes * class_count)
    """
    counts = df['label_idx'].value_counts().sort_index()
    weights = len(df) / (n_classes * counts.values)
    return torch.tensor(weights, dtype=torch.float32)


# ──────────────────────────────────────────────────────────
# B. PyTorch Dataset 类
# ──────────────────────────────────────────────────────────

class BirdAudioDataset(Dataset):
    """
    PyTorch Dataset for BirdCLEF 2026.

    支持三种输出模式:
      - 'logmel'  : 返回 log-mel 频谱图 (1, n_mels, T) — CNN 用
      - 'mfcc_seq': 返回 MFCC 序列 (T, n_mfcc) — LSTM/Transformer 用
      - 'both'    : 同时返回两者（用于多输入模型）
    """

    def __init__(self, df: pd.DataFrame, mode: str = 'logmel',
                 augment: bool = False, fixed_length: int = 500):
        """
        参数:
          df           : build_dataset_df() 返回的 DataFrame
          mode         : 'logmel' | 'mfcc_seq' | 'both'
          augment      : 训练时启用数据增强
          fixed_length : 时间帧数（序列长度）
        """
        self.df           = df.reset_index(drop=True)
        self.mode         = mode
        self.augment      = augment
        self.fixed_length = fixed_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        fpath = str(row['filepath'])
        label = int(row['label_idx'])

        # 加载音频
        audio = load_audio(fpath)

        # 数据增强（仅训练阶段）
        if self.augment and np.random.random() < 0.5:
            audio = augment_audio(audio)

        if self.mode == 'logmel':
            feat = extract_log_mel_spectrogram(audio,
                                                fixed_length=self.fixed_length)
            if self.augment and np.random.random() < 0.5:
                feat = apply_spec_augment(feat)
            return torch.tensor(feat), torch.tensor(label, dtype=torch.long)

        elif self.mode == 'mfcc_seq':
            feat = extract_mfcc_sequence(audio,
                                          fixed_length=self.fixed_length)
            return torch.tensor(feat), torch.tensor(label, dtype=torch.long)

        elif self.mode == 'both':
            mel  = extract_log_mel_spectrogram(audio,
                                                fixed_length=self.fixed_length)
            seq  = extract_mfcc_sequence(audio,
                                          fixed_length=self.fixed_length)
            if self.augment:
                mel = apply_spec_augment(mel)
            return (torch.tensor(mel), torch.tensor(seq)), \
                    torch.tensor(label, dtype=torch.long)


class BirdInferenceDataset(Dataset):
    """
    推理用 Dataset：接受音频路径列表。
    """

    def __init__(self, file_paths: list, mode: str = 'logmel',
                 fixed_length: int = 500):
        self.file_paths   = file_paths
        self.mode         = mode
        self.fixed_length = fixed_length

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        audio = load_audio(str(self.file_paths[idx]))
        if self.mode == 'logmel':
            feat = extract_log_mel_spectrogram(audio,
                                                fixed_length=self.fixed_length)
            return torch.tensor(feat), self.file_paths[idx]
        elif self.mode == 'mfcc_seq':
            feat = extract_mfcc_sequence(audio,
                                          fixed_length=self.fixed_length)
            return torch.tensor(feat), self.file_paths[idx]


# ──────────────────────────────────────────────────────────
# C. 传统ML特征矩阵准备
# ──────────────────────────────────────────────────────────

def prepare_ml_features(df: pd.DataFrame,
                         cache_path: str = None,
                         augment: bool = False) -> tuple:
    """
    为传统机器学习模型准备手工特征矩阵。

    如果 cache_path 提供且文件存在，直接加载；否则提取后保存。

    返回:
      (X, y) : X shape (N, n_features), y shape (N,)
    """
    from feature_extraction import extract_and_cache

    if cache_path is None:
        from config import CACHE_DIR
        n_cls = df['primary_label'].nunique()
        cache_path = str(CACHE_DIR / f"handcrafted_top{n_cls}.pkl")

    file_list = df['filepath'].tolist()
    labels    = df['label_idx'].tolist()

    return extract_and_cache(file_list, labels, cache_path,
                              feature_type="handcrafted",
                              augment=augment)


if __name__ == "__main__":
    print("构建数据集...")
    df, l2i, i2l = build_dataset_df()
    print(df[['primary_label', 'label_idx', 'filename']].head())
    print(f"\n标签示例: {list(l2i.items())[:5]}")
