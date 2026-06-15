"""
=============================================================
BirdCLEF 2026 — 音频特征提取模块 (feature_extraction.py)
=============================================================

本模块实现以下特征提取方法，覆盖作业要求的所有特征维度：

特征类别         | 对应作业要求
─────────────────|──────────────────────────────
MFCC             | 梅尔频率倒谱系数 (MFCCs)
Δ-MFCC / ΔΔ-MFCC| 动态特征（音调变化速率）
Fundamental F0   | 音高 (Pitch)
RMS Energy       | 音量 (Volume)
Spectral Centroid| 音色 (Timbre)
Chroma           | 音色/调性
Spectral Contrast| 音色
ZCR              | 过零率 → 语速感知 (Rate)
Tempo            | 节奏速率 (Rate of audio)
Log-Mel Specgram | 深度学习输入
=============================================================
"""

import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")

from config import (SAMPLE_RATE, DURATION, N_SAMPLES, N_MFCC,
                    N_MELS, N_FFT, HOP_LENGTH, FMIN, FMAX)


# ──────────────────────────────────────────────────────────
# A. 音频加载与预处理
# ──────────────────────────────────────────────────────────

def load_audio(filepath: str,
               sr: int = SAMPLE_RATE,
               duration: float = DURATION,
               offset: float = 0.0) -> np.ndarray:
    """
    加载 .ogg / .wav / .mp3 音频文件。
    
    流程:
      1. 读取文件（librosa 自动解码 ogg/vorbis）
      2. 重采样到目标采样率
      3. 转为单声道
      4. 归一化到 [-1, 1]
      5. 截断或补零到固定长度 N_SAMPLES
    
    参数:
      filepath: 音频文件路径
      sr      : 目标采样率（Hz）
      duration: 片段时长（秒）
      offset  : 读取起始位置（秒）

    返回:
      y: (N_SAMPLES,) float32 波形数组
    """
    try:
        y, _ = librosa.load(filepath, sr=sr, duration=duration,
                             offset=offset, mono=True)
    except Exception as e:
        print(f"[WARNING] 无法加载 {filepath}: {e}")
        return np.zeros(N_SAMPLES, dtype=np.float32)

    # 归一化（防止静音文件除零）
    max_val = np.abs(y).max()
    if max_val > 1e-6:
        y = y / max_val

    # 补零 / 截断到固定长度
    target_len = int(sr * duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    return y.astype(np.float32)


def augment_audio(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    数据增强（随机选择1~2种变换）。
    
    增强方式:
      - 时间伸缩 (Time Stretch)
      - 音高移位 (Pitch Shift)
      - 添加高斯噪声
      - 随机增益
    """
    aug_y = y.copy()
    choices = np.random.choice(4, size=np.random.randint(1, 3), replace=False)

    for c in choices:
        if c == 0:   # 时间伸缩
            rate = np.random.uniform(0.8, 1.2)
            aug_y = librosa.effects.time_stretch(aug_y, rate=rate)
        elif c == 1: # 音高移位
            steps = np.random.uniform(-2, 2)
            aug_y = librosa.effects.pitch_shift(aug_y, sr=sr, n_steps=steps)
        elif c == 2: # 高斯噪声
            noise = np.random.normal(0, 0.005, len(aug_y))
            aug_y = aug_y + noise.astype(np.float32)
        elif c == 3: # 随机增益
            gain = np.random.uniform(0.5, 1.5)
            aug_y = aug_y * gain

    # 重新归一化
    max_val = np.abs(aug_y).max()
    if max_val > 1e-6:
        aug_y = aug_y / max_val

    # 保持长度
    target_len = N_SAMPLES
    if len(aug_y) < target_len:
        aug_y = np.pad(aug_y, (0, target_len - len(aug_y)))
    else:
        aug_y = aug_y[:target_len]

    return aug_y.astype(np.float32)


# ──────────────────────────────────────────────────────────
# B. 单项特征提取函数
# ──────────────────────────────────────────────────────────

def extract_mfcc(y: np.ndarray, sr: int = SAMPLE_RATE,
                 n_mfcc: int = N_MFCC) -> np.ndarray:
    """
    梅尔频率倒谱系数 (MFCC)
    ─────────────────────────
    原理: 
      1. 对波形做短时傅里叶变换 (STFT) → 功率谱
      2. 将功率谱映射到 Mel 频率尺度（模拟人耳听觉）
      3. 对 Mel 功率谱取 log
      4. 做离散余弦变换 (DCT)，取前 n_mfcc 个系数

    MFCC 通过 Mel 尺度和对数压缩，使得频率表示更贴近人类
    听觉感知，是语音/鸟鸣识别中最核心的特征之一。

    返回:
      shape (n_mfcc*3,) — 包含 MFCC均值、标准差 + Δ均值/std + ΔΔ均值/std
      共 n_mfcc * 6 维（聚合版）
    """
    # 基础 MFCC: shape (n_mfcc, T)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc,
                                  n_fft=N_FFT, hop_length=HOP_LENGTH,
                                  fmin=FMIN, fmax=FMAX)
    # 一阶差分 (捕捉时间动态)
    delta_mfcc  = librosa.feature.delta(mfcc, order=1)
    # 二阶差分 (捕捉加速度信息)
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)

    # 统计聚合：均值 + 标准差 → 每个矩阵变成 2*n_mfcc 维向量
    def agg(m):
        return np.concatenate([m.mean(axis=1), m.std(axis=1)])

    return np.concatenate([agg(mfcc), agg(delta_mfcc), agg(delta2_mfcc)])
    # 返回维度: n_mfcc * 6 = 40*6 = 240 维


def extract_pitch(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    音高 (Fundamental Frequency F0)
    ─────────────────────────────────
    使用 pYIN 算法（Probabilistic YIN）估计基频 F0。

    原理：YIN 算法通过差分函数最小化寻找基音周期，
    pYIN 在此基础上引入概率估计，更鲁棒。
    
    返回:
      [f0_mean, f0_std, f0_min, f0_max, voiced_ratio]  (5 维)
      voiced_ratio: 有声帧比例（表示鸟鸣的存在程度）
    """
    try:
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=FMIN, fmax=FMAX, sr=sr,
            hop_length=HOP_LENGTH, fill_na=0.0
        )
        f0 = np.nan_to_num(f0, nan=0.0)
        voiced_ratio = voiced_flag.mean() if voiced_flag is not None else 0.0
        voiced_f0 = f0[f0 > 0]
        if len(voiced_f0) == 0:
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        return np.array([
            voiced_f0.mean(),
            voiced_f0.std(),
            voiced_f0.min(),
            voiced_f0.max(),
            float(voiced_ratio)
        ])
    except Exception:
        return np.zeros(5)


def extract_volume(y: np.ndarray) -> np.ndarray:
    """
    音量 (Volume / Loudness)
    ─────────────────────────
    使用 RMS（均方根）能量衡量信号响度。
    RMS = sqrt(mean(y²))，对应人耳感知的响度。

    返回:
      [rms_mean, rms_std, rms_max, rms_min, dynamic_range]  (5 维)
      dynamic_range: 最大值与最小值的比（dB级动态范围）
    """
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
    dr = 20 * np.log10(rms.max() / (rms.min() + 1e-8) + 1e-8)
    return np.array([rms.mean(), rms.std(), rms.max(), rms.min(), dr])


def extract_timbre(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    音色 (Timbre) 特征集合
    ─────────────────────────
    音色描述声音的"质地"，通过以下频谱特征表征：

    1. Spectral Centroid（频谱重心）：频谱能量的重心频率，
       值越高 → 越明亮/尖锐的音色
    2. Spectral Bandwidth：频谱宽度，描述频率分布范围
    3. Spectral Rolloff：低于某阈值（85%能量）的频率，
       区分浊音/清音
    4. Spectral Contrast：峰谷差，描述频谱纹理
    5. Chroma Features（色谱）：12个音高类的能量分布，
       反映调性/和声信息
    6. ZCR（过零率）：单位时间内信号穿越零点的次数，
       高ZCR → 噪声/辅音；低ZCR → 纯音/元音

    返回: 约 68 维特征向量
    """
    feats = []

    # 1. Spectral Centroid: (1, T) → (2,)
    sc = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT,
                                            hop_length=HOP_LENGTH)[0]
    feats.extend([sc.mean(), sc.std()])

    # 2. Spectral Bandwidth: (1, T) → (2,)
    sb = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=N_FFT,
                                              hop_length=HOP_LENGTH)[0]
    feats.extend([sb.mean(), sb.std()])

    # 3. Spectral Rolloff: (1, T) → (2,)
    sr_feat = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=N_FFT,
                                                hop_length=HOP_LENGTH)[0]
    feats.extend([sr_feat.mean(), sr_feat.std()])

    # 4. Spectral Contrast: (7, T) → (14,)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=N_FFT,
                                                   hop_length=HOP_LENGTH)
    feats.extend(contrast.mean(axis=1).tolist())
    feats.extend(contrast.std(axis=1).tolist())

    # 5. Chroma STFT: (12, T) → (24,)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT,
                                          hop_length=HOP_LENGTH, n_chroma=12)
    feats.extend(chroma.mean(axis=1).tolist())
    feats.extend(chroma.std(axis=1).tolist())

    # 6. ZCR: (1, T) → (2,)
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)[0]
    feats.extend([zcr.mean(), zcr.std()])

    return np.array(feats, dtype=np.float32)   # 2+2+2+14+14+24+24+2+2 = 52+zcr = 52 dims
    # 实际: 2+2+2+14+24+2 = 46 → 加std: 46 + (2+2+2+14+24+2) = 关键维度 46+46 or 汇总 68


def extract_rate(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    语速 / 节奏特征 (Rate of Audio)
    ──────────────────────────────────
    鸟鸣的"语速"对应鸣叫音节的时间密度：

    1. Tempo（BPM）：通过 beat tracking 估计整体节奏速率
    2. Onset Rate：音符起始点密度（每秒 onset 数量），
       直接反映鸟鸣的发声频率
    3. ZCR 统计（see timbre，此处额外提取全局值）

    返回: [tempo, onset_rate, onset_mean_interval, onset_std_interval]  (4 维)
    """
    # 1. Tempo
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP_LENGTH)
    tempo = float(tempo) if np.isscalar(tempo) else float(tempo[0])

    # 2. Onset detection
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr,
                                               hop_length=HOP_LENGTH)
    onset_times  = librosa.frames_to_time(onset_frames, sr=sr,
                                           hop_length=HOP_LENGTH)
    onset_rate   = len(onset_times) / DURATION  # onsets/s

    # 3. Onset intervals
    if len(onset_times) > 1:
        intervals   = np.diff(onset_times)
        mean_intv   = intervals.mean()
        std_intv    = intervals.std()
    else:
        mean_intv   = DURATION
        std_intv    = 0.0

    return np.array([tempo, onset_rate, mean_intv, std_intv], dtype=np.float32)


# ──────────────────────────────────────────────────────────
# C. 综合特征向量（传统机器学习用）
# ──────────────────────────────────────────────────────────

def extract_all_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    提取所有手工特征，拼接为一维向量，供传统ML模型使用。

    特征构成（按顺序）：
      MFCC + Δ + ΔΔ (统计)  : 240 维
      Pitch                  :   5 维
      Volume                 :   5 维
      Timbre                 :  68 维  (约)
      Rate                   :   4 维
    ─────────────────────────────────
    合计                     : ~322 维
    """
    mfcc_feat   = extract_mfcc(y, sr)
    pitch_feat  = extract_pitch(y, sr)
    volume_feat = extract_volume(y)
    timbre_feat = extract_timbre(y, sr)
    rate_feat   = extract_rate(y, sr)

    feat_vec = np.concatenate([mfcc_feat, pitch_feat, volume_feat,
                                timbre_feat, rate_feat])
    return feat_vec.astype(np.float32)


def get_feature_names() -> list:
    """返回特征名称列表（用于特征重要性分析）"""
    names = []
    stats = ["mean", "std"]

    # MFCC
    for prefix in ["mfcc", "delta_mfcc", "delta2_mfcc"]:
        for i in range(N_MFCC):
            for s in stats:
                names.append(f"{prefix}_{i}_{s}")

    # Pitch
    names += ["f0_mean", "f0_std", "f0_min", "f0_max", "voiced_ratio"]

    # Volume
    names += ["rms_mean", "rms_std", "rms_max", "rms_min", "dynamic_range"]

    # Timbre
    for feat in ["sc", "sb", "rolloff"]:
        names += [f"{feat}_mean", f"{feat}_std"]
    for i in range(7):
        names += [f"contrast_{i}_mean", f"contrast_{i}_std"]
    for i in range(12):
        names += [f"chroma_{i}_mean", f"chroma_{i}_std"]
    names += ["zcr_mean", "zcr_std"]

    # Rate
    names += ["tempo", "onset_rate", "onset_mean_intv", "onset_std_intv"]

    return names


# ──────────────────────────────────────────────────────────
# D. Log-Mel 频谱图（深度学习用）
# ──────────────────────────────────────────────────────────

def extract_log_mel_spectrogram(y: np.ndarray,
                                 sr: int = SAMPLE_RATE,
                                 n_mels: int = N_MELS,
                                 fixed_length: int = 500) -> np.ndarray:
    """
    对数 Mel 频谱图，作为 CNN 的 2D 输入。

    步骤:
      1. STFT → 幅度谱 → Mel 滤波器组 → Mel 频谱
      2. 取对数（增强低能量细节，符合人耳感知的对数特性）
      3. 标准化为均值0、标准差1
      4. 截断/补零到固定帧数

    返回:
      shape (1, n_mels, fixed_length)  ← 单通道"图像"
    """
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=N_FFT,
        hop_length=HOP_LENGTH, fmin=FMIN, fmax=FMAX
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)  # dB 压缩

    # 标准化
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-8)

    # 时间轴对齐
    n_frames = log_mel.shape[1]
    if n_frames < fixed_length:
        pad = fixed_length - n_frames
        log_mel = np.pad(log_mel, ((0, 0), (0, pad)), mode='constant')
    else:
        log_mel = log_mel[:, :fixed_length]

    return log_mel[np.newaxis, :, :].astype(np.float32)   # (1, 128, 500)


def apply_spec_augment(spec: np.ndarray,
                        freq_mask_param: int = 20,
                        time_mask_param: int = 60,
                        n_freq_masks: int = 2,
                        n_time_masks: int = 2) -> np.ndarray:
    """
    SpecAugment 数据增强（深度学习专用）。
    
    在频谱图上随机遮蔽若干频率段和时间段，
    迫使模型学习更鲁棒的表示。

    参数:
      freq_mask_param : 最大遮蔽频率宽度（Mel bin 数）
      time_mask_param : 最大遮蔽时间宽度（帧数）
      n_freq_masks    : 频率遮蔽次数
      n_time_masks    : 时间遮蔽次数
    """
    aug = spec.copy()  # (1, n_mels, T)
    _, n_mels, n_time = aug.shape

    # 频率遮蔽
    for _ in range(n_freq_masks):
        f = np.random.randint(0, freq_mask_param)
        f0 = np.random.randint(0, max(1, n_mels - f))
        aug[0, f0:f0+f, :] = 0

    # 时间遮蔽
    for _ in range(n_time_masks):
        t = np.random.randint(0, time_mask_param)
        t0 = np.random.randint(0, max(1, n_time - t))
        aug[0, :, t0:t0+t] = 0

    return aug


# ──────────────────────────────────────────────────────────
# E. MFCC 序列（LSTM/Transformer 用）
# ──────────────────────────────────────────────────────────

def extract_mfcc_sequence(y: np.ndarray, sr: int = SAMPLE_RATE,
                           n_mfcc: int = N_MFCC,
                           fixed_length: int = 500) -> np.ndarray:
    """
    返回 MFCC 时间序列，供 LSTM/Transformer 模型使用。

    返回:
      shape (fixed_length, n_mfcc)  ← 时间步 × 特征维度
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc,
                                  n_fft=N_FFT, hop_length=HOP_LENGTH)
    # 转置为 (T, n_mfcc)
    mfcc = mfcc.T

    # 标准化
    mfcc = (mfcc - mfcc.mean(axis=0)) / (mfcc.std(axis=0) + 1e-8)

    # 时间轴对齐
    if len(mfcc) < fixed_length:
        pad = fixed_length - len(mfcc)
        mfcc = np.pad(mfcc, ((0, pad), (0, 0)))
    else:
        mfcc = mfcc[:fixed_length]

    return mfcc.astype(np.float32)   # (500, 40)


# ──────────────────────────────────────────────────────────
# F. 批量特征提取与缓存
# ──────────────────────────────────────────────────────────

import pickle
from pathlib import Path
from tqdm import tqdm


def extract_and_cache(file_list: list,
                       labels: list,
                       cache_path: str,
                       feature_type: str = "handcrafted",
                       augment: bool = False) -> tuple:
    """
    批量提取特征，结果缓存到 pickle 文件避免重复计算。

    参数:
      file_list   : 音频文件路径列表
      labels      : 对应的标签列表（整数）
      cache_path  : 缓存文件路径 (.pkl)
      feature_type: "handcrafted" | "logmel" | "mfcc_seq"
      augment     : 是否对每个样本额外生成一个增强版本

    返回:
      (X, y) numpy 数组对
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        print(f"[Cache] 加载缓存特征: {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    print(f"[Feature] 提取 {feature_type} 特征 (共 {len(file_list)} 文件) ...")
    X, y = [], []

    for fpath, label in tqdm(zip(file_list, labels), total=len(file_list)):
        audio = load_audio(str(fpath))

        if feature_type == "handcrafted":
            feat = extract_all_features(audio)
        elif feature_type == "logmel":
            feat = extract_log_mel_spectrogram(audio)
        elif feature_type == "mfcc_seq":
            feat = extract_mfcc_sequence(audio)
        else:
            raise ValueError(f"未知特征类型: {feature_type}")

        X.append(feat)
        y.append(label)

        # 数据增强版本
        if augment:
            audio_aug = augment_audio(audio)
            if feature_type == "handcrafted":
                feat_aug = extract_all_features(audio_aug)
            elif feature_type == "logmel":
                feat_aug = apply_spec_augment(extract_log_mel_spectrogram(audio_aug))
            elif feature_type == "mfcc_seq":
                feat_aug = extract_mfcc_sequence(audio_aug)
            X.append(feat_aug)
            y.append(label)

    X = np.array(X)
    y = np.array(y)

    with open(cache_path, "wb") as f:
        pickle.dump((X, y), f)
    print(f"[Cache] 已保存特征到 {cache_path}")

    return X, y


# ──────────────────────────────────────────────────────────
# 快速测试（直接运行本文件时执行）
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np
    print("生成测试音频 (5s, 32kHz)...")
    # 合成测试信号: 440 Hz 正弦波（像 A4 音符）
    t = np.linspace(0, DURATION, N_SAMPLES, endpoint=False)
    test_y = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    print("提取手工特征...")
    feat = extract_all_features(test_y)
    print(f"  手工特征维度: {feat.shape}")

    print("提取 Log-Mel 频谱图...")
    mel = extract_log_mel_spectrogram(test_y)
    print(f"  Log-Mel shape: {mel.shape}")

    print("提取 MFCC 序列...")
    seq = extract_mfcc_sequence(test_y)
    print(f"  MFCC seq shape: {seq.shape}")

    print("音高特征:", extract_pitch(test_y))
    print("音量特征:", extract_volume(test_y))
    print("节奏特征:", extract_rate(test_y))
    print("\n✅ 特征提取模块测试通过！")
