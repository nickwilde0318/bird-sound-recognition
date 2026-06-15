"""
=============================================================
BirdCLEF 2026 — 推理与提交生成 (inference.py)
=============================================================

1. 对测试声景文件生成 Kaggle 提交 CSV
2. 单文件快速预测函数
=============================================================
"""

import numpy as np
import pandas as pd
import torch
import pickle
import json
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from tqdm import tqdm

from config import (DEVICE, MODEL_DIR, OUTPUT_DIR,
                    TEST_SOUNDSCAPES_DIR, SAMPLE_SUBMISSION_CSV,
                    SAMPLE_RATE, DURATION, IDX2LABEL, LABEL2IDX)
from feature_extraction import load_audio, extract_log_mel_spectrogram
from models import BirdCNN


def load_best_model(model_name="BirdCNN"):
    """加载最优训练模型"""
    ckpt_path = MODEL_DIR / f"{model_name}_best.pth"
    mapping_path = MODEL_DIR / "label_mapping.json"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {ckpt_path}")

    with open(mapping_path) as f:
        data = json.load(f)
    label2idx = data['label2idx']
    idx2label = {int(k): v for k, v in data['idx2label'].items()}
    n_classes = len(label2idx)

    model = BirdCNN(n_classes)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state'])
    model.eval().to(DEVICE)

    return model, label2idx, idx2label


@torch.no_grad()
def predict_soundscape_segment(model, audio_chunk: np.ndarray,
                                 all_labels: list,
                                 label2idx: dict) -> dict:
    """
    对5秒音频片段进行预测，返回每个物种的概率字典。
    """
    feat = extract_log_mel_spectrogram(audio_chunk)
    inp  = torch.tensor(feat).unsqueeze(0).to(DEVICE)
    logits = model(inp)
    probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    # 映射到全部234个标签（未见物种概率设为均值）
    default_prob = 1.0 / len(all_labels)
    result = {lbl: default_prob for lbl in all_labels}
    for idx, prob in enumerate(probs):
        lbl = label2idx.get(idx)   # 使用idx→label
        if lbl in result:
            result[lbl] = float(prob)
    return result


def generate_submission(model_name: str = "BirdCNN"):
    """
    生成 Kaggle 提交文件 submission.csv。

    逻辑:
      1. 读取 sample_submission.csv 获取 row_id 格式和物种列表
      2. 从 row_id 解析出测试文件名和时间窗口
      3. 对每个5秒窗口提取 log-mel 特征并预测
      4. 写入概率到提交文件
    """
    print("[Inference] 生成提交文件...")
    model, label2idx, idx2label = load_best_model(model_name)

    # 读取提交模板
    sub_df = pd.read_csv(SAMPLE_SUBMISSION_CSV)
    species_cols = [c for c in sub_df.columns if c != 'row_id']
    n_species = len(species_cols)
    print(f"  物种数: {n_species}")
    print(f"  Row数:  {len(sub_df)}")

    predictions = []
    for _, row in tqdm(sub_df.iterrows(), total=len(sub_df)):
        row_id = row['row_id']
        # row_id 格式: BC2026_Test_0001_S05_20250227_010002_5
        parts = row_id.rsplit('_', 1)
        filename = parts[0] + ".ogg"
        end_sec  = int(parts[1])
        start_sec = end_sec - 5

        fpath = TEST_SOUNDSCAPES_DIR / filename
        if not fpath.exists():
            # 测试集不可访问，填充均匀概率
            row_preds = {c: 1.0/n_species for c in species_cols}
        else:
            audio = load_audio(str(fpath), duration=DURATION,
                                offset=max(0, start_sec))
            row_preds = predict_soundscape_segment(
                model, audio, species_cols, idx2label
            )
        predictions.append(row_preds)

    pred_df = pd.DataFrame(predictions, columns=species_cols)
    result_df = pd.concat([sub_df[['row_id']], pred_df], axis=1)

    out_path = OUTPUT_DIR / "submission.csv"
    result_df.to_csv(out_path, index=False)
    print(f"  提交文件已保存: {out_path}")
    return result_df


def quick_predict(audio_path: str, model_name: str = "BirdCNN",
                   top_k: int = 5):
    """
    快速单文件预测（终端调用）。
    """
    print(f"[Predict] 音频: {audio_path}")
    model, label2idx, idx2label = load_best_model(model_name)
    audio = load_audio(audio_path)

    feat  = extract_log_mel_spectrogram(audio)
    inp   = torch.tensor(feat).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(inp)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    top_idx    = probs.argsort()[-top_k:][::-1]
    top_labels = [idx2label.get(i, str(i)) for i in top_idx]
    top_probs  = probs[top_idx]

    print(f"\n{'='*45}")
    print(f"{'排名':>4} {'物种代码':>12} {'置信度':>10}")
    print(f"{'-'*45}")
    for rank, (lbl, p) in enumerate(zip(top_labels, top_probs), 1):
        bar = "█" * int(p * 30)
        print(f"{rank:>4} {lbl:>12} {p:>9.2%} {bar}")
    print(f"{'='*45}")
    return list(zip(top_labels, top_probs.tolist()))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        quick_predict(sys.argv[1])
    else:
        print("用法: python inference.py <audio_file.ogg>")
        print("示例: python inference.py ../birdclef-2026/train_audio/rubthr1/XC12345.ogg")
