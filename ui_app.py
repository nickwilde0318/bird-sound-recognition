"""
=============================================================
BirdCLEF 2026 — 用户界面 (ui_app.py)
=============================================================

基于 Gradio 的 Web 界面，支持:
  - 上传或录制音频文件
  - 选择识别模型（CNN / LSTM / Transformer / 随机森林）
  - 实时可视化特征（MFCC、Log-Mel、音高轨迹）
  - 显示 Top-5 预测结果及概率

运行方式:
  python ui_app.py
然后在浏览器打开 http://127.0.0.1:7860
=============================================================
"""

import numpy as np
import torch
import pickle
import json
import io
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

from config import (DEVICE, MODEL_DIR, SAMPLE_RATE, DURATION,
                    IDX2LABEL, LABEL2IDX, N_MELS)
from feature_extraction import (load_audio, extract_log_mel_spectrogram,
                                  extract_mfcc_sequence, extract_all_features,
                                  extract_pitch, extract_volume,
                                  extract_rate, extract_timbre)
from models import BirdCNN, BirdLSTM, BirdTransformer

# ── 物种信息表（从 taxonomy.csv 构建）
import pandas as pd
from config import TAXONOMY_CSV

try:
    TAX_DF = pd.read_csv(TAXONOMY_CSV)
    LABEL_INFO = dict(zip(TAX_DF['primary_label'].astype(str),
                           TAX_DF['common_name']))
    SCI_INFO   = dict(zip(TAX_DF['primary_label'].astype(str),
                           TAX_DF['scientific_name']))
    CLASS_INFO  = dict(zip(TAX_DF['primary_label'].astype(str),
                            TAX_DF['class_name']))
except Exception:
    LABEL_INFO = {}
    SCI_INFO   = {}
    CLASS_INFO = {}

# ──────────────────────────────────────────────────────────
# A. 模型加载
# ──────────────────────────────────────────────────────────

_model_cache = {}

def load_model(model_name: str, n_classes: int):
    """懒加载深度学习模型"""
    if model_name in _model_cache:
        return _model_cache[model_name]

    ckpt_path = MODEL_DIR / f"{model_name}_best.pth"
    if not ckpt_path.exists():
        return None

    if model_name == "BirdCNN":
        model = BirdCNN(n_classes)
    elif model_name == "BirdLSTM":
        model = BirdLSTM(n_classes)
    elif model_name == "BirdTransformer":
        model = BirdTransformer(n_classes)
    else:
        return None

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state'])
    model.eval().to(DEVICE)
    _model_cache[model_name] = model
    return model


def load_ml_model_cached(name: str):
    """加载传统ML模型"""
    if name in _model_cache:
        return _model_cache[name]
    path = MODEL_DIR / f"{name}_model.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        result = pickle.load(f)
    _model_cache[name] = result
    return result


def load_label_mapping():
    """加载标签映射（从训练时保存的 JSON）"""
    mapping_path = MODEL_DIR / "label_mapping.json"
    if mapping_path.exists():
        with open(mapping_path) as f:
            data = json.load(f)
        LABEL2IDX.update(data['label2idx'])
        IDX2LABEL.update({int(k): v for k, v in data['idx2label'].items()})
        return len(LABEL2IDX)
    return 0


# ──────────────────────────────────────────────────────────
# B. 推理函数
# ──────────────────────────────────────────────────────────

@torch.no_grad()
def predict_with_dl(audio: np.ndarray, model_name: str,
                     n_classes: int, top_k: int = 5):
    """深度学习模型推理"""
    model = load_model(model_name, n_classes)
    if model is None:
        return None

    if model_name == "BirdCNN":
        feat = extract_log_mel_spectrogram(audio)   # (1, 128, 500)
        inp  = torch.tensor(feat).unsqueeze(0).to(DEVICE)
    else:
        feat = extract_mfcc_sequence(audio)          # (500, 40)
        inp  = torch.tensor(feat).unsqueeze(0).to(DEVICE)

    logits = model(inp)
    probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    top_idx  = probs.argsort()[-top_k:][::-1]
    top_labels = [IDX2LABEL.get(i, str(i)) for i in top_idx]
    top_probs  = probs[top_idx].tolist()
    return list(zip(top_labels, top_probs))


def predict_with_ml(audio: np.ndarray, model_name: str,
                     top_k: int = 5):
    """传统ML模型推理"""
    result = load_ml_model_cached(model_name)
    if result is None:
        return None

    feat = extract_all_features(audio).reshape(1, -1)
    scaler = result.get('scaler')
    if scaler:
        feat = scaler.transform(feat)
    pca = result.get('pca')
    if pca:
        feat = pca.transform(feat)

    model = result['model']
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(feat)[0]
        top_idx = probs.argsort()[-top_k:][::-1]
        top_labels = [IDX2LABEL.get(i, str(i)) for i in top_idx]
        top_probs  = probs[top_idx].tolist()
    else:
        pred = model.predict(feat)[0]
        top_labels = [IDX2LABEL.get(pred, str(pred))]
        top_probs  = [1.0]

    return list(zip(top_labels, top_probs))


# ──────────────────────────────────────────────────────────
# C. 可视化函数
# ──────────────────────────────────────────────────────────

def visualize_audio(audio: np.ndarray) -> plt.Figure:
    """生成音频可视化图（4个子图）"""
    import librosa
    from config import N_FFT, HOP_LENGTH, FMIN, FMAX

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    t = np.linspace(0, DURATION, len(audio))

    # 1. 波形
    ax = axes[0, 0]
    ax.plot(t, audio, color='steelblue', linewidth=0.5)
    ax.set_title("波形 (Waveform)")
    ax.set_xlabel("时间 (秒)")
    ax.set_ylabel("振幅")
    ax.set_xlim(0, DURATION)

    # 2. Log-Mel 频谱图
    ax = axes[0, 1]
    mel = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT,
        hop_length=HOP_LENGTH, fmin=FMIN, fmax=FMAX
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(log_mel, sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
                                    x_axis='time', y_axis='mel',
                                    fmin=FMIN, fmax=FMAX, ax=ax)
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    ax.set_title("Log-Mel 频谱图")

    # 3. MFCC
    ax = axes[1, 0]
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=40,
                                  n_fft=N_FFT, hop_length=HOP_LENGTH)
    img2 = librosa.display.specshow(mfcc, sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
                                     x_axis='time', ax=ax)
    fig.colorbar(img2, ax=ax)
    ax.set_title("MFCC (40系数)")
    ax.set_ylabel("MFCC 系数编号")

    # 4. 音高轨迹 + 能量
    ax = axes[1, 1]
    f0, voiced, _ = librosa.pyin(audio, fmin=FMIN, fmax=FMAX,
                                   sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
                                   fill_na=0.0)
    times = librosa.times_like(f0, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=audio, hop_length=HOP_LENGTH)[0]
    rms_norm = rms / (rms.max() + 1e-8) * (FMAX * 0.8)
    ax.plot(times, np.where(f0 > 0, f0, np.nan),
            color='red', label='音高 F0', linewidth=1.5)
    ax.fill_between(times, rms_norm, alpha=0.3, color='green', label='能量(归一化)')
    ax.set_xlabel("时间 (秒)")
    ax.set_ylabel("频率 (Hz)")
    ax.set_title("音高轨迹 & 能量包络")
    ax.legend(fontsize=9)
    ax.set_xlim(0, DURATION)

    plt.suptitle("音频特征分析", fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def format_prediction_table(predictions):
    """将预测结果格式化为 Markdown 表格"""
    if not predictions:
        return "❌ 模型尚未训练或加载失败。请先运行 run_pipeline.py"

    rows = ["| 排名 | 物种代码 | 中文/英文名 | 学名 | 置信度 |",
            "|------|----------|------------|------|--------|"]
    for rank, (label, prob) in enumerate(predictions, 1):
        common = LABEL_INFO.get(label, "—")
        sci    = SCI_INFO.get(label, "—")
        bar    = "█" * int(prob * 20) + "░" * (20 - int(prob * 20))
        rows.append(f"| {rank} | `{label}` | {common} | *{sci}* | "
                    f"{prob:.1%} {bar} |")
    return "\n".join(rows)


# ──────────────────────────────────────────────────────────
# D. Gradio 界面
# ──────────────────────────────────────────────────────────

def run_ui():
    try:
        import gradio as gr
    except ImportError:
        print("[ERROR] 请先安装 Gradio: pip install gradio")
        return

    # 加载标签映射
    n_classes = load_label_mapping()
    if n_classes == 0:
        # 从taxonomy读取备用
        try:
            df = pd.read_csv(TAXONOMY_CSV)
            labels = sorted(df['primary_label'].astype(str).tolist())
            for i, lbl in enumerate(labels):
                LABEL2IDX[lbl] = i
                IDX2LABEL[i]   = lbl
            n_classes = len(labels)
        except Exception:
            n_classes = 234

    def process_audio(audio_file, model_choice):
        """Gradio 回调函数"""
        if audio_file is None:
            return None, "请上传音频文件 (.ogg / .wav / .mp3)"

        # 加载音频
        audio = load_audio(audio_file)

        # 基本信息
        info_lines = [
            f"**音频长度**: {len(audio)/SAMPLE_RATE:.2f} 秒",
            f"**采样率**: {SAMPLE_RATE} Hz",
            f"**信噪比 (估算)**: {10*np.log10(audio.var()+1e-8):.1f} dB",
        ]

        # 特征摘要
        vol = extract_volume(audio)
        rate = extract_rate(audio)
        info_lines += [
            f"\n**音量 (RMS均值)**: {vol[0]:.4f}",
            f"**动态范围**: {vol[4]:.1f} dB",
            f"**节奏 (Tempo)**: {rate[0]:.1f} BPM",
            f"**Onset密度**: {rate[1]:.1f} 次/秒",
        ]

        # 推理
        model_map = {
            "CNN (Log-Mel)":   ("BirdCNN",     "dl"),
            "LSTM (MFCC)":     ("BirdLSTM",    "dl"),
            "Transformer (MFCC)": ("BirdTransformer", "dl"),
            "Random Forest":   ("rf",           "ml"),
            "KNN":             ("knn",          "ml"),
            "SVM":             ("svm",          "ml"),
        }
        model_key, model_type = model_map.get(model_choice, ("BirdCNN", "dl"))

        if model_type == "dl":
            preds = predict_with_dl(audio, model_key, n_classes)
        else:
            preds = predict_with_ml(audio, model_key)

        pred_md = format_prediction_table(preds)

        # 可视化
        fig = visualize_audio(audio)

        return fig, "\n".join(info_lines) + "\n\n---\n\n" + pred_md

    # 界面布局
    with gr.Blocks(title="BirdCLEF 2026 — 鸟类声音识别",
                   theme=gr.themes.Soft()) as demo:

        gr.Markdown("""
# 🐦 BirdCLEF 2026 — 鸟类声音智能识别系统

**Pantanal 生物多样性热点区域 鸟类/两栖类/昆虫音频识别**

上传 `.ogg` / `.wav` / `.mp3` 音频文件，系统将自动提取特征并识别物种。
        """)

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(
                    label="🎙️ 上传音频 (推荐 5秒 .ogg 文件)",
                    type="filepath",
                    sources=["upload", "microphone"]
                )
                model_dropdown = gr.Dropdown(
                    choices=["CNN (Log-Mel)", "LSTM (MFCC)",
                             "Transformer (MFCC)", "Random Forest",
                             "KNN", "SVM"],
                    value="CNN (Log-Mel)",
                    label="🤖 选择识别模型"
                )
                run_btn = gr.Button("🔍 开始识别", variant="primary", size="lg")

                gr.Markdown("""
**模型说明:**
- **CNN**: 将频谱图当作图像处理（深度学习）
- **LSTM**: 处理 MFCC 时间序列（深度学习）
- **Transformer**: Self-Attention 全局建模（深度学习）
- **Random Forest**: 手工特征 + 集成决策树
- **KNN/SVM**: 经典分类器
                """)

            with gr.Column(scale=2):
                vis_output  = gr.Plot(label="🔊 音频特征可视化")
                info_output = gr.Markdown(label="📊 识别结果")

        run_btn.click(
            fn=process_audio,
            inputs=[audio_input, model_dropdown],
            outputs=[vis_output, info_output]
        )

        gr.Examples(
            examples=[],
            inputs=audio_input,
            label="示例音频 (可在此处添加 .ogg 文件路径)"
        )

        gr.Markdown("""
---
**技术栈**: LibROSA · PyTorch · Scikit-Learn · Gradio  
**特征**: MFCC · Log-Mel Spectrogram · 音高(pYIN) · 音量(RMS) · 音色 · 节奏  
**模型**: CNN · BiLSTM · Transformer · KNN · SVM · Random Forest
        """)

    demo.launch(server_name="0.0.0.0", server_port=7860,
                share=False, show_error=True)


if __name__ == "__main__":
    run_ui()
