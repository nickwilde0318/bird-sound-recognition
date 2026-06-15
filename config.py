"""
=============================================================
BirdCLEF 2026 — 鸟类声音识别系统
配置文件 (config.py)
=============================================================
"""
import os
from pathlib import Path
import torch

# ─────────────────────────────────────────────
# 1. 路径配置  (根据本地实际位置修改 DATA_ROOT)
# ─────────────────────────────────────────────
DATA_ROOT = Path(r"D:\NNU\语音识别技术\大作业\birdclef-2026")

TRAIN_AUDIO_DIR          = DATA_ROOT / "train_audio"
TRAIN_SOUNDSCAPES_DIR    = DATA_ROOT / "train_soundscapes"
TEST_SOUNDSCAPES_DIR     = DATA_ROOT / "test_soundscapes"

TRAIN_CSV                = DATA_ROOT / "train.csv"
TAXONOMY_CSV             = DATA_ROOT / "taxonomy.csv"
SAMPLE_SUBMISSION_CSV    = DATA_ROOT / "sample_submission.csv"
TRAIN_SOUNDSCAPES_LABELS = DATA_ROOT / "train_soundscapes_labels.csv"

PROJECT_DIR  = Path(__file__).parent
CACHE_DIR    = PROJECT_DIR / "cache"
MODEL_DIR    = PROJECT_DIR / "models_saved"
OUTPUT_DIR   = PROJECT_DIR / "outputs"

for d in [CACHE_DIR, MODEL_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# 2. 音频参数
# ─────────────────────────────────────────────
SAMPLE_RATE = 32000
DURATION    = 5
N_SAMPLES   = SAMPLE_RATE * DURATION   # 160000

# ─────────────────────────────────────────────
# 3. 特征提取参数
# ─────────────────────────────────────────────
N_MFCC     = 40
N_MELS     = 128
N_FFT      = 1024
HOP_LENGTH = 320
FMIN       = 50
FMAX       = 14000
N_FRAMES   = (N_SAMPLES + HOP_LENGTH - 1) // HOP_LENGTH   # ≈ 500

# ─────────────────────────────────────────────
# 4. 数据集缩减参数
# ─────────────────────────────────────────────
TOP_N_CLASSES         = 30
MAX_SAMPLES_PER_CLASS = 60
RANDOM_STATE          = 42

# ─────────────────────────────────────────────
# 5. 训练参数
# ─────────────────────────────────────────────
TEST_SIZE          = 0.2
N_FOLDS            = 5
BATCH_SIZE         = 32
NUM_EPOCHS         = 60
LEARNING_RATE      = 1e-3
WEIGHT_DECAY       = 1e-4
EARLY_STOPPING_PAT = 10

# ─────────────────────────────────────────────
# 6. 设备
# ─────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABEL2IDX: dict = {}
IDX2LABEL: dict = {}

if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"Data root: {DATA_ROOT}")
