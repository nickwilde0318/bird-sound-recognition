"""
=============================================================
BirdCLEF 2026 — 主运行脚本 (run_pipeline.py)
=============================================================

一键执行完整流程：
  Step 1: 数据探索 (EDA)
  Step 2: 传统 ML (KNN / SVM / Random Forest)
  Step 3: 深度学习 (CNN / LSTM / Transformer)
  Step 4: 汇总比较

用法:
  python run_pipeline.py               # 运行全部步骤
  python run_pipeline.py --step ml     # 只运行传统ML
  python run_pipeline.py --step dl     # 只运行深度学习
  python run_pipeline.py --step eda    # 只运行EDA
=============================================================
"""

import argparse
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from config import OUTPUT_DIR, MODEL_DIR, RANDOM_STATE, TEST_SIZE, DEVICE
from dataset import build_dataset_df, prepare_ml_features, BirdAudioDataset
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader


# ──────────────────────────────────────────────────────────
# Step 1: 数据探索分析 (EDA)
# ──────────────────────────────────────────────────────────

def run_eda():
    print("\n" + "="*60)
    print("STEP 1: 数据探索分析 (EDA)")
    print("="*60)

    import pandas as pd

    # 读取元数据
    from config import TRAIN_CSV, TAXONOMY_CSV
    train_df = pd.read_csv(TRAIN_CSV)
    tax_df   = pd.read_csv(TAXONOMY_CSV)

    print(f"训练样本总数: {len(train_df)}")
    print(f"物种总数:     {train_df['primary_label'].nunique()}")
    print(f"数据来源分布:\n{train_df['collection'].value_counts()}")
    print(f"\n生物纲分布:\n{train_df['class_name'].value_counts()}")

    # 图1: 样本数量分布
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 前30个物种样本量
    top30 = train_df['primary_label'].value_counts().head(30)
    axes[0].bar(range(30), top30.values, color='steelblue')
    axes[0].set_xticks(range(30))
    axes[0].set_xticklabels(top30.index, rotation=90, fontsize=8)
    axes[0].set_xlabel("物种标签")
    axes[0].set_ylabel("样本数量")
    axes[0].set_title("Top-30 物种样本数量")

    # 评分分布
    axes[1].hist(train_df['rating'].dropna(), bins=20, color='darkorange',
                  edgecolor='white')
    axes[1].set_xlabel("录音评分")
    axes[1].set_ylabel("频次")
    axes[1].set_title("训练集录音质量评分分布")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_overview.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  EDA图表已保存: {OUTPUT_DIR / 'eda_overview.png'}")

    # 图2: 纲分布饼图
    fig, ax = plt.subplots(figsize=(8, 8))
    class_counts = train_df['class_name'].value_counts()
    ax.pie(class_counts.values, labels=class_counts.index,
           autopct='%1.1f%%', startangle=90)
    ax.set_title("训练集生物纲分布")
    plt.savefig(OUTPUT_DIR / "eda_class_pie.png", dpi=150, bbox_inches='tight')
    plt.close()

    return train_df, tax_df


# ──────────────────────────────────────────────────────────
# Step 2: 传统机器学习
# ──────────────────────────────────────────────────────────

def run_traditional_ml(df, l2i, i2l):
    print("\n" + "="*60)
    print("STEP 2: 传统机器学习模型")
    print("="*60)

    from traditional_ml import (train_knn, train_svm, train_random_forest,
                                  compare_models, save_ml_model,
                                  plot_confusion_matrix, plot_feature_importance,
                                  plot_tsne)
    from feature_extraction import get_feature_names

    # 提取特征
    X, y = prepare_ml_features(df, augment=True)
    print(f"手工特征维度: {X.shape}")

    # 划分数据集
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"训练集: {len(X_train)}  验证集: {len(X_val)}")

    results = []

    # KNN
    knn_r = train_knn(X_train, y_train, X_val, y_val, cv=False)
    results.append(knn_r)
    save_ml_model(knn_r, "knn")
    plot_confusion_matrix(y_val, knn_r['y_pred'], i2l, "KNN",
                          save_path=str(OUTPUT_DIR / "cm_knn.png"))

    # SVM
    svm_r = train_svm(X_train, y_train, X_val, y_val, cv=False)
    results.append(svm_r)
    save_ml_model(svm_r, "svm")
    plot_confusion_matrix(y_val, svm_r['y_pred'], i2l, "SVM",
                          save_path=str(OUTPUT_DIR / "cm_svm.png"))

    # Random Forest
    rf_r = train_random_forest(X_train, y_train, X_val, y_val, cv=False)
    results.append(rf_r)
    save_ml_model(rf_r, "rf")
    plot_confusion_matrix(y_val, rf_r['y_pred'], i2l, "Random Forest",
                          save_path=str(OUTPUT_DIR / "cm_rf.png"))

    # 特征重要性
    feat_names = get_feature_names()
    if len(feat_names) == X.shape[1]:
        plot_feature_importance(
            rf_r['feature_importances'], feat_names,
            save_path=str(OUTPUT_DIR / "rf_feature_importance.png")
        )

    # t-SNE 可视化
    plot_tsne(X, y, i2l, save_path=str(OUTPUT_DIR / "tsne.png"))

    # 对比
    comp_df = compare_models(
        results, save_path=str(OUTPUT_DIR / "ml_comparison.png")
    )
    comp_df.to_csv(OUTPUT_DIR / "ml_comparison.csv", index=False)

    return results


# ──────────────────────────────────────────────────────────
# Step 3: 深度学习
# ──────────────────────────────────────────────────────────

def run_deep_learning(df, l2i, i2l):
    print("\n" + "="*60)
    print("STEP 3: 深度学习模型")
    print("="*60)

    from models import BirdCNN, BirdLSTM, BirdTransformer
    from train_dl import train_model, compare_dl_models

    n_classes = len(l2i)
    indices   = np.arange(len(df))
    train_idx, val_idx = train_test_split(
        indices, test_size=TEST_SIZE, stratify=df['label_idx'].values,
        random_state=RANDOM_STATE
    )
    train_df_sub = df.iloc[train_idx].reset_index(drop=True)
    val_df_sub   = df.iloc[val_idx].reset_index(drop=True)

    dl_results = []

    # ── 1. CNN
    print("\n[CNN] Log-Mel Spectrogram → CNN")
    train_ds = BirdAudioDataset(train_df_sub, mode='logmel', augment=True)
    val_ds   = BirdAudioDataset(val_df_sub,   mode='logmel', augment=False)
    tr_ld = DataLoader(train_ds, batch_size=32, shuffle=True,
                       num_workers=0, pin_memory=(DEVICE.type=='cuda'))
    vl_ld = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=0)
    cnn   = BirdCNN(n_classes)
    cnn_r = train_model(cnn, tr_ld, vl_ld, "BirdCNN",
                         n_epochs=40, patience=8)
    dl_results.append(cnn_r)

    # ── 2. LSTM
    print("\n[LSTM] MFCC Sequence → BiLSTM")
    train_ds2 = BirdAudioDataset(train_df_sub, mode='mfcc_seq', augment=True)
    val_ds2   = BirdAudioDataset(val_df_sub,   mode='mfcc_seq', augment=False)
    tr_ld2 = DataLoader(train_ds2, batch_size=32, shuffle=True,  num_workers=0)
    vl_ld2 = DataLoader(val_ds2,   batch_size=32, shuffle=False, num_workers=0)
    lstm   = BirdLSTM(n_classes)
    lstm_r = train_model(lstm, tr_ld2, vl_ld2, "BirdLSTM",
                          n_epochs=40, patience=8)
    dl_results.append(lstm_r)

    # ── 3. Transformer
    print("\n[Transformer] MFCC Sequence → Transformer")
    tf   = BirdTransformer(n_classes)
    tf_r = train_model(tf, tr_ld2, vl_ld2, "BirdTransformer",
                        n_epochs=40, patience=8)
    dl_results.append(tf_r)

    # 对比
    compare_dl_models(dl_results,
                       save_path=str(OUTPUT_DIR / "dl_comparison.png"))
    return dl_results


# ──────────────────────────────────────────────────────────
# Step 4: 汇总所有模型
# ──────────────────────────────────────────────────────────

def summarize_all(ml_results, dl_results):
    print("\n" + "="*60)
    print("STEP 4: 汇总比较 — 所有模型")
    print("="*60)

    rows = []
    for r in ml_results:
        rows.append({'模型': r['name'], '类型': '传统ML',
                     '验证F1': r['val_f1'], '验证Acc': r['val_acc']})
    for r in dl_results:
        rows.append({'模型': r['model_name'], '类型': '深度学习',
                     '验证F1': r['best_val_f1'], '验证Acc': '-'})

    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    summary.to_csv(OUTPUT_DIR / "final_summary.csv", index=False)

    # 可视化
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['steelblue' if t=='传统ML' else 'darkorange'
              for t in summary['类型']]
    f1_vals = pd.to_numeric(summary['验证F1'], errors='coerce')
    bars = ax.bar(summary['模型'], f1_vals, color=colors)
    ax.set_ylabel("验证 F1 Score (macro)")
    ax.set_title("所有模型性能总览")
    ax.set_ylim(0, 1.0)
    for bar, f1 in zip(bars, f1_vals):
        if not np.isnan(f1):
            ax.text(bar.get_x() + bar.get_width()/2, f1 + 0.01,
                    f'{f1:.3f}', ha='center', fontsize=10)

    # 图例
    from matplotlib.patches import Patch
    legend_elements = [Patch(color='steelblue', label='传统ML'),
                       Patch(color='darkorange', label='深度学习')]
    ax.legend(handles=legend_elements)
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "all_models_summary.png",
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  汇总图已保存: {OUTPUT_DIR / 'all_models_summary.png'}")
    print(f"  汇总表已保存: {OUTPUT_DIR / 'final_summary.csv'}")


# ──────────────────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="BirdCLEF 2026 完整流程")
    parser.add_argument('--step', type=str, default='all',
                        choices=['all', 'eda', 'ml', 'dl'],
                        help='运行哪个步骤: all / eda / ml / dl')
    args = parser.parse_args()

    print("\n" + "★"*60)
    print("     BirdCLEF 2026 — 鸟类声音识别系统  启动")
    print("★"*60)
    print(f"运算设备: {DEVICE}")
    print(f"步骤: {args.step}")

    # 构建数据集
    df, l2i, i2l = build_dataset_df()

    if args.step in ('all', 'eda'):
        run_eda()

    ml_results, dl_results = [], []

    if args.step in ('all', 'ml'):
        ml_results = run_traditional_ml(df, l2i, i2l)

    if args.step in ('all', 'dl'):
        dl_results = run_deep_learning(df, l2i, i2l)

    if args.step == 'all' and ml_results and dl_results:
        summarize_all(ml_results, dl_results)

    print("\n" + "★"*60)
    print("     所有步骤已完成！结果保存在 outputs/ 目录")
    print("★"*60)


if __name__ == "__main__":
    main()
