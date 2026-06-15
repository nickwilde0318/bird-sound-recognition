"""
=============================================================
BirdCLEF 2026 — 传统机器学习模型 (traditional_ml.py)
=============================================================

实现三种传统机器学习方法并进行5折交叉验证：

1. K近邻 (KNN)        — 基于特征空间距离
2. 支持向量机 (SVM)   — 最大间隔分类器
3. 随机森林 (RF)      — 集成决策树

附: 主成分分析 (PCA) 降维可视化
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                      GridSearchCV, train_test_split)
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                               confusion_matrix)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from config import (N_FOLDS, RANDOM_STATE, TEST_SIZE,
                    MODEL_DIR, OUTPUT_DIR, CACHE_DIR)


# ──────────────────────────────────────────────────────────
# A. 数据预处理
# ──────────────────────────────────────────────────────────

def preprocess_features(X_train: np.ndarray, X_val: np.ndarray = None):
    """
    特征标准化：均值归零，方差归一。
    
    ⚠️  StandardScaler 只在训练集上 fit，再 transform 验证/测试集，
    避免数据泄漏。
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    if X_val is not None:
        X_val_scaled = scaler.transform(X_val)
        return X_train_scaled, X_val_scaled, scaler
    return X_train_scaled, scaler


def pca_reduce(X: np.ndarray, n_components: int = 50, scaler=None):
    """
    PCA 降维。

    传统 ML 特征维度较高（~300维），PCA 可以：
    1. 去除冗余信息
    2. 减少计算量
    3. 可视化特征分布
    
    返回: (X_reduced, pca_object)
    """
    if scaler is not None:
        X = scaler.transform(X) if hasattr(scaler, 'transform') else X
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_.cumsum()[-1]
    print(f"[PCA] {n_components} 个主成分解释方差: {explained:.1%}")
    return X_pca, pca


# ──────────────────────────────────────────────────────────
# B. 各模型训练
# ──────────────────────────────────────────────────────────

def train_knn(X_train, y_train, X_val, y_val,
              cv: bool = True) -> dict:
    """
    K 近邻分类器 (KNN)
    ───────────────────────────────────────────────
    原理：
      对测试样本，找到训练集中最近的 k 个邻居，
      以多数投票决定类别。

    超参数搜索：k ∈ {3, 5, 7, 11, 15}

    KNN 的主要挑战：
      - 高维特征空间中"维度灾难"（距离度量失效）
      - 需要特征标准化
      - 预测时计算全部训练样本距离，较慢
    """
    print("\n[KNN] 训练 K 近邻分类器...")

    # 特征标准化
    X_tr_s, X_val_s, scaler = preprocess_features(X_train, X_val)

    if cv:
        param_grid = {'n_neighbors': [3, 5, 7, 11, 15],
                      'weights': ['uniform', 'distance'],
                      'metric': ['euclidean', 'cosine']}
        knn = GridSearchCV(KNeighborsClassifier(), param_grid,
                            cv=StratifiedKFold(N_FOLDS),
                            scoring='f1_macro', n_jobs=-1, verbose=1)
        knn.fit(X_tr_s, y_train)
        best_params = knn.best_params_
        model = knn.best_estimator_
    else:
        model = KNeighborsClassifier(n_neighbors=7, weights='distance')
        model.fit(X_tr_s, y_train)
        best_params = {}

    y_pred = model.predict(X_val_s)
    acc = accuracy_score(y_val, y_pred)
    f1  = f1_score(y_val, y_pred, average='macro', zero_division=0)

    print(f"  准确率 (Acc): {acc:.4f}   F1 (macro): {f1:.4f}")
    print(f"  最优参数: {best_params}")

    # 5折交叉验证（在训练集上）
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                           random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_tr_s, y_train,
                                 cv=skf, scoring='f1_macro', n_jobs=-1)
    print(f"  5折 CV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return {
        'model': model, 'scaler': scaler,
        'val_acc': acc, 'val_f1': f1,
        'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
        'y_pred': y_pred, 'best_params': best_params,
        'name': 'KNN'
    }


def train_svm(X_train, y_train, X_val, y_val,
              cv: bool = True) -> dict:
    """
    支持向量机 (SVM)
    ───────────────────────────────────────────────
    原理：
      在特征空间中寻找最大间隔超平面，将不同类别分开。
      使用 RBF（径向基）核函数将数据映射到高维空间，
      处理非线性可分问题。

    关键超参数：
      C  : 正则化参数（软间隔惩罚），越大越拟合训练集
      γ  : RBF 核宽度，越大越局部化

    SVM 通常在中等规模数据集上表现出色，
    对高维特征鲁棒（原始特征维度 ≈ 300）。
    """
    print("\n[SVM] 训练支持向量机...")

    X_tr_s, X_val_s, scaler = preprocess_features(X_train, X_val)

    # PCA 降维加速 SVM
    X_tr_pca, pca = pca_reduce(X_tr_s, n_components=100)
    X_val_pca = pca.transform(X_val_s)

    if cv:
        param_grid = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto']}
        svm = GridSearchCV(
            SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE),
            param_grid, cv=StratifiedKFold(3),
            scoring='f1_macro', n_jobs=-1, verbose=1
        )
        svm.fit(X_tr_pca, y_train)
        best_params = svm.best_params_
        model = svm.best_estimator_
    else:
        model = SVC(kernel='rbf', C=10, gamma='scale',
                    probability=True, random_state=RANDOM_STATE)
        model.fit(X_tr_pca, y_train)
        best_params = {}

    y_pred = model.predict(X_val_pca)
    acc = accuracy_score(y_val, y_pred)
    f1  = f1_score(y_val, y_pred, average='macro', zero_division=0)

    print(f"  准确率 (Acc): {acc:.4f}   F1 (macro): {f1:.4f}")
    print(f"  最优参数: {best_params}")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                           random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_tr_pca, y_train,
                                 cv=skf, scoring='f1_macro', n_jobs=-1)
    print(f"  5折 CV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return {
        'model': model, 'scaler': scaler, 'pca': pca,
        'val_acc': acc, 'val_f1': f1,
        'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
        'y_pred': y_pred, 'best_params': best_params,
        'name': 'SVM'
    }


def train_random_forest(X_train, y_train, X_val, y_val,
                         cv: bool = True) -> dict:
    """
    随机森林 (Random Forest)
    ───────────────────────────────────────────────
    原理：
      构建多棵决策树（每棵树在随机特征子集上训练），
      通过多数投票进行集成预测（Bagging）。

    优势：
      1. 无需特征标准化
      2. 提供特征重要性排名
      3. 对过拟合有较强抵抗力
      4. 可并行训练，速度快

    关键超参数：
      n_estimators : 决策树数量
      max_depth    : 最大树深（防止过拟合）
      max_features : 每次分裂考虑的特征数
    """
    print("\n[Random Forest] 训练随机森林...")

    X_tr_s, X_val_s, scaler = preprocess_features(X_train, X_val)

    if cv:
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [None, 20],
            'min_samples_split': [2, 5],
        }
        rf = GridSearchCV(
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            param_grid, cv=StratifiedKFold(3),
            scoring='f1_macro', n_jobs=-1, verbose=1
        )
        rf.fit(X_tr_s, y_train)
        best_params = rf.best_params_
        model = rf.best_estimator_
    else:
        model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE,
                                        n_jobs=-1)
        model.fit(X_tr_s, y_train)
        best_params = {}

    y_pred = model.predict(X_val_s)
    acc = accuracy_score(y_val, y_pred)
    f1  = f1_score(y_val, y_pred, average='macro', zero_division=0)

    print(f"  准确率 (Acc): {acc:.4f}   F1 (macro): {f1:.4f}")
    print(f"  最优参数: {best_params}")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                           random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_tr_s, y_train,
                                 cv=skf, scoring='f1_macro', n_jobs=-1)
    print(f"  5折 CV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return {
        'model': model, 'scaler': scaler,
        'val_acc': acc, 'val_f1': f1,
        'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
        'y_pred': y_pred, 'best_params': best_params,
        'feature_importances': model.feature_importances_,
        'name': 'Random Forest'
    }


# ──────────────────────────────────────────────────────────
# C. 可视化与评估
# ──────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, labels, title: str,
                           save_path: str = None, top_n: int = 20):
    """绘制混淆矩阵（只显示前 top_n 个类别，避免过于密集）"""
    # 只取出现最多的 top_n 类别
    from collections import Counter
    top_labels_idx = [i for i, _ in Counter(y_true).most_common(top_n)]
    mask = np.isin(y_true, top_labels_idx)
    y_t = y_true[mask]
    y_p = y_pred[mask]

    label_names = [labels.get(i, str(i)) for i in sorted(set(y_t))]
    cm = confusion_matrix(y_t, y_p, labels=sorted(set(y_t)))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cm_norm, annot=False, fmt='.2f', cmap='Blues',
                xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_title(f"混淆矩阵 - {title}", fontsize=14)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  混淆矩阵已保存: {save_path}")
    plt.close()


def plot_feature_importance(importances, feature_names, top_n=30,
                             save_path=None):
    """绘制随机森林特征重要性 Top-N"""
    idx = np.argsort(importances)[-top_n:][::-1]
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(range(top_n), importances[idx][::-1], color='steelblue')
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in idx[::-1]], fontsize=9)
    ax.set_xlabel("特征重要性 (基尼不纯度减少量)")
    ax.set_title(f"随机森林 Top-{top_n} 重要特征")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_tsne(X, y, labels, save_path=None, n_samples=1000):
    """t-SNE 可视化特征空间分布"""
    print("[t-SNE] 降维可视化 ...")
    if len(X) > n_samples:
        idx = np.random.choice(len(X), n_samples, replace=False)
        X_s, y_s = X[idx], y[idx]
    else:
        X_s, y_s = X, y

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_s)
    pca_for_tsne = PCA(n_components=50, random_state=RANDOM_STATE)
    X_pca = pca_for_tsne.fit_transform(X_scaled)
    X_tsne = TSNE(n_components=2, random_state=RANDOM_STATE,
                   perplexity=30).fit_transform(X_pca)

    n_cls = len(set(y_s))
    colors = plt.cm.tab20(np.linspace(0, 1, min(n_cls, 20)))

    fig, ax = plt.subplots(figsize=(12, 10))
    for i, cls in enumerate(sorted(set(y_s))):
        mask = y_s == cls
        ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                   c=[colors[i % 20]], label=labels.get(cls, str(cls)),
                   alpha=0.6, s=15)
    ax.set_title("t-SNE 特征空间可视化")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left',
              fontsize=7, ncol=2)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def compare_models(results: list, save_path=None):
    """
    汇总对比所有模型的性能。
    """
    model_names = [r['name'] for r in results]
    val_accs    = [r['val_acc'] for r in results]
    val_f1s     = [r['val_f1'] for r in results]
    cv_means    = [r['cv_mean'] for r in results]
    cv_stds     = [r['cv_std'] for r in results]

    # 打印表格
    print("\n" + "="*65)
    print(f"{'模型':<20} {'验证Acc':>10} {'验证F1':>10} "
          f"{'CV F1均值':>10} {'CV F1±':>10}")
    print("-"*65)
    for r in results:
        print(f"{r['name']:<20} {r['val_acc']:>10.4f} {r['val_f1']:>10.4f} "
              f"{r['cv_mean']:>10.4f} ±{r['cv_std']:>8.4f}")
    print("="*65)

    # 柱状图
    x = np.arange(len(model_names))
    width = 0.3
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width, val_accs, width, label='验证准确率', color='steelblue')
    ax.bar(x,         val_f1s,  width, label='验证 F1 (macro)', color='darkorange')
    ax.bar(x + width, cv_means, width, label='CV F1 均值',
           color='green', alpha=0.7,
           yerr=cv_stds, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=12)
    ax.set_ylabel("分数")
    ax.set_title("传统机器学习模型性能对比")
    ax.legend()
    ax.set_ylim(0, 1.0)
    for i, (a, f, c) in enumerate(zip(val_accs, val_f1s, cv_means)):
        ax.text(i - width, a + 0.01, f'{a:.3f}', ha='center', fontsize=9)
        ax.text(i,         f + 0.01, f'{f:.3f}', ha='center', fontsize=9)
        ax.text(i + width, c + 0.01, f'{c:.3f}', ha='center', fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n  对比图已保存: {save_path}")
    plt.close()
    return pd.DataFrame({
        '模型': model_names, '验证Acc': val_accs,
        '验证F1': val_f1s, 'CV_F1均值': cv_means, 'CV_F1标准差': cv_stds
    })


# ──────────────────────────────────────────────────────────
# D. 保存 / 加载模型
# ──────────────────────────────────────────────────────────

def save_ml_model(result: dict, name: str):
    path = MODEL_DIR / f"{name}_model.pkl"
    with open(path, "wb") as f:
        pickle.dump(result, f)
    print(f"[Save] 模型已保存: {path}")


def load_ml_model(name: str) -> dict:
    path = MODEL_DIR / f"{name}_model.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


# ──────────────────────────────────────────────────────────
# 独立运行入口
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dataset import build_dataset_df, prepare_ml_features
    from sklearn.model_selection import train_test_split

    print("=" * 60)
    print("BirdCLEF 2026 — 传统机器学习训练")
    print("=" * 60)

    # 1. 构建数据集
    df, l2i, i2l = build_dataset_df()

    # 2. 提取手工特征
    X, y = prepare_ml_features(df, augment=False)
    print(f"特征矩阵: {X.shape}  标签: {y.shape}")

    # 3. 划分训练集/验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 4. 训练三种模型（quick mode，不做网格搜索）
    results = []
    knn_res = train_knn(X_train, y_train, X_val, y_val, cv=False)
    results.append(knn_res)
    save_ml_model(knn_res, "knn")

    svm_res = train_svm(X_train, y_train, X_val, y_val, cv=False)
    results.append(svm_res)
    save_ml_model(svm_res, "svm")

    rf_res  = train_random_forest(X_train, y_train, X_val, y_val, cv=False)
    results.append(rf_res)
    save_ml_model(rf_res, "random_forest")

    # 5. 对比
    compare_df = compare_models(
        results, save_path=str(OUTPUT_DIR / "ml_comparison.png")
    )
    compare_df.to_csv(OUTPUT_DIR / "ml_comparison.csv", index=False)

    # 6. 混淆矩阵
    for r in results:
        plot_confusion_matrix(
            y_val, r['y_pred'], i2l,
            title=r['name'],
            save_path=str(OUTPUT_DIR / f"cm_{r['name'].lower().replace(' ', '_')}.png")
        )

    print("\n✅ 传统ML训练完成！")
