"""
保存标签映射到 JSON（供 UI 和推理使用）。
在 run_pipeline.py 完成训练后运行一次即可。
"""
import json
from dataset import build_dataset_df
from config import MODEL_DIR

df, l2i, i2l = build_dataset_df()

mapping = {
    'label2idx': {str(k): v for k, v in l2i.items()},
    'idx2label': {str(k): v for k, v in i2l.items()},
    'n_classes': len(l2i)
}

out = MODEL_DIR / "label_mapping.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(mapping, f, ensure_ascii=False, indent=2)
print(f"标签映射已保存 ({len(l2i)} 个物种): {out}")
