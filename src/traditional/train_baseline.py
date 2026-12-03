"""Train & evaluate traditional CV (Lab/HSV color features + ML) baselines.

Compares LogisticRegression, RandomForest, and RBF-SVM on the cropped single-fruit
cherry tomato dataset (data/processed/single_fruit/).

Outputs:
  - outputs/traditional/metrics.json
  - outputs/traditional/confusion_matrix.png
  - outputs/traditional/feature_importance.png
  - weights/traditional_best.joblib

Usage:
  python -m src.traditional.train_baseline
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.common import (
    CLASS_NAMES,
    DEFAULT_SINGLE_FRUIT_DIR,
    NAME_TO_ID,
    PROJECT_ROOT,
)
from src.traditional.color_features import extract_color_features, get_feature_names

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_dataset_features(
    data_dir: Path,
    use_clahe: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    meta_path = data_dir / "metadata.csv"
    X_train, y_train, X_val, y_val = [], [], [], []

    with meta_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        img_path = data_dir / row["crop_rel_path"]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        feat = extract_color_features(bgr, use_clahe=use_clahe)
        label = NAME_TO_ID[row["class_name"]]
        if row["split"] == "train":
            X_train.append(feat)
            y_train.append(label)
        else:
            X_val.append(feat)
            y_val.append(label)

    return (
        np.asarray(X_train, dtype=np.float32),
        np.asarray(y_train, dtype=np.int64),
        np.asarray(X_val, dtype=np.float32),
        np.asarray(y_val, dtype=np.int64),
    )


def plot_confusion_matrices(results: dict, out_path: Path) -> None:
    model_names = list(results.keys())
    fig, axes = plt.subplots(1, len(model_names), figsize=(5.2 * len(model_names), 4.6), dpi=160)
    if len(model_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, model_names):
        cm = np.array(results[name]["confusion_matrix"])
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=ax,
            cbar=False,
        )
        ax.set_title(
            f"{name}\nAcc={results[name]['accuracy']*100:.2f}% | Macro-F1={results[name]['macro_f1']*100:.2f}%",
            fontsize=10.5,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.suptitle("Traditional Lab/HSV Color Features + ML Baselines (Val: 1,470 Cherry Tomatoes)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_feature_importance(rf_model: RandomForestClassifier, out_path: Path, top_k: int = 15) -> None:
    names = get_feature_names()
    importances = rf_model.feature_importances_
    idx = np.argsort(importances)[-top_k:]

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=160)
    ax.barh([names[i] for i in idx], importances[idx], color="#3b82f6", alpha=0.88)
    ax.set_title(f"Top-{top_k} Most Important Color Features (RandomForest)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Feature Importance")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train traditional CV ripeness baselines.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_SINGLE_FRUIT_DIR)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "traditional")
    parser.add_argument("--weights-dir", type=Path, default=PROJECT_ROOT / "weights")
    parser.add_argument("--no-clahe", action="store_true", help="Disable Lab CLAHE illumination normalization.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Extracting Lab/HSV color features (CLAHE={not args.no_clahe})...")
    X_train, y_train, X_val, y_val = load_dataset_features(args.data_dir, use_clahe=not args.no_clahe)
    feat_time = time.perf_counter() - t0
    print(f"Extracted features in {feat_time:.1f}s | Train={X_train.shape}, Val={X_val.shape}")

    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=42)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=16, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=42
        ),
        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=3.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
        ]),
    }

    results: dict = {}
    best_name = ""
    best_f1 = -1.0
    best_model = None

    for name, model in models.items():
        ts = time.perf_counter()
        model.fit(X_train, y_train)
        train_s = time.perf_counter() - ts

        ti = time.perf_counter()
        y_pred = model.predict(X_val)
        infer_ms = (time.perf_counter() - ti) * 1000.0 / max(len(y_val), 1)

        acc = float(accuracy_score(y_val, y_pred))
        macro_f1 = float(f1_score(y_val, y_pred, average="macro"))
        weighted_f1 = float(f1_score(y_val, y_pred, average="weighted"))
        report = classification_report(y_val, y_pred, target_names=CLASS_NAMES, output_dict=True)
        cm = confusion_matrix(y_val, y_pred).tolist()

        results[name] = {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "train_time_s": round(train_s, 2),
            "infer_ms_per_fruit": round(infer_ms, 4),
            "per_class": {
                c: {
                    "precision": round(report[c]["precision"], 4),
                    "recall": round(report[c]["recall"], 4),
                    "f1": round(report[c]["f1-score"], 4),
                    "support": int(report[c]["support"]),
                }
                for c in CLASS_NAMES
            },
            "confusion_matrix": cm,
        }
        print(
            f"[{name}] Acc={acc*100:.2f}% | Macro-F1={macro_f1*100:.2f}% | "
            f"Weighted-F1={weighted_f1*100:.2f}% | Train={train_s:.1f}s"
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_name = name
            best_model = model

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.weights_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "feature_dim": int(X_train.shape[1]),
        "use_clahe": not args.no_clahe,
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "best_model": best_name,
        "best_macro_f1": round(best_f1, 4),
        "models": results,
    }
    metrics_path = args.out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_confusion_matrices(results, args.out_dir / "confusion_matrix.png")
    plot_feature_importance(models["RandomForest"], args.out_dir / "feature_importance.png")

    best_path = args.weights_dir / "traditional_best.joblib"
    joblib.dump({"model_name": best_name, "model": best_model, "class_names": CLASS_NAMES, "use_clahe": not args.no_clahe}, best_path)

    print(f"\nBest traditional model: {best_name} (Macro-F1={best_f1*100:.2f}%) -> saved to {best_path}")
    print(f"Metrics & plots saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
