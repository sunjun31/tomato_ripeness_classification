"""Train, evaluate, and export CherryRipenessNet from scratch (100% pure PyTorch).

Outputs:
  - weights/cherry_ripeness_net_best.pt
  - weights/cherry_ripeness_net.onnx (if onnx is installed)
  - outputs/custom_model/metrics.json
  - outputs/custom_model/training_curves.png
  - outputs/custom_model/confusion_matrix.png

Usage:
  python -m src.custom_model.train --epochs 45 --batch-size 64
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.custom_model.dataset import SingleFruitRipenessDataset
from src.custom_model.model import FanQieNet
from src.data.common import CLASS_NAMES, DEFAULT_SINGLE_FRUIT_DIR, PROJECT_ROOT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    ce_loss_fn: nn.Module,
    reg_loss_fn: nn.Module,
    reg_weight: float,
) -> dict:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[int] = []
    all_targets: list[int] = []
    all_scores: list[float] = []

    for x, y, y_score in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        y_score = y_score.to(device, non_blocking=True)

        logits, pred_score = model(x)
        loss = ce_loss_fn(logits, y) + reg_weight * reg_loss_fn(pred_score, y_score)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_targets.extend(y.cpu().tolist())
        all_scores.extend(pred_score.cpu().tolist())

    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro"))
    weighted_f1 = float(f1_score(all_targets, all_preds, average="weighted"))
    report = classification_report(all_targets, all_preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    cm = confusion_matrix(all_targets, all_preds).tolist()

    # Mean predicted continuous ripeness score per ground-truth class
    scores_np = np.asarray(all_scores, dtype=np.float32)
    targets_np = np.asarray(all_targets, dtype=np.int64)
    mean_score_by_class = {
        cname: round(float(scores_np[targets_np == cid].mean() * 100.0), 2)
        if np.any(targets_np == cid)
        else 0.0
        for cid, cname in enumerate(CLASS_NAMES)
    }

    return {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": {
            c: {
                "precision": round(float(report[c]["precision"]), 4),
                "recall": round(float(report[c]["recall"]), 4),
                "f1": round(float(report[c]["f1-score"]), 4),
                "support": int(report[c]["support"]),
            }
            for c in CLASS_NAMES
        },
        "mean_ripeness_score_pct": mean_score_by_class,
        "confusion_matrix": cm,
    }


def benchmark_latency_ms(
    model: nn.Module,
    img_size: int,
    device: torch.device,
    runs: int = 100,
) -> float:
    model.eval()
    dummy = torch.randn(1, 6, img_size, img_size, device=device)
    with torch.no_grad():
        for _ in range(15):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) * 1000.0 / runs
    return round(elapsed, 3)


def plot_training_curves(history: list[dict], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_acc = [h["val_acc"] * 100.0 for h in history]
    val_f1 = [h["val_macro_f1"] * 100.0 for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)

    axes[0].plot(epochs, train_loss, label="Train Loss", color="#2563eb", linewidth=2.0)
    axes[0].plot(epochs, val_loss, label="Val Loss", color="#ef4444", linewidth=2.0)
    axes[0].set_title("Training & Validation Loss", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs, val_acc, label="Val Accuracy (%)", color="#10b981", linewidth=2.0)
    axes[1].plot(epochs, val_f1, label="Val Macro-F1 (%)", color="#f59e0b", linewidth=2.0)
    best_idx = int(np.argmax(val_f1))
    axes[1].scatter([epochs[best_idx]], [val_f1[best_idx]], color="#dc2626", zorder=5, s=45)
    axes[1].annotate(
        f"Best F1: {val_f1[best_idx]:.2f}% (ep {epochs[best_idx]})",
        xy=(epochs[best_idx], val_f1[best_idx]),
        xytext=(max(1, epochs[best_idx] - 12), max(50, val_f1[best_idx] - 8)),
        arrowprops={"arrowstyle": "->", "color": "#dc2626"},
        fontsize=9,
        fontweight="bold",
        color="#dc2626",
    )
    axes[1].set_title("Validation Accuracy & Macro-F1", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score (%)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle("FanQie-Net (Pure PyTorch From Scratch)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion_matrix(val_metrics: dict, out_path: Path) -> None:
    cm = np.array(val_metrics["confusion_matrix"])
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(5.8, 4.8), dpi=160)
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
        f"FanQie-Net (From Scratch)\n"
        f"Acc={val_metrics['accuracy']*100:.2f}% | Macro-F1={val_metrics['macro_f1']*100:.2f}%",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def try_export_onnx(model: nn.Module, img_size: int, onnx_path: Path) -> bool:
    try:
        import onnx  # noqa: F401
    except ImportError:
        print("Skipping ONNX export (`onnx` package not installed).")
        return False

    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 6, img_size, img_size)
    try:
        torch.onnx.export(
            model_cpu,
            dummy,
            str(onnx_path),
            input_names=["rgb_lab_image"],
            output_names=["class_logits", "ripeness_score"],
            dynamic_axes={
                "rgb_lab_image": {0: "batch"},
                "class_logits": {0: "batch"},
                "ripeness_score": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
        print(f"Exported standalone ONNX model -> {onnx_path}")
        return True
    except Exception as exc:
        print(f"ONNX export failed: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom CherryRipenessNet from scratch.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_SINGLE_FRUIT_DIR)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "custom_model")
    parser.add_argument("--weights-dir", type=Path, default=PROJECT_ROOT / "weights")
    parser.add_argument("--img-size", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--reg-weight", type=float, default=0.35)
    parser.add_argument("--width-mult", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device} | AMP: {use_amp} | ImgSize: {args.img_size} | CLAHE: {not args.no_clahe}")

    t_load = time.perf_counter()
    train_ds = SingleFruitRipenessDataset(
        args.data_dir,
        split="train",
        img_size=args.img_size,
        use_clahe=not args.no_clahe,
        augment=True,
        cache_in_memory=True,
        seed=args.seed,
    )
    val_ds = SingleFruitRipenessDataset(
        args.data_dir,
        split="val",
        img_size=args.img_size,
        use_clahe=not args.no_clahe,
        augment=False,
        cache_in_memory=True,
        seed=args.seed,
    )
    print(f"Loaded datasets in {time.perf_counter() - t_load:.1f}s | Train={len(train_ds)}, Val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = FanQieNet(
        num_classes=len(CLASS_NAMES),
        dropout=args.dropout,
        width_mult=args.width_mult,
    ).to(device)
    param_count = model.count_parameters()
    print(f"FanQie-Net initialized from scratch | Trainable params: {param_count:,} ({param_count/1e6:.3f}M)")

    class_weights = train_ds.compute_class_weights(power=0.5).to(device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    reg_loss_fn = nn.SmoothL1Loss(beta=0.1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.weights_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = args.weights_dir / "fanqie_net_best.pt"

    history: list[dict] = []
    best_f1 = -1.0
    best_epoch = 0
    best_val_metrics: dict = {}

    t_train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for x, y, y_score in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_score = y_score.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, pred_score = model(x)
                loss = ce_loss_fn(logits, y) + args.reg_weight * reg_loss_fn(pred_score, y_score)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            bs = x.size(0)
            running_loss += loss.item() * bs
            seen += bs

        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        val_metrics = evaluate(model, val_loader, device, ce_loss_fn, reg_loss_fn, args.reg_weight)

        history.append({
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 6),
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_acc": round(val_metrics["accuracy"], 4),
            "val_macro_f1": round(val_metrics["macro_f1"], 4),
        })

        is_best = val_metrics["macro_f1"] > best_f1
        if is_best:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_val_metrics = val_metrics
            torch.save(
                {
                    "model_name": "FanQie-Net",
                    "state_dict": model.state_dict(),
                    "config": {
                        "num_classes": len(CLASS_NAMES),
                        "class_names": CLASS_NAMES,
                        "img_size": args.img_size,
                        "use_clahe": not args.no_clahe,
                        "width_mult": args.width_mult,
                        "dropout": args.dropout,
                    },
                    "best_epoch": best_epoch,
                    "val_accuracy": round(val_metrics["accuracy"], 4),
                    "val_macro_f1": round(val_metrics["macro_f1"], 4),
                },
                best_ckpt_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs or is_best:
            star = " *" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"TrainLoss={train_loss:.4f} | ValLoss={val_metrics['loss']:.4f} | "
                f"ValAcc={val_metrics['accuracy']*100:.2f}% | "
                f"Macro-F1={val_metrics['macro_f1']*100:.2f}%{star}"
            )

    total_train_s = time.perf_counter() - t_train_start

    # Reload best weights for benchmarking and export
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    gpu_ms = benchmark_latency_ms(model, args.img_size, device) if device.type == "cuda" else None
    cpu_ms = benchmark_latency_ms(model.to("cpu"), args.img_size, torch.device("cpu"))
    ckpt_mb = round(best_ckpt_path.stat().st_size / (1024 * 1024), 2)

    onnx_path = args.weights_dir / "fanqie_net.onnx"
    onnx_exported = try_export_onnx(model, args.img_size, onnx_path)

    plot_training_curves(history, args.out_dir / "training_curves.png")
    plot_confusion_matrix(best_val_metrics, args.out_dir / "confusion_matrix.png")

    summary = {
        "model_name": "FanQie-Net (Pure PyTorch From Scratch)",
        "trainable_params": param_count,
        "checkpoint_mb": ckpt_mb,
        "img_size": args.img_size,
        "use_clahe": not args.no_clahe,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "train_time_s": round(total_train_s, 1),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "latency_ms_per_fruit": {
            "gpu": gpu_ms,
            "cpu": cpu_ms,
        },
        "onnx_exported": onnx_exported,
        "best_val": {
            "accuracy": round(best_val_metrics["accuracy"], 4),
            "macro_f1": round(best_val_metrics["macro_f1"], 4),
            "weighted_f1": round(best_val_metrics["weighted_f1"], 4),
            "per_class": best_val_metrics["per_class"],
            "mean_ripeness_score_pct": best_val_metrics["mean_ripeness_score_pct"],
            "confusion_matrix": best_val_metrics["confusion_matrix"],
        },
    }

    metrics_path = args.out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Training Complete ===")
    print(
        f"Best Epoch: {best_epoch}/{args.epochs} | "
        f"Val Acc: {best_val_metrics['accuracy']*100:.2f}% | "
        f"Macro-F1: {best_val_metrics['macro_f1']*100:.2f}% | "
        f"Weighted-F1: {best_val_metrics['weighted_f1']*100:.2f}%"
    )
    print(f"Per-class F1: { {k: round(v['f1']*100, 2) for k, v in best_val_metrics['per_class'].items()} }")
    print(f"Mean Continuous Ripeness Score (%): {best_val_metrics['mean_ripeness_score_pct']}")
    print(f"Params: {param_count:,} | Size: {ckpt_mb} MB | GPU: {gpu_ms} ms | CPU: {cpu_ms} ms")
    print(f"Checkpoint: {best_ckpt_path}")
    print(f"Metrics & plots: {args.out_dir}")


if __name__ == "__main__":
    main()
