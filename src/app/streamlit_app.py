"""Interactive Streamlit Web Demo for Cherry Tomato Ripeness Detection & Fusion.

Launch:
  streamlit run src/app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.common import CLASS_COLORS_HEX, CLASS_DISPLAY_ZH, CLASS_NAMES
from src.dl.predict_seg_fusion import run_seg_fusion_on_image
from src.dl.predict_yolo import annotate_image


st.set_page_config(page_title="小番茄成熟度智能鉴别系统", page_icon="🍅", layout="wide")


@st.cache_resource
def load_yolo_model(weight_path: str) -> YOLO:
    return YOLO(weight_path)


def discover_available_models() -> dict[str, tuple[Path, str]]:
    candidates = {
        "YOLO11n-seg + 掩膜颜色量化融合（推荐）": (PROJECT_ROOT / "weights" / "yolo11n_seg_cherry_best.pt", "seg"),
        "YOLO11s 高精度检测": (PROJECT_ROOT / "weights" / "yolo11s_cherry_best.pt", "det"),
        "YOLO11n 轻量高速检测": (PROJECT_ROOT / "weights" / "yolo11n_cherry_best.pt", "det"),
    }
    return {k: v for k, v in candidates.items() if v[0].exists()}


def harvest_advice(ripe_pct: float, half_pct: float, total: int) -> tuple[str, str]:
    if total == 0:
        return "未检测到小番茄", "请检查图片清晰度或适当调低置信度阈值。"
    if ripe_pct >= 50.0:
        return "建议立即采摘", f"当前成熟果占比 {ripe_pct:.1f}%，已达到集中采收标准。"
    if ripe_pct + half_pct >= 40.0:
        return "建议选择性采摘 / 2-3天复查", f"红果占 {ripe_pct:.1f}%、转色果占 {half_pct:.1f}%，近期将进入盛收期。"
    return "建议继续生长", f"青果占比仍高，成熟果仅占 {ripe_pct:.1f}%。"


def main() -> None:
    st.title("🍅 小番茄成熟度智能鉴别系统")
    st.caption("基于 Laboro Tomato 数据集 | 支持 YOLO11 检测与实例分割 + Lab/HSV 果面红区量化双校验")

    available = discover_available_models()
    if not available:
        st.error("未在 `weights/` 目录下找到训练好的模型权重（`.pt`），请先运行训练脚本。")
        return

    with st.sidebar:
        st.header("推理配置")
        model_label = st.selectbox("选择模型", list(available.keys()))
        weight_path, task_mode = available[model_label]
        conf_th = st.slider("置信度阈值 (Confidence)", 0.10, 0.85, 0.30, 0.05)
        imgsz = st.select_slider("推理分辨率 (imgsz)", options=[480, 640, 800], value=640)

        st.divider()
        st.header("输入来源")
        src_mode = st.radio("图片来源", ["上传本地图片", "选择验证集样例图"])

    bgr = None
    img_name = "uploaded.jpg"

    if src_mode == "上传本地图片":
        uploaded = st.file_uploader("上传小番茄照片（JPG/PNG）", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
            bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            img_name = uploaded.name
    else:
        val_dir = PROJECT_ROOT / "data" / "processed" / "yolo_cherry" / "images" / "val"
        samples = sorted(val_dir.glob("*.jpg")) if val_dir.exists() else []
        if samples:
            chosen = st.selectbox("选择验证集图片", [p.name for p in samples[:20]])
            bgr = cv2.imread(str(val_dir / chosen))
            img_name = chosen
        else:
            st.warning("未找到验证集样例目录，请切换为上传本地图片。")

    if bgr is None:
        st.info("👈 请在左侧上传一张小番茄图片，或选择验证集样例图开始鉴别。")
        return

    model = load_yolo_model(str(weight_path))
    result = model.predict(source=bgr, conf=conf_th, imgsz=imgsz, verbose=False)[0]

    if task_mode == "seg":
        vis_bgr, info = run_seg_fusion_on_image(bgr, result, max_side=1200)
    else:
        vis_bgr, info = annotate_image(bgr, result, max_side=1200)

    total = info["total"]
    counts = info["counts"]
    g, h_cnt, r = counts["l_green"], counts["l_half_ripened"], counts["l_fully_ripened"]
    ripe_pct = (r * 100.0 / total) if total > 0 else 0.0
    half_pct = (h_cnt * 100.0 / total) if total > 0 else 0.0

    # Top KPI cards
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("检测总数", f"{total} 颗")
    c2.metric("未熟 / 青果", f"{g} 颗")
    c3.metric("半熟 / 转色", f"{h_cnt} 颗")
    c4.metric("全熟 / 红果", f"{r} 颗", f"{ripe_pct:.1f}%")
    if task_mode == "seg":
        c5.metric("平均成熟度分", f"{info['avg_ripeness_score']:.1f}%", f"边界复核 {info['borderline_count']} 颗")
    else:
        c5.metric("成熟占比", f"{ripe_pct:.1f}%")

    advice_title, advice_desc = harvest_advice(ripe_pct, half_pct, total)
    st.success(f"**采摘建议：{advice_title}** — {advice_desc}")

    col_img, col_chart = st.columns([1.45, 1.0])
    with col_img:
        st.subheader(f"鉴别结果可视化（{img_name}）")
        st.image(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    with col_chart:
        st.subheader("成熟度构成分布")
        if total > 0:
            fig, ax = plt.subplots(figsize=(4.8, 3.8), dpi=130)
            vals = [g, h_cnt, r]
            colors = [CLASS_COLORS_HEX[c] for c in CLASS_NAMES]
            ax.pie(vals, labels=["Green", "Half", "Ripe"], colors=colors, autopct="%1.1f%%", startangle=140)
            ax.set_title("Ripeness Distribution")
            st.pyplot(fig)
            plt.close(fig)

        st.download_button(
            "下载结构化 JSON 报告",
            data=json.dumps({"image": img_name, "model": model_label, **info}, indent=2, ensure_ascii=False),
            file_name=f"{Path(img_name).stem}_ripeness.json",
            mime="application/json",
        )

    if task_mode == "seg" and info.get("fruits"):
        st.subheader("逐果量化明细（掩膜红区占比 & Lab a* 双校验）")
        df = pd.DataFrame(info["fruits"])[
            ["id", "yolo_class", "yolo_conf", "ripeness_score", "red_ratio_pct", "lab_a_mean", "borderline_flag"]
        ]
        df["yolo_class"] = df["yolo_class"].map(lambda x: CLASS_DISPLAY_ZH.get(x, x))
        df.columns = ["果号", "YOLO 类别", "置信度", "综合成熟分(%)", "红区占比(%)", "Lab a*均值", "边界复核标记"]
        st.dataframe(df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
