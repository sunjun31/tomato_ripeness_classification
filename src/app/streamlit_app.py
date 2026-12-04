"""Interactive Streamlit Web Demo for Cherry Tomato Ripeness Detection.

Two-Stage Production Pipeline:
  - Stage 1: YOLO11s localizes every cherry tomato bounding box.
  - Stage 2: Pure-PyTorch FanQie-Net refines ripeness class, predicts continuous
             0-100% maturity score, and flags borderline fruits for review.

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

from src.custom_model.predict import load_custom_model
from src.custom_model.two_stage_pipeline import run_two_stage_on_image
from src.data.common import CLASS_COLORS_HEX, CLASS_DISPLAY_ZH, CLASS_NAMES


st.set_page_config(page_title="小番茄成熟度智能鉴别系统", page_icon="🍅", layout="wide")


@st.cache_resource
def load_yolo_model(weight_path: str) -> YOLO:
    return YOLO(weight_path)


@st.cache_resource
def load_fanqie_net(weight_path: str):
    return load_custom_model(Path(weight_path))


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
    st.caption("两阶段精判引擎：YOLO11s 整图定位 + 纯 PyTorch 自研 FanQie-Net 单果精判与连续打分")

    w_dir = PROJECT_ROOT / "weights"
    yolo_pt = w_dir / "yolo11s_cherry_best.pt"
    fanqie_pt = w_dir / "fanqie_net_best.pt"

    if not yolo_pt.exists() or not fanqie_pt.exists():
        missing = [p.name for p in (yolo_pt, fanqie_pt) if not p.exists()]
        st.error(f"未在 `weights/` 目录下找到必需的模型权重：{', '.join(missing)}，请先运行训练脚本。")
        return

    with st.sidebar:
        st.header("推理配置")
        st.caption("当前引擎：YOLO11s 定位 + 自研 FanQie-Net 精判")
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
            names = [p.name for p in samples]
            default_idx = names.index("IMG_1195.jpg") if "IMG_1195.jpg" in names else 0
            chosen = st.selectbox(f"选择验证集图片（共 {len(names)} 张）", names, index=default_idx)
            bgr = cv2.imread(str(val_dir / chosen))
            img_name = chosen
        else:
            st.warning("未找到验证集样例目录，请切换为上传本地图片。")

    if bgr is None:
        st.info("👈 请在左侧上传一张小番茄图片，或选择验证集样例图开始鉴别。")
        return

    yolo_model = load_yolo_model(str(yolo_pt))
    result = yolo_model.predict(source=bgr, conf=conf_th, imgsz=imgsz, verbose=False)[0]

    custom_model, custom_cfg, custom_dev = load_fanqie_net(str(fanqie_pt))
    vis_bgr, info = run_two_stage_on_image(
        bgr, result, custom_model, custom_cfg, custom_dev, max_side=1200
    )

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
    c5.metric(
        "自研模型平均成熟分",
        f"{info['avg_ripeness_score']:.1f}%",
        f"双模型一致率 {info['agreement_rate_pct']:.1f}%",
    )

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
            data=json.dumps(
                {"image": img_name, "model": "YOLO11s + FanQie-Net", **info},
                indent=2,
                ensure_ascii=False,
            ),
            file_name=f"{Path(img_name).stem}_ripeness.json",
            mime="application/json",
        )

    if info.get("fruits"):
        st.subheader("逐果精判明细（YOLO11s 定位 + 自研 FanQie-Net 精判与连续打分）")
        df = pd.DataFrame(info["fruits"])[
            ["id", "yolo_class", "custom_class", "custom_conf", "ripeness_score", "borderline_flag"]
        ]
        df["yolo_class"] = df["yolo_class"].map(lambda x: CLASS_DISPLAY_ZH.get(x, x))
        df["custom_class"] = df["custom_class"].map(lambda x: CLASS_DISPLAY_ZH.get(x, x))
        df.columns = ["果号", "YOLO 初判", "自研模型精判", "自研置信度", "连续成熟度分(%)", "双模型校验"]
        st.dataframe(df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
