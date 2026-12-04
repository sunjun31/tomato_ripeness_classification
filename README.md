# 小番茄成熟度鉴别系统（YOLO11s + FanQie-Net 两阶段部署版）

面向温室/分拣场景下的小番茄（圣女果）成熟度自动鉴别系统。采用精简高效的**两阶段工程部署架构**：

1. **Stage 1 — `YOLO11s` 整图定位**：在复杂枝叶遮挡场景下快速检出所有小番茄边界框并给出初判（**mAP@0.5 = 85.31% / mAP@0.5:0.95 = 71.51%**，单图推理 **5.9 ms**）。
2. **Stage 2 — 纯 PyTorch 自研 `FanQie-Net` 单果精判**：基于 **RGB + CIE-Lab 双分支 6 通道输入**、深度可分离残差块与双重注意力机制（仅 **65.2 万参数 / 2.58 MB**），单次 Batch 推理完成精细分类（单果验证集 **Accuracy 96.33% / Macro-F1 93.48%**）与 **0–100% 连续成熟度打分**，并自动对双模型分歧或低置信度边界果标注 `!` 提示人工复核。

---

## 一、两阶段实测效果展示

在全量 73 张温室验证集高清原图上实测：共检出 **1,684 颗**，两阶段双模型一致率 **93.59%**，边界疑难果自动标 `!` 复核率 **9.44%**，含裁剪与渲染端到端平均耗时 **74.0 ms/图**（RTX 4060）。

![两阶段部署版实测效果](docs/assets/two_stage_demo_grid.png)

---

## 二、数据集概览（Laboro Tomato `laboro_little`）

| 类别 ID | 标签 | 含义 | 果面红色占比 | 训练集实例 | 验证集实例 | 总体占比 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `0` | `l_green` | 未熟 / 青果 | 0% – 30% | 3,629 | 967 | **66.9%** |
| `1` | `l_half_ripened` | 半熟 / 转色期 | 30% – 89% | 805 | 215 | **14.9%** |
| `2` | `l_fully_ripened` | 全熟 / 红果 | ≥ 90% | 963 | 288 | **18.2%** |
| — | **合计** | 289 训 / 73 测（共 362 图） | — | **5,397** | **1,470** | **100%** |

---

## 三、核心模型性能指标

### 1. Stage 1：整图检测模型（`YOLO11s`，RTX 4060，`imgsz=640`）

| 指标 | 数值 | 说明 |
| :--- | :---: | :--- |
| **Box mAP@0.5** | **85.31%** | 色彩安全增强（`hsv_h=0.005`）防止转色果偏色 |
| **Box mAP@0.5:0.95** | **71.51%** | 超越官方 4×V100 Mask R-CNN 基线 `+8.81 AP` |
| **Precision / Recall** | 82.21% / 80.07% | 权重大小 19.2 MB |
| **单图推理耗时** | **5.9 ms** | 满足实时产线/移动端接入需求 |

### 2. Stage 2：自研精判网络（`FanQie-Net`，纯 PyTorch 从零训练）

| 指标 | 数值 | 各类别 F1 / 连续成熟度均值 |
| :--- | :---: | :--- |
| **验证集 Accuracy** | **96.33%** | `l_green`：F1 **99.02%**（均分 10.5%） |
| **验证集 Macro-F1** | **93.48%** | `l_half_ripened`：F1 **88.15%**（均分 53.9%） |
| **参数量 / 权重体积** | **652,064 / 2.58 MB** | `l_fully_ripened`：F1 **93.26%**（均分 92.1%） |

| FanQie-Net 训练收敛曲线 | FanQie-Net 验证集混淆矩阵 |
| :---: | :---: |
| ![FanQie-Net 训练曲线](docs/assets/cherry_net_training_curves.png) | ![FanQie-Net 混淆矩阵](docs/assets/cherry_net_confusion_matrix.png) |

<details>
<summary>点击展开：YOLO11s 训练曲线与 A/B/C/D 困难场景鲁棒性实测</summary>

![YOLO11s 训练曲线](docs/assets/yolo11s_results.png)
![A/B/C/D 鲁棒性实测](docs/assets/robustness_grid.png)

</details>

---

## 四、快速运行

```powershell
# 1. 激活虚拟环境
.\.venv\Scripts\Activate.ps1

# 2. 启动 Streamlit 交互式 Web 系统（推荐）
streamlit run src/app/streamlit_app.py

# 3. 命令行直接跑两阶段推理（支持单图或目录批量处理，输出标注图 + JSON）
python -m src.custom_model.two_stage_pipeline --source data/processed/yolo_cherry/images/val/IMG_1137.jpg

# 4. 如需从头复现数据准备与训练
python -m src.data.eda
python -m src.data.prepare_yolo --task det
python -m src.data.crop_single_fruits
python -m src.dl.train_yolo --model weights/yolo11s.pt --epochs 60 --batch 12 --name yolo11s_cherry
python -m src.custom_model.train --epochs 45 --batch-size 64
python -m src.eval.ablation_and_robustness --weights weights/yolo11s_cherry_best.pt
```

---

## 五、目录结构

```text
tomato_ripeness_classification/
├── configs/
│   └── cherry_tomato.yaml          # YOLO11s 检测数据集配置
├── data/                           # Laboro Tomato 原始与预处理数据（git 忽略）
├── docs/assets/                    # 实测效果图与训练/评测图表
├── src/
│   ├── data/                       # common.py / eda.py / prepare_yolo.py / crop_single_fruits.py
│   ├── dl/                         # train_yolo.py / predict_yolo.py（Stage 1）
│   ├── custom_model/               # model.py / dataset.py / train.py / predict.py / two_stage_pipeline.py（Stage 2）
│   ├── eval/                       # ablation_and_robustness.py（A/B/C/D 困难场景压测）
│   └── app/                        # streamlit_app.py（两阶段交互式 Web 系统）
├── weights/
│   ├── yolo11s.pt                  # YOLO11s 预训练底模
│   ├── yolo11s_cherry_best.pt      # Stage 1 训练最优权重
│   └── fanqie_net_best.pt          # Stage 2 自研网络最优权重
├── requirements.txt
└── README.md
```
