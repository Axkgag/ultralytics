# scripts — 训练 / 验证 / 预测

三个入口，覆盖视觉提示（visual prompt）与文本提示（text prompt）两条链路。数据集配置统一放在 `configs/`。

```
scripts/
├── train.py         训练
├── val.py           验证 / 评测
├── predict.py       推理 + 结果可视化
└── configs/         数据集配置（*.yaml）
```

## 提示类型

| `--prompt` | 含义 | 模型侧 |
|---|---|---|
| `text` | 楼层名字符串就是提示，一类一个楼层 | `YOLOETextButtonTrainer`，单类文本嵌入 |
| `visual` | 每张图带一个按钮裁剪图作提示，只有 `object0` 一类 | `YOLOEPairedVPTrainer` / `YOLOEPairedValidator` |

## 训练

```bash
# 文本提示：stage1 只训文本适配器，stage2 全量微调
python scripts/train.py --prompt text --stage1 --epochs 100 --imgsz 640 --batch 32 --device 0 --optimizer AdamW --lr0 0.001 --name exp5-text-prompt/t216-s1
python scripts/train.py --prompt text --weights runs/yoloe-button/exp5-text-prompt/t216-s1/weights/best.pt --epochs 100 --imgsz 640 --batch 32 --device 0 --optimizer AdamW --lr0 0.001 --patience 15 --name exp5-text-prompt/t216-s2

# 视觉提示：stage1 只训 SAVPE，stage2 加 --full-loss 全量微调
python scripts/train.py --prompt visual --epochs 100 --imgsz 1280 --batch 8 --device 0 --name exp3-mixed/stage1-savpe
python scripts/train.py --prompt visual --full-loss --weights runs/yoloe-button/exp3-mixed/stage1-savpe/weights/best.pt --name exp3-mixed/stage2-mixed
```

默认值：`text` 用 `configs/yoloe-button-text216.yaml`、640/32；`visual` 用 `configs/yoloe-button.yaml`、1280/8。

## 验证

```bash
# 文本提示：逐类 AP 写进 per_floor.csv；--tiers 打三档口径；--chart 存逐类 AP 图
python scripts/val.py --prompt text --weights runs/yoloe-button/exp5-text-prompt/t216-s2/weights/best.pt --data configs/yoloe-text216-gen-v26.yaml --device 0 --tiers --chart figures/per-floor-v26.png

# 视觉提示：episode 协议 + 固定 prompt bank
python scripts/val.py --prompt visual --weights runs/yoloe-button/exp3-mixed/stage2-mixed/weights/best.pt --data configs/yoloe-button-mixed.yaml --split val --device 0
```

## 预测与可视化

`--render grid` 会把 GT 画成绿框、预测画成红框，两种提示同一套表现：

```bash
# 文本提示
python scripts/predict.py --prompt text --weights runs/yoloe-button/exp5-text-prompt/t216-s2/weights/best.pt --data configs/yoloe-button-text216.yaml --split test --source /mnt/yihao/codes/buttonDet/datasets/text216/images/test --render grid --n 4 --device 0 --out runs/yoloe-button/exp5-text-prompt/figures/pred-test.png

# 视觉提示（--prompt-image 给裁剪图，--seg 走分割版 predictor）
python scripts/predict.py --prompt visual --weights runs/yoloe-button/exp3-mixed/stage2-mixed/weights/best.pt --prompt-image runs/yoloe-button/prompt-banks/prompt-bank/images/floor_10.jpg --source /mnt/yihao/codes/buttonDet/datasets/0920/qwen_review_yolo/images/val --render grid --n 4 --device 0 --out figures/pred-visual.png
```

GT 的语义随提示类型不同，画图时注意：

| 模式 | 绿框（GT） | 红框（预测） |
|---|---|---|
| `--prompt text` | 全部楼层按钮及其楼层名 | 同一批按钮，带预测楼层名与置信度 |
| `--prompt visual` | 全部楼层按钮（标签里的 class 0），图标类为 class 1 | 只有被提示的那个楼层，因此通常每图 1 个框 |

不带 `--render` 时就是普通推理（会把结果写到 `--project/--name` 下）。

## 配置

| 文件 | 用途 |
|---|---|
| `configs/yoloe-button.yaml` | 真实数据基线（exp1） |
| `configs/yoloe-button-v2.yaml` | 真实数据 v2（exp2） |
| `configs/yoloe-button-mixed.yaml` | 真实 + Blender 仿真（exp3） |
| `configs/yoloe-button-text216.yaml` | 216 类文本提示主配置（train/val/test） |
| `configs/yoloe-text216-gen-{voc1,voc2,u2v2,v26}.yaml` | 文本提示泛化集 |
| `configs/yoloe-heldout-*.yaml`、`configs/yoloe-simholdout-v26.yaml` | 视觉提示泛化集 |

`configs/` 里的 yaml 用绝对 `path:`，脚本可以任意目录调用。
