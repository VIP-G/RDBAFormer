# RDBAFormer

A self-contained subset of OpenOCR for Uyghur ViT-CTC + RDBAFormer experiments.

## 结构说明

- `configs/rec/uyghur/uyghur_vit_ctc_rdbaformer.yml`
  - 目标训练/验证配置文件
- `openrec/`
  - 复刻的 OpenOCR `openrec` 子包，包含模型构建、预处理、后处理、损失、度量和优化器支持
- `tools/`
  - 训练入口 `train_rec.py`
  - 配置加载与训练逻辑
  - 数据加载器、工具函数、模型检查点保存/恢复

## 依赖

建议使用已有的 `openocr312` 环境。

至少需要以下 Python 包：

- `torch`
- `yaml`
- `opencv-python`
- `Pillow`
- `tqdm`
- `numpy`
- `wandb`（可选，用于 TensorBoard 同步）

如果你打算直接发布，建议先在项目外创建环境并安装这些依赖。

## 运行方式

从 `RDBAFormer` 根目录执行：

```bash
cd /home/ghzhang/Code/STRProject/RDBAFormer
python -m tools.train_rec --config configs/rec/uyghur/uyghur_vit_ctc_rdbaformer.yml
```

或者直接：

```bash
python tools/train_rec.py --config configs/rec/uyghur/uyghur_vit_ctc_rdbaformer.yml
```


