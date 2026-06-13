# Deep Learning 代码规范 (Deep Learning Code Standards)

> **面向对象**: AI Coding Agent (Claude Code / Codex) 及深度学习开发者
> **框架**: PyTorch (主), 兼顾 TensorFlow/JAX 通用原则
> **等级**: 🔴 MUST（强制）/ 🟡 SHOULD（推荐）

---

## 目录

0. [泛化原则](#0-泛化原则--core)  ← **NEW v2.0**
1. [项目结构](#1-项目结构--must)
2. [配置管理](#2-配置管理--must)
3. [日志管理](#3-日志管理--must)
4. [控制台输出规范](#4-控制台输出规范--must)
5. [实验追踪](#5-实验追踪--should)
6. [Checkpoint 管理](#6-checkpoint-管理--must)
7. [训练循环](#7-训练循环--must)
8. [数据管线](#8-数据管线--must)
9. [可复现性](#9-可复现性--should)
10. [代码质量](#10-代码质量--should)

---

## 0. 泛化原则 🟡 CORE

### 0.1 三层架构

本规范采用**分层架构**，确保核心规则在所有 DL 任务中一致，同时允许领域适配：

```
Layer 1: Universal Core (始终生效)
  Config → Logging → Checkpoint → Seed
  适用于所有 DL 项目的通用规范

Layer 2: Domain Adaptor (按任务类型激活)
  CV │ NLP │ Audio │ RL │ GNN │ Tabular
  每个 Domain 提供专属的 Dataset / Model / Metrics 模板

Layer 3: Project Override (用户创新空间)
  通过 Callback / Hook / 子类化注入创新代码
  基础设施代码不变，创新代码有明确插入点
```

### 0.2 Domain 自动检测

Agent 根据代码特征自动判断项目类型并加载对应 Domain：

| 检测信号 | 任务类型 | 加载 Domain |
|---------|--------|------------|
| `torchvision`, `PIL`, `transforms.v2`, `albumentations` | **CV** | `domains/cv/` |
| `transformers`, `tokenizers`, `AutoModel`, `AutoTokenizer` | **NLP** | `domains/nlp/` |
| `torchaudio`, `librosa`, `melspectrogram`, `wav2vec` | **Audio** | `domains/audio/` |
| `gym`, `gymnasium`, `stable_baselines3`, `replay_buffer` | **RL** | `domains/rl/` |
| `torch_geometric`, `dgl`, `Graph`, `MessagePassing` | **GNN** | `domains/gnn/` |

### 0.3 最小合规集 (Minimum Compliance)

当项目高度创新、模板无法直接匹配时，退回到**最小合规集**。至少满足以下 4 点即视为合规：

| 最小要求 | 对应模板 |
|---------|---------|
| 配置管理（dataclass/YAML） | `templates/core/config.py` |
| 日志系统（logging，无 print） | `templates/core/utils/logger.py` |
| Checkpoint 格式标准 | `templates/core/utils/checkpoint.py` |
| 随机种子设置 | `templates/core/utils/seed.py` |

其他方面允许自由创新，但必须在项目 README 或 `train.py` 头部标注：

```python
# DOMAIN: custom
# DESCRIPTION: 自定义强化学习 + 对比学习混合训练
# MINIMAL_COMPLIANCE: config, logging, checkpoint, seed
```

### 0.4 创新代码标注规范

在代码中明确标注哪些部分可以自由修改、哪些不能动：

```python
# ── STANDARD: 不要修改此行以下的基础设施代码 ──
# 如需自定义，通过 Callback 或子类化实现

# ── CUSTOMIZE: 以下是用户自定义代码，可自由修改 ──
# 修改时请保持 docstring 和 type hints
```

---

## 1. 项目结构 🔴 MUST

### 1.1 标准目录布局

```
project/
├── train.py                    # 训练入口脚本
├── inference.py                # 推理入口脚本
├── requirements.txt            # 依赖锁定
├── configs/                    # 配置文件目录
│   ├── default.yaml            # 默认配置
│   └── experiment_a.yaml       # 特定实验配置
├── src/                        # 核心源码
│   ├── __init__.py
│   ├── config.py               # 配置 dataclass 定义
│   ├── data/                   # 数据模块
│   │   ├── __init__.py
│   │   ├── dataset.py          # Dataset 类
│   │   └── transforms.py       # 数据增强
│   ├── models/                 # 模型模块
│   │   ├── __init__.py
│   │   └── model.py            # 模型定义
│   ├── trainers/               # 训练器模块
│   │   ├── __init__.py
│   │   └── trainer.py          # 训练逻辑
│   └── utils/                  # 工具模块
│       ├── __init__.py
│       ├── logger.py           # 日志系统
│       ├── metrics.py          # 指标追踪
│       └── checkpoint.py       # Checkpoint 管理
├── runs/                       # 实验输出（自动生成）
│   └── 20260612_143000_experiment_name/
│       ├── checkpoints/
│       ├── logs/
│       └── tensorboard/
└── notebooks/                  # Jupyter Notebook（仅探索性分析）
    └── eda.ipynb
```

### 1.2 禁止事项

| ❌ 反例 | ✅ 正例 |
|---------|--------|
| 根目录散落 10+ 个 `.py` 脚本 | 仅 `train.py`, `inference.py` 在根目录 |
| `model_v1.py`, `model_v2_final.py` | 通过配置切换模型版本，代码只有一份 |
| `utils_misc.py`, `helper_functions.py` | 按职责分文件：`logger.py`, `metrics.py`, `checkpoint.py` |
| `from xxx import *` | 显式导入每个符号 |

### 1.3 命名规范

```python
# ✅ 正确
# 文件: snake_case
# data/dataset.py, models/resnet_backbone.py, utils/lr_scheduler.py

# 类: PascalCase
class ImageClassifier(nn.Module): ...
class CosineAnnealingWarmup: ...

# 函数/方法: snake_case
def compute_loss(pred, target): ...
def load_checkpoint(path): ...

# 变量: snake_case
best_accuracy = 0.0
num_epochs = 100

# ❌ 错误
# ImageClassifier.py (文件用 PascalCase)
# def ComputeLoss(...) (函数用 PascalCase)
# bestAccuracy = 0.0 (camelCase)
```

---

## 2. 配置管理 🔴 MUST

### 2.1 使用 dataclass + YAML

```python
# ✅ 正确: src/config.py
from dataclasses import dataclass, field
from typing import Optional, List

@dataclass
class ModelConfig:
    name: str = "resnet18"
    num_classes: int = 10
    pretrained: bool = True

@dataclass
class TrainConfig:
    batch_size: int = 128
    num_epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    gradient_accumulation_steps: int = 1
    use_amp: bool = True          # Automatic Mixed Precision
    max_grad_norm: float = 1.0    # Gradient clipping

@dataclass
class DataConfig:
    dataset_name: str = "cifar10"
    data_dir: str = "./data"
    num_workers: int = 4
    image_size: int = 224

@dataclass
class ExperimentConfig:
    """Master config aggregating all sub-configs."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    # 实验元信息
    experiment_name: str = "baseline"
    seed: int = 42
    output_dir: str = "./runs"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        """Load config from YAML, overriding defaults."""
        import yaml
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)

    def to_dict(self) -> dict:
        """Convert to dict for serialization/logging."""
        from dataclasses import asdict
        return asdict(self)

    def save(self, path: str):
        import yaml
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
```

### 2.2 命令行参数覆盖

```python
# ✅ 正确: train.py
import argparse
from src.config import ExperimentConfig

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()

def main():
    args = parse_args()
    config = ExperimentConfig.from_yaml(args.config)
    # 命令行覆盖
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    if args.lr is not None:
        config.training.learning_rate = args.lr
    # ...
```

### 2.3 禁止硬编码

```python
# ❌ 错误: 超参数散落在代码各处
model = ResNet50(num_classes=10)          # 硬编码类别数
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # 硬编码学习率
dataloader = DataLoader(dataset, batch_size=32)              # 硬编码 batch_size

# ✅ 正确: 全部来自 config
model = build_model(cfg.model)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=cfg.training.learning_rate,
    weight_decay=cfg.training.weight_decay,
)
dataloader = DataLoader(
    dataset,
    batch_size=cfg.training.batch_size,
    num_workers=cfg.data.num_workers,
)
```

---

## 3. 日志管理 🔴 MUST

### 3.1 禁止 `print()`

```python
# ❌ 错误: 使用 print
print(f"Epoch {epoch}: loss={loss:.4f}")

# ✅ 正确: 使用 logging
logger = logging.getLogger(__name__)
logger.info(f"Epoch {epoch}/{total}: loss={loss:.4f}")
```

### 3.2 标准日志配置

```python
# ✅ 正确: src/utils/logger.py
import logging
import sys
from pathlib import Path
from typing import Optional

def setup_logger(
    name: str = "train",
    log_dir: Optional[Path] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Set up logger with console + file handlers.

    Console format: [timestamp][LEVEL][name] message
    File format:    [timestamp][LEVEL][name][filename:lineno] message

    Args:
        name: Logger name.
        log_dir: Directory for log file. If None, console only.
        level: Logging level.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()  # Avoid duplicate handlers

    # Console handler
    console_fmt = logging.Formatter(
        "[%(asctime)s][%(levelname)-5s][%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(console_fmt)
    console_handler.setLevel(logging.DEBUG)  # All messages to console
    logger.addHandler(console_handler)

    # File handler (verbose)
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_fmt = logging.Formatter(
            "[%(asctime)s][%(levelname)-5s][%(name)s][%(filename)s:%(lineno)d] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = logging.FileHandler(log_dir / "train.log")
        file_handler.setFormatter(file_fmt)
        file_handler.setLevel(logging.DEBUG)
        logger.addHandler(file_handler)

    return logger
```

### 3.3 日志级别使用指南

| 级别 | 用途 | 示例 |
|------|------|------|
| `DEBUG` | 开发调试细节（batch 级 loss、梯度范数等） | `logger.debug(f"Batch {i}: loss={batch_loss:.6f}")` |
| `INFO` | 关键步骤、epoch 结果、模型加载/保存 | `logger.info(f"Checkpoint saved to {path}")` |
| `WARNING` | 异常但可恢复（数据为空、使用 fallback） | `logger.warning("No validation data, skipping eval")` |
| `ERROR` | 错误需要中断 | `logger.error(f"Failed to load model: {e}")` |

### 3.4 异常日志

```python
# ✅ 正确: 异常必须记录完整 traceback
try:
    model = load_checkpoint(path)
except Exception as e:
    logger.error(f"Failed to load checkpoint from {path}: {e}", exc_info=True)
    raise
```

---

## 4. 控制台输出规范 🔴 MUST

### 4.1 训练启动输出

```
============================================================
Experiment: baseline_v1
Seed: 42 | Device: cuda:0 (NVIDIA GeForce RTX 4090)
Start Time: 2026-06-12 14:30:00
============================================================
Configuration:
  model.name:              resnet50
  model.num_classes:       100
  model.pretrained:        True
  training.batch_size:     256
  training.num_epochs:     100
  training.learning_rate:  0.001
  training.optimizer:      adamw
  training.use_amp:        True
  data.dataset_name:       imagenet
  data.image_size:         224
============================================================
Output directory: runs/20260612_143000_baseline_v1/
```

### 4.2 Epoch 输出格式

```
Epoch 5/100 ━━━━━━━━━━━━━━━━━━━━ 100% 0:02:35
  train/loss:  1.2345 → val/loss:  1.5678 | lr: 0.000950 | best: 1.5432 @ epoch 3
  train/acc:  0.6543 → val/acc:  0.5432 | best: 0.5810 @ epoch 4
```

### 4.3 实现代码

```python
# ✅ 正确: 使用 tqdm + 结构化输出
from tqdm import tqdm

def train_epoch(model, loader, criterion, optimizer, scaler, cfg, epoch, logger, metrics):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{cfg.training.num_epochs}", leave=False)

    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(cfg.device), targets.to(cfg.device)

        with torch.cuda.amp.autocast(enabled=cfg.training.use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        total_loss += loss.item()
        # pbar 实时显示（不是 print）
        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "avg": f"{total_loss / (batch_idx + 1):.4f}",
        })

    return total_loss / len(loader)
```

### 4.4 训练结束输出

```
============================================================
Training Complete!
Duration: 02:35:42
Best val/acc:  0.7812 @ epoch 67
Best val/loss: 0.9234 @ epoch 67
Checkpoint: runs/20260612_143000_baseline_v1/checkpoints/best_model.pt
============================================================
```

---

## 5. 实验追踪 🟡 SHOULD

### 5.1 自动创建运行目录

```python
# ✅ 正确: src/utils/metrics.py
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

class ExperimentTracker:
    """Unified interface for experiment tracking.

    Supports: TensorBoard, W&B, and plain JSON logging.
    """

    def __init__(
        self,
        experiment_name: str,
        output_dir: str = "./runs",
        use_tensorboard: bool = True,
        wandb_project: Optional[str] = None,
    ):
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(output_dir) / f"{self.timestamp}_{experiment_name}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_history: Dict[str, list] = {}

        # TensorBoard
        self.writer = None
        if use_tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.run_dir / "tensorboard")

        # W&B
        self.wandb_run = None
        if wandb_project is not None:
            import wandb
            self.wandb_run = wandb.init(
                project=wandb_project,
                name=f"{self.timestamp}_{experiment_name}",
                dir=str(self.run_dir),
            )

    def log_metrics(self, metrics: Dict[str, float], step: int, phase: str = "train"):
        """Log metrics with phase prefix.

        Args:
            metrics: Dict of metric_name -> value.
            step: Global step (epoch number).
            phase: 'train' or 'val'.
        """
        for name, value in metrics.items():
            key = f"{phase}/{name}"
            self.metrics_history.setdefault(key, []).append(value)

            if self.writer:
                self.writer.add_scalar(key, value, step)
            if self.wandb_run:
                self.wandb_run.log({key: value, "epoch": step})

    def log_config(self, config: Dict[str, Any]):
        """Record hyperparameters for experiment tracking."""
        if self.writer:
            # TensorBoard hparams
            from torch.utils.tensorboard.summary import hparams
            self.writer.add_text("config", json.dumps(config, indent=2))
        if self.wandb_run:
            self.wandb_run.config.update(config)

    def save_metrics(self):
        """Save metrics history as JSON."""
        with open(self.run_dir / "metrics.json", 'w') as f:
            json.dump(self.metrics_history, f, indent=2)

    def close(self):
        if self.writer:
            self.writer.close()
        if self.wandb_run:
            self.wandb_run.finish()
```

### 5.2 Metric 命名规范

```
# ✅ 正确命名
train/loss          val/loss
train/accuracy      val/accuracy
train/f1_score      val/f1_score
train/learning_rate

# ❌ 错误命名
loss_train, val_loss   # 前缀不一致
loss                   # 没有指明 train/val
acc                    # 缩写不清晰
```

---

## 6. Checkpoint 管理 🔴 MUST

### 6.1 标准实现

```python
# ✅ 正确: src/utils/checkpoint.py
import torch
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: Dict[str, Any],
    metrics: Dict[str, float],
    checkpoint_dir: Path,
    is_best: bool = False,
    filename: Optional[str] = None,
):
    """Save a training checkpoint.

    Args:
        model: Model instance.
        optimizer: Optimizer instance.
        epoch: Current epoch number (0-indexed).
        config: Full experiment configuration dict.
        metrics: Current metrics dict (e.g., {'val/loss': 0.5, 'val/acc': 0.85}).
        checkpoint_dir: Directory to save checkpoints.
        is_best: If True, also save as 'best_model.pt'.
        filename: Custom filename, or auto-generated.
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "metrics": metrics,
    }

    # Save periodic checkpoint
    if filename is None:
        filename = f"checkpoint_epoch_{epoch:03d}.pt"
    path = checkpoint_dir / filename
    torch.save(checkpoint, path)
    logger.info(f"Checkpoint saved: {path}")

    # Always update latest
    latest_path = checkpoint_dir / "latest.pt"
    torch.save(checkpoint, latest_path)

    # Save best
    if is_best:
        best_path = checkpoint_dir / "best_model.pt"
        torch.save(checkpoint, best_path)
        logger.info(f"Best model saved: {best_path} (metrics={metrics})")


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Load checkpoint and restore model/optimizer state.

    Args:
        path: Checkpoint file path.
        model: Model to restore weights into.
        optimizer: Optional optimizer to restore state into.
        device: Device to load checkpoint on.

    Returns:
        The full checkpoint dict with restored state.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    logger.info(
        f"Checkpoint loaded: {path} (epoch={checkpoint.get('epoch', '?')})"
    )
    return checkpoint
```

### 6.2 Checkpoint 目录结构

```
checkpoints/
├── checkpoint_epoch_000.pt      # Epoch 0 (可选)
├── checkpoint_epoch_050.pt      # 每 N 个 epoch 保存
├── checkpoint_epoch_100.pt      # 最终 epoch
├── latest.pt                    # 始终指向最新
└── best_model.pt                # 最佳指标模型
```

### 6.3 保存时机

```python
# ✅ 正确: 训练循环中的 checkpoint 逻辑
SAVE_EVERY_N_EPOCHS = 10  # 定期保存

for epoch in range(num_epochs):
    train_metrics = train_one_epoch(...)
    val_metrics = validate(...)

    is_best = val_metrics["val/acc"] > best_acc
    if is_best:
        best_acc = val_metrics["val/acc"]

    # 每 N 个 epoch 或最佳时保存
    if (epoch + 1) % SAVE_EVERY_N_EPOCHS == 0 or is_best:
        save_checkpoint(
            model, optimizer, epoch,
            config=cfg.to_dict(),
            metrics={**train_metrics, **val_metrics},
            checkpoint_dir=checkpoint_dir,
            is_best=is_best,
        )
```

---

## 7. 训练循环 🔴 MUST

### 7.1 标准 Trainer 结构

```python
# ✅ 正确: src/trainers/trainer.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler
from tqdm import tqdm
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)

class Trainer:
    """Standard training loop with AMP, gradient accumulation, and logging.

    Args:
        model: PyTorch model.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        criterion: Loss function.
        optimizer: Optimizer.
        cfg: Training configuration.
        metrics_tracker: ExperimentTracker instance.
        checkpoint_dir: Directory for saving checkpoints.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        cfg,  # TrainConfig
        metrics_tracker,
        checkpoint_dir,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.cfg = cfg
        self.tracker = metrics_tracker
        self.checkpoint_dir = checkpoint_dir

        self.scaler = GradScaler(enabled=cfg.use_amp)
        self.device = cfg.device

        self.best_metric = 0.0
        self.current_epoch = 0

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch. Returns dict of average metrics."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f"Train Epoch {self.current_epoch+1}", leave=False)

        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            with torch.cuda.amp.autocast(enabled=self.cfg.use_amp):
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss = loss / self.cfg.gradient_accumulation_steps

            self.scaler.scale(loss).backward()

            if (batch_idx + 1) % self.cfg.gradient_accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.max_grad_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            total_loss += loss.item() * self.cfg.gradient_accumulation_steps
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)

            pbar.set_postfix({
                "loss": f"{total_loss / (batch_idx + 1):.4f}",
                "acc": f"{correct / total:.4f}",
            })

        return {
            "loss": total_loss / len(self.train_loader),
            "acc": correct / total,
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation. Returns dict of average metrics."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.val_loader, desc=f"Val Epoch {self.current_epoch+1}", leave=False)

        for inputs, targets in pbar:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)

            pbar.set_postfix({
                "loss": f"{total_loss / (total / targets.size(0)):.4f}",
                "acc": f"{correct / total:.4f}",
            })

        return {
            "loss": total_loss / len(self.val_loader),
            "acc": correct / total,
        }

    def fit(self, resume_from: str = None):
        """Run full training loop."""
        start_epoch = 0

        if resume_from:
            ckpt = load_checkpoint(resume_from, self.model, self.optimizer)
            start_epoch = ckpt["epoch"] + 1
            self.best_metric = ckpt.get("metrics", {}).get("val/acc", 0.0)
            logger.info(f"Resumed from epoch {start_epoch}")

        for epoch in range(start_epoch, self.cfg.num_epochs):
            self.current_epoch = epoch

            train_metrics = self.train_epoch()
            self.tracker.log_metrics(train_metrics, step=epoch, phase="train")

            val_metrics = self.validate()
            self.tracker.log_metrics(val_metrics, step=epoch, phase="val")

            # Log epoch summary
            lr = self.optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch {epoch+1}/{self.cfg.num_epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics['acc']:.4f} | "
                f"LR: {lr:.6f}"
            )

            # Checkpoint
            is_best = val_metrics["acc"] > self.best_metric
            if is_best:
                self.best_metric = val_metrics["acc"]

            save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                config=self.cfg.to_dict(),
                metrics={**train_metrics, **val_metrics},
                checkpoint_dir=self.checkpoint_dir,
                is_best=is_best,
            )

        logger.info(f"Training complete. Best val/acc: {self.best_metric:.4f}")
```

### 7.2 禁止的反模式

```python
# ❌ 错误: 所有逻辑堆在 train.py 一个文件
# ❌ 错误: 没有 AMP 支持
# ❌ 错误: 没有梯度裁剪
# ❌ 错误: 手动 .cuda() 而不是 .to(device)
# ❌ 错误: 没有 model.train() / model.eval() 切换
# ❌ 错误: validation 时忘记 torch.no_grad()
# ❌ 错误: 在 validation 阶段调用 optimizer.zero_grad()
```

---

## 8. 数据管线 🔴 MUST

### 8.1 Dataset 标准实现

```python
# ✅ 正确: src/data/dataset.py
from torch.utils.data import Dataset
from typing import Tuple, Optional, Callable
from pathlib import Path
from PIL import Image

class ImageClassificationDataset(Dataset):
    """Image classification dataset.

    Args:
        image_paths: List of image file paths.
        labels: List of integer labels.
        transform: torchvision transforms (applied to image).
    """

    def __init__(
        self,
        image_paths: list[Path],
        labels: list[int],
        transform: Optional[Callable] = None,
    ):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

        assert len(image_paths) == len(labels), \
            f"Mismatch: {len(image_paths)} images vs {len(labels)} labels"

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label
```

### 8.2 禁止在 `__getitem__` 中做复杂变换

```python
# ❌ 错误: 在 __getitem__ 中手动做数据增强
def __getitem__(self, idx):
    image = Image.open(self.paths[idx])
    # 不要在这里写！应该在 transform 里配置
    if random.random() < 0.5:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
    angle = random.uniform(-10, 10)
    image = image.rotate(angle)
    # ...

# ✅ 正确: 变换通过 torchvision.transforms 配置
from torchvision.transforms import v2

transform = v2.Compose([
    v2.Resize((224, 224)),
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomRotation(degrees=10),
    v2.ToTensor(),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
```

### 8.3 DataLoader 标准化

```python
# ✅ 正确: 统一的 DataLoader 创建
def create_dataloaders(cfg: DataConfig):
    """Create train/val/test dataloaders from config."""
    train_dataset = build_dataset(cfg, split="train")
    val_dataset = build_dataset(cfg, split="val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,       # 训练集 shuffle
        num_workers=cfg.num_workers,
        pin_memory=True,    # GPU 训练加速
        drop_last=True,     # 丢弃不完整 batch（BN 要求）
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size * 2,  # val 可以用更大 batch
        shuffle=False,      # 验证集不 shuffle
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return train_loader, val_loader
```

---

## 9. 可复现性 🟡 SHOULD

### 9.1 统一随机种子

```python
# ✅ 正确: src/utils/seed.py
import random
import numpy as np
import torch
import logging

logger = logging.getLogger(__name__)

def set_seed(seed: int = 42, deterministic: bool = True):
    """Set all random seeds for reproducibility.

    Args:
        seed: Random seed.
        deterministic: If True, enable cudnn deterministic mode (slower but reproducible).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        logger.warning(
            "cudnn.deterministic=True may reduce training speed"
        )
    else:
        torch.backends.cudnn.benchmark = True

    logger.info(f"Random seed set to {seed} (deterministic={deterministic})")
```

### 9.2 环境信息记录

```python
# ✅ 正确: 记录环境元数据
def get_env_info() -> dict:
    """Get training environment info for reproducibility."""
    import sys
    import torch

    info = {
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_memory_gb"] = torch.cuda.get_device_properties(0).total_mem / 1e9

    return info
```

---

## 10. 代码质量 🟡 SHOULD

### 10.1 Docstring 规范（Google Style）

```python
# ✅ 正确
def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Forward pass of ResNet backbone.

    Args:
        x: Input tensor of shape (B, C, H, W), where:
            B = batch size
            C = input channels (3 for RGB)
            H, W = image height and width

    Returns:
        Output logits of shape (B, num_classes). No softmax applied.

    Raises:
        ValueError: If input tensor does not have 4 dimensions.
    """
    if x.dim() != 4:
        raise ValueError(f"Expected 4D input, got {x.dim()}D")
    return self.classifier(self.backbone(x))
```

### 10.2 Type Hints

```python
# ✅ 正确: 关键函数使用 type hints
from typing import Dict, Tuple, Optional, List

def compute_metrics(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    prefix: str = "val",
) -> Dict[str, float]:
    ...

def build_optimizer(
    model: nn.Module,
    cfg: TrainConfig,
) -> torch.optim.Optimizer:
    ...

# ❌ 错误: 没有 type hints
def compute_metrics(outputs, targets, prefix="val"):
    ...
```

### 10.3 禁止全局状态

```python
# ❌ 错误: 全局变量
DEVICE = "cuda:0"
CURRENT_EPOCH = 0

# ✅ 正确: 通过参数传递或配置对象
class Trainer:
    def __init__(self, cfg):
        self.device = cfg.device
        self.current_epoch = 0
```

### 10.4 模型定义规范

```python
# ✅ 正确: 清晰的模型结构
class MyModel(nn.Module):
    """CNN model for CIFAR-10 classification.

    Architecture:
        - Conv2d(3, 64, 3) → BatchNorm → ReLU → MaxPool
        - Conv2d(64, 128, 3) → BatchNorm → ReLU → MaxPool
        - Conv2d(128, 256, 3) → BatchNorm → ReLU → AdaptiveAvgPool
        - Linear(256, 10)
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Input: (B, 3, 32, 32) → Output: (B, 10)."""
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
```

---

## 11. Callback 系统 🟡 SHOULD

### 11.1 设计原则

Callback 解耦训练核心逻辑与副作用（checkpoint、early stopping、日志等），让 Trainer 保持纯净，用户可以自由组合需要的行为。

```python
# ✅ 正确: 通过 Callback 注入行为
trainer = Trainer(
    model, train_loader, val_loader, criterion, optimizer, cfg,
    callbacks=[
        EarlyStopping(patience=10, monitor="val/loss"),
        ModelCheckpoint(ckpt_dir),
        TensorBoardCallback(writer),
        NanMonitor(mode="abort"),
    ],
)
```

### 11.2 标准 Callback 接口

```python
class Callback:
    def on_train_begin(self, trainer): ...
    def on_train_end(self, trainer): ...
    def on_epoch_begin(self, trainer, epoch): ...
    def on_epoch_end(self, trainer, epoch, metrics): ...
    def on_batch_begin(self, trainer, batch_idx, batch): ...
    def on_batch_end(self, trainer, batch_idx, loss): ...
```

### 11.3 内置 Callback 列表

| Callback | 功能 |
|----------|------|
| `EarlyStopping` | 指标不改善时停止训练 |
| `ModelCheckpoint` | 定期/最佳/最新 checkpoint 保存 |
| `LRSchedulerCallback` | Step LR scheduler |
| `TensorBoardCallback` | 写入 TensorBoard 日志 |
| `ConsoleLogger` | 标准化 epoch 摘要输出 |
| `NanMonitor` | NaN/Inf 检测（abort/skip/warn） |
| `GenerateSamples` | GAN/生成式任务：定期生成样本 |

---

## 12. 推理与评估 🔴 MUST

### 12.1 Evaluator 标准接口

```python
# ✅ 正确: templates/core/evaluators/evaluator.py
class Evaluator:
    def __init__(self, model, device, transform_fn=None): ...
    
    @torch.no_grad()
    def predict(self, dataloader) -> np.ndarray: ...
    
    def evaluate(self, dataloader, metrics) -> Dict[str, float]: ...
    
    def save_predictions(self, predictions, path): ...
```

### 12.2 推理入口规范

`inference.py` 必须：
- 通过 `--checkpoint` 加载模型
- 批量推理 + 进度条
- 可选：如果有 ground truth，输出指标
- 保存结果为 `.npy`/`.npz`/`.json`
- 使用 `logger.info` 而非 `print`

---

## 13. Domain 适配规范 🟡 SHOULD

### 13.1 适配原则

- **Core 不妥协**：`utils/{logger,checkpoint,metrics,seed}.py` 在所有 Domain 中完全一致
- **Domain 可替换**：`data/dataset.py`, `models/model.py` 按 Domain 选择模板
- **Trainer 可扩展**：通过 Callback 注入 Domain 特定逻辑

### 13.2 Domain 模板速查

| Domain | Dataset 模板 | Model 模板 | Trainer 模板 |
|--------|-------------|-----------|-------------|
| **CV** | `ImageDataset` (PIL → tensor) | `CNNClassifier` | `Trainer` |
| **NLP** | `TextClassificationDataset` (tokenize) | `TransformerClassifier` | `NLPTrainer` |

### 13.3 自定义 Domain

当现有 Domain 不匹配时：

```python
# DOMAIN: custom_multi_modal
# DESCRIPTION: CLIP-style vision-language model
# INHERITS: core config, logging, checkpoint, seed
# CUSTOM: custom Dataset, custom Model, custom loss
```

---

## Agent 行为规范 v2

### 写新代码时
1. **必须**判断项目 Domain（CV/NLP/Audio/...）并加载对应模板
2. **必须**使用 §2 的配置管理方案（禁止硬编码超参）
3. **必须**使用 §3 的 logging 方案（禁止 print）
4. **必须**遵循 §6 的 checkpoint 格式
5. **必须**使用 Callback 系统（不硬编码副作用逻辑）
6. **必须**提供 inference.py 入口
7. **建议**复制最接近的 Domain 模板作为起点
8. **如果 Domain 不匹配**，退回到 §0.3 最小合规集

### 修改已有代码时
1. 先检查当前代码是否违反 MUST 规则
2. 如有违反，先修正再添加新功能
3. 不要同时在代码中混用规范和反模式
4. 修改模型时同步更新 docstring 中的 shape 说明
5. 新增逻辑应该以 Callback 形式添加，而非直接修改 Trainer

### 用户要求不规范写法时
1. 警告用户该做法违反规范
2. 给出规范的替代方案
3. 如果用户坚持，标注 `# HACK:` 或 `# CUSTOM_OVERRIDE:` 注释说明
