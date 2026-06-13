# Deep Learning Code Standards — Skill

> **Skill 名称**: `dl-code-standards`
> **版本**: 1.0.0
> **适用模型**: Claude Code (Claude 4.x), Codex (OpenAI)
> **触发条件**: 当用户在深度学习项目中编写/修改 Python 代码时（检测到 `torch`, `nn.Module`, `DataLoader`, `training` 等关键字，或项目包含 `models/`, `trainers/`, `train.py` 等结构时自动激活）

---

## 🎯 Skill 目标

**核心问题**: 当前 agent 在深度学习项目中容易"打补丁式编程"——不遵循项目结构，随处 print，硬编码超参，checkpoint 格式混乱，导致项目管理崩溃。

**解决方案**: 本 Skill 提供一套强制 + 推荐的代码规范，agent 在生成/修改代码时自动遵循，确保代码一致性、可维护性和可复现性。

---

## 📋 执行检查清单 (Checklist)

Agent 在**每次生成 DL 代码**时，必须逐项检查：

### Pre-generation（写代码前）
- [ ] 确认项目结构符合标准（§1）—— 如需新建文件，放入正确目录
- [ ] 确认配置方案 —— 检查是否已有 `src/config.py`，如有则使用，没有则创建
- [ ] 确认日志系统 —— 检查是否已有 `src/utils/logger.py`，禁止使用 `print()`

### During-generation（写代码时）
- [ ] 所有超参来自 config 对象（禁止硬编码数字）
- [ ] 使用 `logging` 而非 `print()`
- [ ] 模型 forward 有 docstring（含 shape 说明）
- [ ] 训练循环使用 AMP + Gradient Clipping
- [ ] Checkpoint 保存/加载使用标准接口

### Post-generation（写代码后）
- [ ] 自检：是否有 `print()` 残留
- [ ] 自检：是否有硬编码超参
- [ ] 自检：model.train() / model.eval() 调用是否正确
- [ ] 自检：验证时有 `torch.no_grad()`

---

## 🔴 MUST 规则（违反时必须指出并要求修正）

### M1: 禁止 `print()` 输出训练信息

```python
# 🚫 检测到 print -> 立即警告
print(f"Epoch {epoch}: loss={loss}")
```

修正：使用 `logger.info()` / `logger.debug()`

### M2: 禁止硬编码超参数

```python
# 🚫 检测到硬编码数字 -> 立即警告
batch_size = 32
lr = 0.001
```

修正：全部从 config 对象读取

### M3: 强制使用标准 checkpoint 格式

```python
# 🚫 检测到 torch.save(model.state_dict(), ...) 直接裸保存 -> 警告
```

修正：使用 `save_checkpoint()` 函数（包含 model + optimizer + config + metrics）

### M4: 强制验证时 `torch.no_grad()`

```python
# 🚫 检测到 validation 函数缺少 @torch.no_grad() 或 with torch.no_grad() -> 警告
```

### M5: 强制 model.train() / model.eval() 切换

```python
# 🚫 检测到训练循环缺少 .train() 调用，或验证缺少 .eval() 调用 -> 警告
```

### M6: 禁止在 Dataset `__getitem__` 中做复杂变换

修正：变换应通过 `transform` 参数传入，使用 `torchvision.transforms` 或 `albumentations` 配置

### M7: 配置文件结构

项目必须包含以下目录或文件之一：
- `src/config.py`（dataclass）
- `configs/*.yaml`（YAML）
- 或两者组合

---

## 🟡 SHOULD 规则（检测到时提醒，但不强制）

### S1: 建议使用实验追踪器
检测到没有 TensorBoard/W&B/JSON metrics 记录 → 建议添加 `ExperimentTracker`

### S2: 建议使用 set_seed()
检测到没有随机种子设置 → 建议添加 `utils/seed.py`

### S3: 建议使用 type hints
关键函数缺少 type hints → 建议补充

### S4: 建议 google-style docstring
公开方法缺少 docstring → 建议补充

### S5: 建议记录环境信息
训练脚本未记录 torch version, GPU 型号等 → 建议添加

### S6: 建议使用 tqdm
batch 级循环没有进度条 → 建议添加

---

## 🔄 常见场景处理流程

### 场景 1: 用户要求"写一个训练脚本"

```
1. 先检查项目是否有 src/ 结构
   ├── 有 → 使用现有结构
   └── 无 → 按标准创建目录结构
2. 创建/读取 src/config.py
3. 创建/读取 src/utils/logger.py
4. 创建/读取 src/utils/checkpoint.py
5. 创建/读取 src/utils/metrics.py（ExperimentTracker）
6. 创建 src/data/dataset.py
7. 创建 src/models/model.py
8. 创建 src/trainers/trainer.py
9. 创建 train.py（入口脚本，组装以上模块）
10. 创建 configs/default.yaml
11. 运行 M1-M7 自检
```

### 场景 2: 用户要求"修改模型结构"

```
1. 读取现有模型代码
2. 检查：
   ├── forward() 是否有 docstring（含 shape）？ → 没有则补充
   ├── 是否有硬编码参数？ → 改为从 __init__ 参数传入
   └── 是否遵循命名规范？ → 修正
3. 修改模型结构
4. 更新 forward docstring 中的 shape 说明
5. 如果影响配置，同步更新 config 和 yaml
```

### 场景 3: 用户要求"调试训练过程"（想加 print）

```
1. 提醒：应该用 logger.debug() 而不是 print()
2. 如果确实需要临时输出：用 logger.debug() + 设置日志级别为 DEBUG
3. 务必在调试完成后清理临时日志
```

### 场景 4: 用户要求"快速实验，不用管规范"

```
1. 提醒：不符合规范的代码难以复现和回溯
2. 最小合规集：至少使用 config 管理超参 + checkpoint 保存配置
3. 可以在注释中标注 # QUICK_EXP: 说明临时性
4. 建议即使快速实验也用 ExperimentTracker 记录到 runs/quick_exp/
```

---

## 📁 模板使用指南

Agent 在创建新文件时，应参考 `templates/` 目录下的模板：

| 需求 | 模板文件 |
|------|---------|
| 配置管理 | `templates/project/config.py` |
| 日志系统 | `templates/project/utils/logger.py` |
| 指标追踪 | `templates/project/utils/metrics.py` |
| Checkpoint | `templates/project/utils/checkpoint.py` |
| 数据集 | `templates/project/data/dataset.py` |
| 模型 | `templates/project/models/model.py` |
| 训练器 | `templates/project/trainers/trainer.py` |
| 训练入口 | `templates/train.py` |
| YAML 配置 | `templates/config.yaml` |

---

## 🤖 自动激活检测

Skill 应在以下任一条件满足时自动激活：

1. **关键字触发**: 用户消息或代码包含 `torch`, `nn.Module`, `DataLoader`, `Dataset`, `training`, `train.py`, `checkpoint`, `optimizer`, `learning_rate`, `batch_size`, `epoch` 等深度学习关键字
2. **文件结构触发**: 当前项目存在 `models/`, `trainers/`, `train.py`, `src/config.py` 等文件/目录
3. **明确请求**: 用户说"训练一个模型"、"写深度学习代码"等

---

## 📊 合规性打分

Agent 可以为项目生成合规性报告：

| 维度 | 检查项 | 分值 |
|------|--------|------|
| 项目结构 | 目录布局合理、无散落脚本 | 10 |
| 配置管理 | 无硬编码、dataclass/YAML | 15 |
| 日志管理 | 无 print、使用 logging | 15 |
| 控制台输出 | 格式规范、有进度条 | 10 |
| 实验追踪 | 有 Tracker、metrics 记录 | 10 |
| Checkpoint | 格式标准、含 config | 15 |
| 训练循环 | AMP、clip、.train()/.eval() | 10 |
| 数据管线 | Dataset 规范、transform | 5 |
| 可复现性 | set_seed、环境记录 | 5 |
| 代码质量 | docstring、type hints | 5 |

**评分**: ≥80 合规 / 60-79 基本合规 / <60 需要整改
