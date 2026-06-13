# Deep Learning Code Standards — Skill

> **Skill 名称**: `dl-code-standards`
> **版本**: 2.0.0
> **适用模型**: Claude Code (Claude 4.x), Codex (OpenAI)
> **触发条件**: 自动检测 DL 项目（`torch`, `nn.Module`, `DataLoader`, `training` 等关键字；`models/`, `trainers/`, `train.py` 等结构）

---

## 🎯 Skill 目标

**核心问题**: 当前 agent 在深度学习项目中容易"打补丁式编程"——不遵循项目结构，随处 print，硬编码超参，checkpoint 格式混乱，缺乏领域适配性。

**v2.0 升级**: 新增三层架构（Core → Domain → Override），Callback 系统，推理/评估模板，测试模板，项目脚手架，NLP Domain 支持。

---

## 📋 执行检查清单 (Checklist)

### Step 0: Domain 检测（新增）
- [ ] 检测项目类型：`torchvision`/`PIL` → CV | `transformers`/`tokenizers` → NLP | `torchaudio` → Audio | `gym` → RL
- [ ] 加载对应 Domain 模板
- [ ] 如不匹配任何 Domain → 退回到 §0.3 最小合规集，标注 `# DOMAIN: custom`

### Pre-generation（写代码前）
- [ ] 确认项目结构符合标准（§1）—— 如需新建文件，放入正确目录
- [ ] 确认配置方案 —— 检查是否已有 `src/config.py`
- [ ] 确认日志系统 —— 禁止使用 `print()`
- [ ] **NEW** 检查是否需要 inference 入口

### During-generation（写代码时）
- [ ] 所有超参来自 config 对象（禁止硬编码数字）
- [ ] 使用 `logging` 而非 `print()`
- [ ] 模型 forward 有 docstring（含 shape 说明）
- [ ] 训练循环使用 AMP + Gradient Clipping
- [ ] Checkpoint 保存/加载使用标准接口
- [ ] **NEW** 副作用逻辑以 Callback 形式实现，不硬编码在 Trainer 中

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

---

## 🧠 Domain 自动检测（v2.0 新增）

Agent 必须先判断项目类型，再加载对应模板：

| 检测信号 | → Domain | 加载模板 |
|---------|----------|---------|
| `torchvision`, `PIL`, `transforms.v2`, `albumentations` | **CV** | `templates/domains/cv/` |
| `transformers`, `tokenizers`, `AutoModel`, `datasets` | **NLP** | `templates/domains/nlp/` |
| `torchaudio`, `librosa`, `wav2vec` | **Audio** | `templates/domains/audio/` |
| `gym`, `gymnasium`, `stable_baselines3` | **RL** | `templates/domains/rl/` |
| 以上均不匹配 | **custom** | 最小合规集 (core/) |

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

### 场景 5: 用户要求"添加自定义训练逻辑"（Callback 模式）

```
1. 判断新逻辑是否是副作用（checkpoint/日志/样本生成等）→ 是 → 写 Callback
2. 判断新逻辑是否改变核心训练流程 → 是 → 子类化 Trainer 或自定义 train_epoch()
3. 不要直接在 Trainer.fit() 中加代码
4. 新建 Callback 类，继承 Callback，覆盖需要的 hook
5. 在 train.py 中传入 callbacks=[..., YourCallback()]
```

### 场景 6: 用户要求"运行推理/评估"

```
1. 检查是否有 inference.py → 没有则从模板创建
2. 加载 best_model.pt / 指定 checkpoint
3. 创建 Evaluator 实例
4. 如果有 ground truth → evaluator.evaluate() 计算指标
5. 如果只有预测 → evaluator.predict() 保存结果
6. 输出格式：.npy（数组）/ .json（文本）/ .csv（表格）
```

### 场景 7: NLP 项目（新增）

```
1. 检测到 transformers/tokenizers → 激活 NLP Domain
2. 使用 TextClassificationDataset（tokenize 逻辑在 dataset 内）
3. 使用 TransformerClassifier（损失在 model.forward 中计算）
4. 使用 NLPTrainer（处理 dict batch）
5. 使用 transformers 的 scheduler（linear warmup）
```

---

## 📁 模板使用指南（v2.0 更新）

| 需求 | 模板文件 (v2.0 路径) |
|------|---------------------|
| 配置管理 | `templates/core/config.py` |
| 日志系统 | `templates/core/utils/logger.py` |
| 指标追踪 | `templates/core/utils/metrics.py` |
| Checkpoint | `templates/core/utils/checkpoint.py` |
| 随机种子 | `templates/core/utils/seed.py` |
| Trainer | `templates/core/trainers/trainer.py` |
| Callback | `templates/core/trainers/callbacks.py` |
| 推理/评估 | `templates/core/evaluators/evaluator.py` |
| 训练入口 | `templates/train.py` |
| 推理入口 | `templates/inference.py` |
| YAML 配置 | `templates/config.yaml` |
| **CV: Dataset** | `templates/domains/cv/data/dataset.py` |
| **CV: Model** | `templates/domains/cv/models/backbone.py` |
| **NLP: Dataset** | `templates/domains/nlp/data/dataset.py` |
| **NLP: Model** | `templates/domains/nlp/models/transformer.py` |
| **NLP: Trainer** | `templates/domains/nlp/trainers/nlp_trainer.py` |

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
| Callback 系统 | 副作用通过 Callback 实现 | 5 |
| 推理/评估 | 有 inference.py + Evaluator | 5 |
| Domain 适配 | 正确检测和使用 Domain 模板 | 5 |
| 项目测试 | 有数据集/模型/训练测试 | 5 |

**v2.0 满分**: 105（v1.0: 100）
**评分**: ≥85 合规 / 65-84 基本合规 / <65 需要整改
