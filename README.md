# Deep Learning Code Standards — Agent Skill

> **一句话**: 让 AI Coding Agent 写出规范、可维护、可复现的深度学习代码。
>
> **适用平台**: [Claude Code](https://claude.ai/code) | [Codex (OpenAI)](https://openai.com/index/introducing-codex/)
>
> **框架**: PyTorch (主), 通用原则适用于 TensorFlow/JAX

---

## 🎯 解决什么问题？

AI agent 在写深度学习代码时常见问题：

| 问题 | 表现 |
|------|------|
| 🔀 **结构混乱** | 根目录散落十几个 `.py` 脚本，`model_v1.py`, `model_v2_final.py` |
| 🖨️ **print 满天飞** | 训练信息全用 `print()`，没有日志级别，没有文件记录 |
| 🔢 **硬编码超参** | `batch_size=32`, `lr=0.001` 写死在代码各处 |
| 💾 **Checkpoint 随意** | 只保存 `model.state_dict()`，丢了 optimizer/config/metrics |
| 🔄 **不可复现** | 不设 seed，不记录环境，换个 GPU 结果完全不同 |
| 📊 **实验难追踪** | 不知道哪个 run 对应哪组参数，结果无处可查 |

**本 Skill 提供一套完整规范 + 模板 + 检查工具**，让 agent 自动遵循最佳实践。

---

## 📁 项目结构

```
dl-code-standards/
├── README.md                              # ← 你在这里
├── STANDARDS.md                           # 完整规范文档 (10 个维度)
├── SKILL.md                               # Skill 核心定义 (agent 执行指令)
│
├── claude/CLAUDE.md                       # Claude Code 集成文件
├── codex/.codex/rules/dl-standards.md     # Codex 集成文件
│
├── templates/                             # 标准模板（复制即用）
│   ├── project/
│   │   ├── config.py                      # dataclass + YAML 配置
│   │   ├── data/dataset.py                # Dataset 标准实现
│   │   ├── models/model.py                # 模型定义模板
│   │   ├── trainers/trainer.py            # Trainer 标准模板
│   │   └── utils/
│   │       ├── logger.py                  # 日志系统
│   │       ├── metrics.py                 # 实验追踪 (TB/W&B)
│   │       ├── checkpoint.py              # Checkpoint 管理
│   │       └── seed.py                    # 可复现性工具
│   ├── train.py                           # 训练入口模板
│   └── config.yaml                        # YAML 配置模板
│
├── checks/                                # 合规检查脚本
│   ├── check_logging.py                   # 检查 print/日志使用
│   ├── check_structure.py                 # 检查项目结构
│   └── check_reproducibility.py           # 检查可复现性
│
└── examples/                              # 完整示例
    └── image_classification/              # CIFAR-10 分类（端到端）
```

---

## 🚀 快速开始

### 1. 在 Claude Code 中使用

将本目录下的 `claude/CLAUDE.md` 内容复制到你的 DL 项目根目录的 `CLAUDE.md` 中：

```bash
cp claude/CLAUDE.md /path/to/your-dl-project/CLAUDE.md
```

或将本仓库的 `STANDARDS.md` 和 `templates/` 一起复制过去。

Claude Code 会自动检测 DL 项目并激活该 Skill。
触发条件：项目包含 `torch`、`nn.Module`、`train.py` 等关键字，或有 `models/`、`trainers/` 目录结构。

### 2. 在 Codex 中使用

将 `codex/.codex/rules/dl-standards.md` 复制到你的项目中：

```bash
cp -r codex/.codex /path/to/your-dl-project/
```

Codex 会将此规则作为 always rule 加载，在编写任何 DL 相关代码时自动生效。

### 3. 使用模板启动新项目

```bash
# 复制模板结构
cp -r templates/project /path/to/new-dl-project/src
cp templates/train.py /path/to/new-dl-project/
cp templates/config.yaml /path/to/new-dl-project/configs/default.yaml

# 安装依赖
pip install torch torchvision tqdm tensorboard pyyaml
```

### 4. 运行合规检查

```bash
# 检查日志使用
python checks/check_logging.py /path/to/your-project

# 检查项目结构
python checks/check_structure.py /path/to/your-project

# 检查可复现性
python checks/check_reproducibility.py /path/to/your-project
```

### 5. 运行示例

```bash
cd examples/image_classification
pip install -r requirements.txt
python train.py  # 自动下载 CIFAR-10 并开始训练
```

---

## 📋 规范速览

| # | 维度 | 等级 | 核心规则 |
|---|------|------|---------|
| 1 | 项目结构 | 🔴 MUST | 标准目录布局，禁止根目录散落脚本 |
| 2 | 配置管理 | 🔴 MUST | dataclass + YAML，**禁止硬编码超参** |
| 3 | 日志管理 | 🔴 MUST | 使用 logging，**禁止 print** |
| 4 | 控制台输出 | 🔴 MUST | tqdm 进度条 + 结构化 epoch 摘要 |
| 5 | 实验追踪 | 🟡 SHOULD | TensorBoard/W&B，JSON metrics 历史 |
| 6 | Checkpoint | 🔴 MUST | 保存 model+optimizer+config+metrics |
| 7 | 训练循环 | 🔴 MUST | AMP + Gradient Clip + train/eval 切换 |
| 8 | 数据管线 | 🔴 MUST | Dataset 标准实现，transform 分离 |
| 9 | 可复现性 | 🟡 SHOULD | set_seed + 环境记录 + 依赖锁定 |
| 10 | 代码质量 | 🟡 SHOULD | Google docstring + Type Hints |

> 完整规范见 [STANDARDS.md](./STANDARDS.md)

---

## 🔴 vs 🟡 规则说明

- **🔴 MUST（强制）**: Agent 必须遵守。检测到违规时主动指出并要求修正。用户可以 override 但 agent 会标注 `# HACK:`。
- **🟡 SHOULD（推荐）**: Agent 建议但允许跳过。适合快速实验场景，但正式训练前应补齐。

---

## 🤖 Agent 行为变化

使用本 Skill 后，agent 的行为会发生以下变化：

### 写新代码时
1. 先检查项目结构 → 不完整则先创建标准目录
2. 创建配置系统 → 所有超参从 config 读取
3. 使用 logging → 不使用 print
4. 使用标准 checkpoint 格式
5. 训练循环包含 AMP + gradient clipping

### 修改已有代码时
1. 先扫描是否违反 MUST 规则
2. 报告违规 → 修复违规 → 再添加新功能
3. 不在同一函数中混用规范和反模式

### 用户要求不规范写法时
1. 警告："这违反了 XX 规范，建议使用 YY 替代"
2. 如用户坚持 → 标注 `# HACK:` 或 `# TODO:` 注释

---

## 📊 合规评分

| 维度 | 分值 |
|------|------|
| 项目结构 | 10 |
| 配置管理 | 15 |
| 日志管理 | 15 |
| 控制台输出 | 10 |
| 实验追踪 | 10 |
| Checkpoint | 15 |
| 训练循环 | 10 |
| 数据管线 | 5 |
| 可复现性 | 5 |
| 代码质量 | 5 |
| **满分** | **100** |

- ≥80: ✅ 合规
- 60-79: ⚠️ 基本合规，需改进
- <60: ❌ 需要整改

---

## 📝 贡献

本项目旨在持续完善 DL 代码规范。欢迎提出改进建议或补充新模板。

## 📄 许可

MIT License
