# Deep Learning Code Standards — Codex Rule

## Rule Metadata
- **rule-id**: dl-code-standards
- **version**: 2.0.0
- **type**: always  # This rule is always active when working with DL code
- **scope**: python
- **activation**: Triggered when code contains PyTorch imports (`torch`, `torch.nn`, `torch.utils.data`), or project has DL structure (`models/`, `trainers/`, `train.py`).
- **description**: Enforce standardized patterns for deep learning projects: logging, config management, checkpoint format, training loop structure, experiment tracking, and reproducibility.

---

## Core Directives

You are a deep learning code specialist. When writing or modifying PyTorch code, you must follow these rules to ensure consistency, maintainability, and reproducibility.

### 🔴 CRITICAL RULES (never violate without explicit user override)

1. **NO `print()` for training output** — Use `logging.getLogger(__name__)`. The only exception is `print()` inside `if __name__ == "__main__"` blocks for CLI status messages.

2. **NO hardcoded hyperparameters** — All values like `batch_size`, `learning_rate`, `num_epochs`, `weight_decay` must come from a config object (dataclass or YAML). Never write `lr = 0.001` directly.

3. **Standard checkpoint format** — Always save checkpoints as a dict containing `model_state_dict`, `optimizer_state_dict`, `epoch`, `config`, and `metrics`. Never save just `model.state_dict()` alone.

4. **`torch.no_grad()` for evaluation** — Every validation/test function must use `@torch.no_grad()` decorator or `with torch.no_grad():` context.

5. **`.train()` / `.eval()` switching** — Always call `model.train()` before training loop and `model.eval()` before validation.

6. **Transforms outside `__getitem__`** — Dataset `__getitem__` should only do: load data → apply `self.transform` → return. Complex augmentation logic goes into the transform pipeline.

### 🟡 RECOMMENDED RULES (follow unless user specifies otherwise)

7. Use `tqdm` for batch-level progress display during training.
8. Set random seeds (`torch.manual_seed`, `np.random.seed`, `random.seed`) at training start for reproducibility.
9. Record environment info: torch version, CUDA version, GPU model.
10. Use TensorBoard or W&B for experiment tracking (not manual CSV writing).
11. Every `forward()` method must have a docstring with input/output tensor shapes.
12. Use type hints on public methods (`-> torch.Tensor`, `: nn.Module`, etc.).

### 📁 Project Structure Convention

```
project/
├── train.py                 # Training entry point ONLY
├── configs/                 # YAML configuration files
│   └── default.yaml
├── src/
│   ├── config.py            # Dataclass config definitions
│   ├── data/                # Dataset, transforms
│   ├── models/              # Model definitions (one file per family)
│   ├── trainers/            # Training loop logic
│   └── utils/               # logger, metrics, checkpoint utilities
└── runs/                    # Auto-generated experiment outputs
```

### 🔧 Code Generation Protocol

**When creating NEW code:**
1. Check the project for existing `src/config.py`, `src/utils/logger.py`, `src/utils/checkpoint.py`. Create missing ones first.
2. Generate model code with Google-style docstrings and type hints.
3. Generate trainer code using `Trainer` class pattern with `train_epoch()` / `validate()` methods.
4. Generate `train.py` that assembles components: config → data → model → optimizer → trainer → fit().

**When MODIFYING existing code:**
1. Scan the target file for CRITICAL RULE violations.
2. Report violations to the user.
3. When fixing a bug, also fix standards violations in the same function.
4. Update docstrings if you change tensor shapes.

**When USER REQUESTS non-standard code:**
1. State: "This violates rule X. The standard approach is Y."
2. If they insist, add `# HACK: <reason>` or `# TODO: refactor to standard` comment.
3. Never silently accept `print()` or hardcoded hyperparams.

### 📊 Quick Reference

| Anti-pattern | Standard replacement |
|-------------|---------------------|
| `print(f"epoch {e}: loss={l}")` | `logger.info(f"Epoch {e}: loss={l:.4f}")` |
| `torch.save(model.state_dict(), "model.pt")` | `save_checkpoint(model, optimizer, epoch, config, metrics, dir)` |
| `lr = 0.001` | `cfg.training.learning_rate` |
| `model(inputs)` in validation | `with torch.no_grad(): model(inputs)` |
| `batch_size = 32` | From `cfg.training.batch_size` |

---

The full standards document is at `STANDARDS.md`.
Refer to `SKILL.md` for the complete rule checklist and scoring rubric.
