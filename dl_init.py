#!/usr/bin/env python3
"""DL Project Scaffolder — create standardized deep learning projects.

Creates a new project directory with all required structure and templates,
following the DL Code Standards.

Usage:
    python dl_init.py cv_classification --name my_project [--output /path/to/dir]
    python dl_init.py nlp_classification --name text_classifier
    python dl_init.py core --name my_custom_project
    python dl_init.py --list          # List available templates

Template types:
    core               Universal core only (no domain-specific code)
    cv_classification  CV image classification (CNN + transforms)
    nlp_classification NLP text classification (Transformer + tokenizer)
"""

import argparse
import sys
import shutil
from pathlib import Path
from typing import Dict, List

# Path to this script's directory
ROOT = Path(__file__).resolve().parent
TEMPLATES_CORE = ROOT / "templates" / "core"
TEMPLATES_DOMAINS = ROOT / "templates" / "domains"


TEMPLATES = {
    "core": {
        "description": "Universal core structure (config, logging, checkpoint, seed)",
        "dirs": [
            "src",
            "src/data",
            "src/models",
            "src/trainers",
            "src/utils",
            "configs",
        ],
        "copy": {
            TEMPLATES_CORE / "config.py": "src/config.py",
            TEMPLATES_CORE / "utils" / "logger.py": "src/utils/logger.py",
            TEMPLATES_CORE / "utils" / "metrics.py": "src/utils/metrics.py",
            TEMPLATES_CORE / "utils" / "checkpoint.py": "src/utils/checkpoint.py",
            TEMPLATES_CORE / "utils" / "seed.py": "src/utils/seed.py",
            TEMPLATES_CORE / "trainers" / "trainer.py": "src/trainers/trainer.py",
            TEMPLATES_CORE / "trainers" / "callbacks.py": "src/trainers/callbacks.py",
            TEMPLATES_CORE / "evaluators" / "evaluator.py": "src/evaluators/evaluator.py",
            ROOT / "templates" / "train.py": "train.py",
            ROOT / "templates" / "inference.py": "inference.py",
            ROOT / "templates" / "config.yaml": "configs/default.yaml",
        },
        "init_files": [
            "src/__init__.py",
            "src/data/__init__.py",
            "src/models/__init__.py",
            "src/trainers/__init__.py",
            "src/utils/__init__.py",
            "src/evaluators/__init__.py",
        ],
    },
    "cv_classification": {
        "description": "CV image classification (CNN/ViT + transforms)",
        "extends": "core",
        "dirs": [],
        "copy": {
            TEMPLATES_DOMAINS / "cv" / "data" / "dataset.py": "src/data/dataset.py",
            TEMPLATES_DOMAINS / "cv" / "models" / "backbone.py": "src/models/model.py",
        },
        "init_files": [],
    },
    "nlp_classification": {
        "description": "NLP text classification (Transformer + tokenizer)",
        "extends": "core",
        "dirs": [],
        "copy": {
            TEMPLATES_DOMAINS / "nlp" / "data" / "dataset.py": "src/data/dataset.py",
            TEMPLATES_DOMAINS / "nlp" / "data" / "tokenizer_utils.py": "src/data/tokenizer_utils.py",
            TEMPLATES_DOMAINS / "nlp" / "models" / "transformer.py": "src/models/model.py",
            TEMPLATES_DOMAINS / "nlp" / "trainers" / "nlp_trainer.py": "src/trainers/nlp_trainer.py",
        },
        "init_files": [],
    },
    "audio_classification": {
        "description": "Audio classification (mel spectrogram + CNN/Encoder)",
        "extends": "core",
        "dirs": [],
        "copy": {
            TEMPLATES_DOMAINS / "audio" / "data" / "dataset.py": "src/data/dataset.py",
            TEMPLATES_DOMAINS / "audio" / "data" / "transforms.py": "src/data/transforms.py",
            TEMPLATES_DOMAINS / "audio" / "models" / "encoder.py": "src/models/model.py",
        },
        "init_files": [],
    },
    "rl": {
        "description": "Reinforcement Learning (DQN/PPO) (extends: core)",
        "extends": "core",
        "dirs": [],
        "copy": {
            TEMPLATES_DOMAINS / "rl" / "data" / "dataset.py": "src/data/buffer.py",
            TEMPLATES_DOMAINS / "rl" / "models" / "policy.py": "src/models/policy.py",
            TEMPLATES_DOMAINS / "rl" / "trainers" / "rl_trainer.py": "src/trainers/rl_trainer.py",
            TEMPLATES_DOMAINS / "rl" / "env_utils.py": "src/env_utils.py",
        },
        "init_files": [],
    },
    "gnn": {
        "description": "Graph Neural Networks (GCN/GAT/GIN) (extends: core)",
        "extends": "core",
        "dirs": [],
        "copy": {
            TEMPLATES_DOMAINS / "gnn" / "data" / "dataset.py": "src/data/dataset.py",
            TEMPLATES_DOMAINS / "gnn" / "models" / "gnn_model.py": "src/models/model.py",
            TEMPLATES_DOMAINS / "gnn" / "trainers" / "gnn_trainer.py": "src/trainers/gnn_trainer.py",
        },
        "init_files": [],
    },
}


def create_project(template_name: str, project_name: str, output_dir: Path):
    """Create a new DL project from a template.

    Args:
        template_name: Template key (e.g., "cv_classification").
        project_name: Project name (used as directory name).
        output_dir: Parent directory for the new project.
    """
    if template_name not in TEMPLATES:
        print(f"Error: Unknown template '{template_name}'")
        print(f"Available: {list(TEMPLATES.keys())}")
        sys.exit(1)

    template = TEMPLATES[template_name]
    project_dir = output_dir / project_name

    if project_dir.exists():
        print(f"Error: Directory already exists: {project_dir}")
        sys.exit(1)

    print(f"Creating project: {project_name}")
    print(f"  Template: {template_name} — {template['description']}")
    print(f"  Location: {project_dir}")
    print()

    # ---- 1. Handle template inheritance ----
    all_dirs = []
    all_copy = {}
    all_inits = []

    # Resolve extends chain
    to_process = [template_name]
    while to_process:
        name = to_process.pop(0)
        tmpl = TEMPLATES[name]
        all_dirs.extend(tmpl.get("dirs", []))
        all_copy.update(tmpl.get("copy", {}))
        all_inits.extend(tmpl.get("init_files", []))
        if "extends" in tmpl and tmpl["extends"]:
            to_process.append(tmpl["extends"])

    # ---- 2. Create directories ----
    for dir_path in sorted(set(all_dirs)):
        full_path = project_dir / dir_path
        full_path.mkdir(parents=True, exist_ok=True)

    # ---- 3. Copy template files ----
    copied_files = []
    for src, dst in all_copy.items():
        src_path = Path(src)
        dst_path = project_dir / dst

        if not src_path.exists():
            print(f"  [WARN] Source not found: {src_path}")
            continue

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)

        # Replace placeholders
        content = dst_path.read_text(encoding="utf-8")
        content = content.replace("{{PROJECT_NAME}}", project_name)
        dst_path.write_text(content, encoding="utf-8")

        copied_files.append(str(dst_path.relative_to(project_dir)))

        rel_src = src_path.relative_to(ROOT)
        print(f"  Copy: {rel_src} -> {dst}")

    # ---- 4. Create __init__.py files ----
    for init_file in sorted(set(all_inits)):
        init_path = project_dir / init_file
        if not init_path.exists():
            init_path.parent.mkdir(parents=True, exist_ok=True)
            init_path.touch()

    # ---- 5. Create .gitignore ----
    gitignore = project_dir / ".gitignore"
    gitignore.write_text(
        "__pycache__/\n*.pyc\n*.pyo\n.DS_Store\nruns/\n*.pt\n*.pth\nwandb/\n"
    )

    # ---- 6. Create README stub ----
    readme = project_dir / "README.md"
    readme.write_text(
        f"# {project_name}\n\n"
        f"Created from template: `{template_name}`\n\n"
        f"## Usage\n\n"
        f"```bash\n"
        f"# Train\n"
        f"python train.py --config configs/default.yaml\n\n"
        f"# Inference\n"
        f"python inference.py --checkpoint runs/xxx/checkpoints/best_model.pt\n"
        f"```\n\n"
        f"## Structure\n\n"
        f"```\n"
        f"project/\n"
        f"├── train.py\n"
        f"├── inference.py\n"
        f"├── configs/default.yaml\n"
        f"└── src/\n"
        f"    ├── config.py\n"
        f"    ├── data/dataset.py\n"
        f"    ├── models/model.py\n"
        f"    ├── trainers/\n"
        f"    └── utils/\n"
        f"```\n"
    )

    print()
    print("=" * 60)
    print(f"Project '{project_name}' created successfully!")
    print(f"  cd {project_dir}")
    print(f"  python train.py --config configs/default.yaml")
    print("=" * 60)


def list_templates():
    """Print available templates."""
    print("Available templates:")
    print("-" * 60)
    for name, info in TEMPLATES.items():
        extends = f" (extends: {info.get('extends')})" if info.get("extends") else ""
        print(f"  {name:<25s} {info['description']}{extends}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="DL Project Scaffolder — create standardized DL projects.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python dl_init.py cv_classification --name my_cv_project
  python dl_init.py nlp_classification --name my_nlp_project --output ~/projects
  python dl_init.py core --name my_custom_dl_project
  python dl_init.py --list
        """,
    )

    parser.add_argument(
        "template", nargs="?", default=None,
        help="Template to use (core, cv_classification, nlp_classification)",
    )
    parser.add_argument("--name", type=str, default=None, help="Project name")
    parser.add_argument(
        "--output", type=str, default=".",
        help="Output directory (default: current directory)",
    )
    parser.add_argument("--list", action="store_true", help="List available templates")

    args = parser.parse_args()

    if args.list:
        list_templates()
        return

    if not args.template or not args.name:
        parser.print_help()
        print("\nUse --list to see available templates.")
        sys.exit(1)

    create_project(args.template, args.name, Path(args.output))


if __name__ == "__main__":
    main()
