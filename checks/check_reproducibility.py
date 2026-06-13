#!/usr/bin/env python3
"""Check reproducibility practices in a DL project.

Checks for:
- seed setting (torch.manual_seed, np.random.seed)
- cudnn deterministic settings
- Environment logging
- requirements.txt or pyproject.toml

Usage:
    python checks/check_reproducibility.py /path/to/project
"""

import ast
import sys
from pathlib import Path
from typing import List, Tuple, Set


class ReproducibilityChecker(ast.NodeVisitor):
    """AST visitor that checks reproducibility-related calls."""

    def __init__(self, filename: str):
        self.filename = filename
        self.has_seed: Set[str] = set()
        self.has_cudnn_deterministic = False
        self.has_env_logging = False

    def visit_Call(self, node):
        # Check for seed setting
        if isinstance(node.func, ast.Attribute):
            full_name = self._get_full_name(node.func)
            if full_name in [
                "torch.manual_seed",
                "torch.cuda.manual_seed",
                "torch.cuda.manual_seed_all",
                "np.random.seed",
                "numpy.random.seed",
                "random.seed",
            ]:
                self.has_seed.add(full_name)

            if full_name == "torch.backends.cudnn.deterministic":
                self.has_cudnn_deterministic = True
            if full_name == "torch.backends.cudnn.benchmark":
                pass  # Tracked via deterministic

        self.generic_visit(node)

    def _get_full_name(self, node) -> str:
        """Recursively resolve attribute chain to full dotted name."""
        parts = []
        current = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
        elif isinstance(current, ast.Attribute):
            parts.append(self._get_full_name(current))
        return ".".join(reversed(parts))


def check_project(project_path: Path) -> dict:
    """Check project reproducibility compliance."""
    project_path = Path(project_path).resolve()
    if not project_path.is_dir():
        print(f"Error: {project_path} is not a directory")
        sys.exit(1)

    results = {
        "has_requirements": False,
        "has_seed": False,
        "seed_sources": [],
        "has_cudnn_deterministic": False,
        "has_env_logging": False,
    }

    print(f"Checking reproducibility: {project_path}")
    print("-" * 60)

    # 1. Dependency file
    print("\n[DEPS] Dependency Locking:")
    req_files = ["requirements.txt", "pyproject.toml", "environment.yml", "Pipfile"]
    for rf in req_files:
        if (project_path / rf).exists():
            print(f"  [OK] {rf} found")
            results["has_requirements"] = True
            break
    else:
        print("  [FAIL] No dependency file found (requirements.txt, pyproject.toml, etc.)")

    # 2. Seed setting in code
    print("\n[SEED] Random Seed Setting:")
    py_files = list(project_path.rglob("*.py"))
    exclude = {"venv", ".venv", "env", "__pycache__", ".git"}
    py_files = [f for f in py_files if not any(e in f.parts for e in exclude)]

    all_seeds = set()
    all_cudnn = False

    for filepath in py_files:
        try:
            source = filepath.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(filepath))
        except Exception:
            continue

        checker = ReproducibilityChecker(str(filepath))
        checker.visit(tree)

        all_seeds |= checker.has_seed
        all_cudnn = all_cudnn or checker.has_cudnn_deterministic

        # Quick grep for environment logging
        if "torch.__version__" in source or "torch.version.cuda" in source:
            results["has_env_logging"] = True

    if all_seeds:
        print(f"  [OK] Seed functions found: {', '.join(sorted(all_seeds))}")
        results["has_seed"] = True
        results["seed_sources"] = sorted(all_seeds)
    else:
        print("  [FAIL] No seed setting found. Add set_seed() at training start.")

    # 3. CUDNN determinism
    print("\n[CUDNN] CUDNN Deterministic Mode:")
    if all_cudnn:
        print("  [OK] torch.backends.cudnn.deterministic found")
        results["has_cudnn_deterministic"] = True
    else:
        print("  [WARN] Not found - may cause non-deterministic results on GPU")

    # 4. Environment logging
    print("\n[ENV] Environment Logging:")
    if results["has_env_logging"]:
        print("  [OK] Environment info logging found")
    else:
        print("  [WARN] Not found - consider logging torch version, CUDA version, GPU info")

    # Summary
    score = sum([
        results["has_requirements"],
        results["has_seed"],
        results["has_cudnn_deterministic"],
        results["has_env_logging"],
    ])

    print("\n" + "=" * 60)
    print(f"Reproducibility Score: {score}/4")
    if score == 4:
        print("[OK] Excellent reproducibility practices")
    elif score >= 2:
        print("[WARN] Adequate, but can improve")
    else:
        print("[FAIL] Poor reproducibility - results may not be reproducible")
    print("=" * 60)

    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python check_reproducibility.py <project_directory>")
        sys.exit(1)
    check_project(sys.argv[1])
