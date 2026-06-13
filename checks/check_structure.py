#!/usr/bin/env python3
"""Check project structure compliance.

Verifies the project follows the standard DL project layout:
- Has standard directories (src/, configs/, runs/)
- No scattered scripts in root
- Proper __init__.py files
- Config system present

Usage:
    python checks/check_structure.py /path/to/project
"""

import sys
from pathlib import Path
from typing import List, Tuple


# Standard structure expectations
REQUIRED_STRUCTURE = {
    "dirs": [
        "src",
        "src/data",
        "src/models",
        "src/trainers",
        "src/utils",
        "configs",
    ],
    "files": [
        "src/__init__.py",
        "src/data/__init__.py",
        "src/models/__init__.py",
        "src/trainers/__init__.py",
        "src/utils/__init__.py",
    ],
    "config_system": [
        # At least one of these should exist
        "src/config.py",
    ],
    "utilities": [
        "src/utils/logger.py",
        "src/utils/checkpoint.py",
    ],
}

OPTIONAL_STRUCTURE = {
    "utilities": [
        "src/utils/metrics.py",
        "src/utils/seed.py",
    ],
}


def check_project(project_path: Path) -> dict:
    """Check project structure compliance.

    Returns:
        dict with findings and score.
    """
    project_path = Path(project_path).resolve()
    if not project_path.is_dir():
        print(f"Error: {project_path} is not a directory")
        sys.exit(1)

    results = {
        "missing_dirs": [],
        "missing_files": [],
        "missing_config": [],
        "missing_utils": [],
        "scattered_scripts": [],
        "score": 0,
    }

    print(f"Checking project structure: {project_path}")
    print("-" * 60)

    # 1. Check required directories
    print("\n[DIRS] Required Directories:")
    for dir_path in REQUIRED_STRUCTURE["dirs"]:
        full_path = project_path / dir_path
        status = "[OK]" if full_path.is_dir() else "[FAIL]"
        print(f"  {status} {dir_path}/")
        if not full_path.is_dir():
            results["missing_dirs"].append(dir_path)

    # 2. Check required files
    print("\n[FILE] Required Files:")
    for file_path in REQUIRED_STRUCTURE["files"] + REQUIRED_STRUCTURE["config_system"]:
        full_path = project_path / file_path
        status = "[OK]" if full_path.exists() else "[FAIL]"
        print(f"  {status} {file_path}")
        if not full_path.exists():
            if file_path == "src/config.py":
                results["missing_config"].append(file_path)
            else:
                results["missing_files"].append(file_path)

    # 3. Check utility files
    print("\n[UTIL] Utility Files:")
    for file_path in REQUIRED_STRUCTURE["utilities"]:
        full_path = project_path / file_path
        status = "[OK]" if full_path.exists() else "[FAIL]"
        print(f"  {status} {file_path}")
        if not full_path.exists():
            results["missing_utils"].append(file_path)

    for file_path in OPTIONAL_STRUCTURE["utilities"]:
        full_path = project_path / file_path
        status = "[OK]" if full_path.exists() else "[OPT]"
        print(f"  {status} {file_path} (optional)")

    # 4. Check for scattered scripts in root
    print("\n[ROOT] Root-level Python scripts:")
    root_py_files = sorted(project_path.glob("*.py"))
    allowed_root = {"train.py", "inference.py", "setup.py"}
    scattered = [f for f in root_py_files if f.name not in allowed_root]

    if root_py_files:
        for f in root_py_files:
            if f.name in allowed_root:
                print(f"  [OK] {f.name} (allowed)")
            else:
                print(f"  [WARN] {f.name} - consider moving to src/")
                results["scattered_scripts"].append(str(f.name))
    else:
        print("  (none)")

    # 5. Check for anti-patterns
    print("\n[CHECK] Anti-pattern Checks:")
    antipatterns = []

    # Check for versioned files
    versioned = list(project_path.glob("*_v[0-9]*.py")) + list(project_path.glob("*_final*.py"))
    if versioned:
        antipatterns.append(
            f"Versioned scripts found: {[f.name for f in versioned]}"
        )

    # Check for wildcard imports
    for py_file in project_path.rglob("*.py"):
        try:
            content = py_file.read_text(encoding="utf-8")
            if "from " in content and "import *" in content:
                antipatterns.append(
                    f"Wildcard import in {py_file.relative_to(project_path)}"
                )
        except Exception:
            pass

    if antipatterns:
        for ap in antipatterns:
            print(f"  [WARN] {ap}")
    else:
        print("  [OK] No anti-patterns detected")

    # 6. Score
    total_checks = (
        len(REQUIRED_STRUCTURE["dirs"])
        + len(REQUIRED_STRUCTURE["files"])
        + 1  # config system (at least one)
        + len(REQUIRED_STRUCTURE["utilities"])
        + (1 if not scattered else 0)  # no scattered scripts
        + (1 if not antipatterns else 0)  # no antipatterns
    )
    passed = total_checks - (
        len(results["missing_dirs"])
        + len(results["missing_files"])
        + (1 if results["missing_config"] else 0)
        + len(results["missing_utils"])
        + len(results["scattered_scripts"])
        + len(antipatterns)
    )
    results["score"] = max(0, int(passed / total_checks * 100))

    print("\n" + "=" * 60)
    print(f"Structure Score: {results['score']}/100")
    if results["score"] >= 80:
        print("[OK] Project structure is compliant")
    elif results["score"] >= 60:
        print("[WARN] Project structure needs improvement")
    else:
        print("[FAIL] Project structure needs significant refactoring")
    print("=" * 60)

    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python check_structure.py <project_directory>")
        sys.exit(1)
    check_project(sys.argv[1])
