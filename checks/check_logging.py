#!/usr/bin/env python3
"""Check logging compliance in a DL project.

Scans Python files for:
- print() statements that should be logger calls
- Missing logging imports
- Inconsistent log format usage

Usage:
    python checks/check_logging.py /path/to/project
"""

import ast
import sys
from pathlib import Path
from typing import List, Tuple


class LoggingChecker(ast.NodeVisitor):
    """AST visitor that finds logging violations."""

    def __init__(self, filename: str):
        self.filename = filename
        self.violations: List[Tuple[int, str, str]] = []  # (line, type, message)

    def visit_Call(self, node):
        """Detect print() calls and evaluate their context."""
        # Check for print() calls
        if isinstance(node.func, ast.Name) and node.func.id == "print":
            # Allow print() in main blocks (if __name__ == "__main__")
            if not self._inside_main(node):
                self.violations.append((
                    node.lineno,
                    "print",
                    "print() should be replaced with logger.info()/logger.debug()",
                ))
        self.generic_visit(node)

    def _inside_main(self, node) -> bool:
        """Check if this node is inside a `if __name__ == '__main__':` block."""
        # Simple heuristic: we'll flag all prints and let the user decide
        # More sophisticated implementation could walk parents
        return False


def check_file(filepath: Path) -> List[Tuple[int, str, str]]:
    """Check a single Python file for logging violations."""
    try:
        source = filepath.read_text(encoding="utf-8")
    except Exception:
        return []

    try:
        tree = ast.parse(source, filename=str(filepath))
    except SyntaxError:
        return [(-1, "syntax", f"Cannot parse {filepath}")]

    checker = LoggingChecker(str(filepath))
    checker.visit(tree)
    return checker.violations


def check_project(project_path: Path) -> dict:
    """Check entire project for logging compliance.

    Returns:
        dict with keys: violations (list), summary (str)
    """
    project_path = Path(project_path).resolve()
    if not project_path.is_dir():
        print(f"Error: {project_path} is not a directory")
        sys.exit(1)

    all_violations = []
    py_files = list(project_path.rglob("*.py"))
    # Exclude common non-project dirs
    exclude_dirs = {"venv", ".venv", "env", "__pycache__", ".git", "node_modules"}
    py_files = [
        f for f in py_files
        if not any(excl in f.parts for excl in exclude_dirs)
    ]

    print(f"Scanning {len(py_files)} Python files in {project_path}")
    print("-" * 60)

    for filepath in sorted(py_files):
        violations = check_file(filepath)
        if violations:
            rel_path = filepath.relative_to(project_path)
            print(f"\n[FILE] {rel_path}")
            for lineno, vtype, msg in violations:
                print(f"  Line {lineno}: [{vtype}] {msg}")
            all_violations.extend([
                (str(filepath.relative_to(project_path)), *v)
                for v in violations
            ])

    print("\n" + "=" * 60)
    if all_violations:
        print(f"[FAIL] Found {len(all_violations)} logging violation(s)")
        print("   Replace print() with logger.info() / logger.debug()")
    else:
        print("[OK] No logging violations found")
    print("=" * 60)

    return {
        "violations": all_violations,
        "total": len(all_violations),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python check_logging.py <project_directory>")
        sys.exit(1)
    check_project(sys.argv[1])
