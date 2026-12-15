"""Architecture audit for the engine/backend split (review regulation A).

Run:  .venv/bin/python tools/audit_architecture.py

Checks:
1. AST import graph: engine/ imports no torch/mlx/torch_npu and no model
   family; backend/ imports no model family.
2. Engine class/Protocol/dataclass members carry no paired framework suffix
   (``*_torch`` / ``*_mlx``) and no model-family fields.
3. Minimal Protocol stub tests pass (run as pytest node ids).
4. Split stickiness: no <30-line file with <=1 internal importer and no
   >5 private-symbol import from a single module.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "nanovllm_omni"

FRAMEWORKS = {"torch", "mlx", "torch_npu"}
MODEL_PREFIX = "nanovllm_omni.models"
MODEL_MEMBER_NAMES = {
    "text_state",
    "emitted_filler",
    "text_finished",
    "content_len",
    "bridge_hidden",
    "bridge_states",
}
PAIRED_SUFFIXES = ("_torch", "_mlx")
PAIRED_PREFIXES = ("torch_", "mlx_")
PRIVATE_IMPORT_LIMIT = 5
TINY_FILE_LINES = 30
STUB_TESTS = (
    "tests/test_backend_wiring.py::test_ar_stage_runs_with_only_the_declared_runner_and_backend_methods",
    "tests/test_backend_wiring.py::test_paged_execution_takes_only_step_data",
)


def _py_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.py") if "__pycache__" not in path.parts)


def _module_name(path: Path) -> str:
    return ".".join(path.relative_to(REPO).with_suffix("").parts)


def _imports(tree: ast.AST, module_name: str) -> list[tuple[int, str]]:
    package_parts = module_name.rsplit(".", 1)[0].split(".")
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.level:
                prefix = package_parts[: len(package_parts) - (node.level - 1)]
                resolved = ".".join([*prefix, node.module])
            else:
                resolved = node.module
            found.append((node.lineno, resolved))
    return found


def check_imports() -> list[str]:
    violations: list[str] = []
    rules = {
        PACKAGE / "engine": FRAMEWORKS | {MODEL_PREFIX},
        PACKAGE / "backend": {MODEL_PREFIX},
    }
    for root, forbidden in rules.items():
        for path in _py_files(root):
            tree = ast.parse(path.read_text())
            for line, name in _imports(tree, _module_name(path)):
                if any(name == bad or name.startswith(bad + ".") for bad in forbidden):
                    violations.append(f"{path.relative_to(REPO)}:{line}: imports {name}")
    return violations


def check_member_names() -> list[str]:
    violations: list[str] = []
    for path in _py_files(PACKAGE / "engine"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                names: list[str] = []
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.append(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    names.append(item.target.id)
                elif isinstance(item, ast.Assign):
                    names.extend(
                        target.id for target in item.targets if isinstance(target, ast.Name)
                    )
                for name in names:
                    if (
                        name.endswith(PAIRED_SUFFIXES)
                        or name.startswith(PAIRED_PREFIXES)
                        or name.startswith("bridge_")
                        or name in MODEL_MEMBER_NAMES
                    ):
                        violations.append(
                            f"{path.relative_to(REPO)}:{item.lineno}: " f"{node.name}.{name}"
                        )
    return violations


def check_split_stickiness() -> list[str]:
    violations: list[str] = []
    py_files = _py_files(PACKAGE)
    imported_by: dict[str, set[str]] = defaultdict(set)
    for path in py_files:
        tree = ast.parse(path.read_text())
        importer = _module_name(path)
        for _line, name in _imports(tree, importer):
            if not name.startswith("nanovllm_omni"):
                continue
            imported_by[name].add(importer)
            parent = name.rsplit(".", 1)[0]
            if parent.startswith("nanovllm_omni"):
                imported_by[parent].add(importer)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            private = [alias.name for alias in node.names if alias.name.startswith("_")]
            if len(private) > PRIVATE_IMPORT_LIMIT:
                violations.append(
                    f"{path.relative_to(REPO)} imports {len(private)} private names "
                    f"from {node.module}: {', '.join(private)}"
                )
    for path in py_files:
        if path.name == "__init__.py":
            continue
        lines = len(path.read_text().splitlines())
        if lines >= TINY_FILE_LINES:
            continue
        module = _module_name(path)
        importers = imported_by.get(module, set()) - {module}
        if len(importers) <= 1:
            violations.append(
                f"{path.relative_to(REPO)}: {lines} lines, "
                f"internal importers={sorted(importers)}"
            )
    return violations


def check_stub_tests() -> list[str]:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=short", *STUB_TESTS],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return []
    tail = (result.stdout + result.stderr).strip().splitlines()[-12:]
    return ["Protocol stub tests failed:"] + tail


def main() -> int:
    checks = [
        ("import graph", check_imports),
        ("member names", check_member_names),
        ("split stickiness", check_split_stickiness),
        ("protocol stubs", check_stub_tests),
    ]
    failures = 0
    for label, check in checks:
        violations = check()
        if violations:
            failures += 1
            print(f"[FAIL] {label}")
            for violation in violations:
                print(f"  - {violation}")
        else:
            print(f"[PASS] {label}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
