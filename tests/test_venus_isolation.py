"""Isolation, import-integrity, orphan-module, DAG, and complexity tests for Venus."""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

FORBIDDEN_RUNTIME_DEPS = frozenset({"torch", "megatron", "ray", "sglang", "vllm"})
REPO_ROOT = Path(__file__).resolve().parent.parent

# Explicit non-static entry points into ``venus/`` (CLI flags, SGLang plugin env vars,
# external adapter hooks, or documented public library facades).
EXPLICIT_ENTRYPOINTS = frozenset(
    {
        "venus/_insight",
        "venus/config/__main__",  # python -m venus.config
        "venus/config/cli",  # venus-config CLI entry point
        "venus/harness/catalog",  # HARNESS_CATALOG public registry
        "venus/harness/fanout",  # Fixed-seed harness rollout fanout
        "venus/harness/harness_hooks",  # Default harness lifecycle hooks (DEFAULT_HOOKS string path)
        "venus/harness/lifecycle",  # Production harness session lifecycle orchestrator
        "venus/harness/sft",  # Normalized trace & piecewise SFT exporter
        "venus/harness/spec",  # HarnessRegistry / builtin_registry()
        "venus/harness/tcloud",  # TCloudSandbox harness runner bridge
        "venus/harness/verifier",  # Isolated business & integrity verifier
        "venus/opd/contracts",  # Dependency-light OPD contract enums
        "venus/opd/recipes/dispatch",  # --custom-rm-path venus.opd.recipes.dispatch.reward_func
        "venus/opd/recipes/ropd_rewards",  # --custom-rm-path venus.opd.recipes.ropd_rewards.reward_func
        "venus/opd/recipes/teacher_kd",  # --rollout-function-path venus.opd.recipes.teacher_kd.generate_rollout
        "venus/opd/registry",  # --opd-strategy-path venus.opd.registry.create_strategy
        "venus/qat/dense_int4_qat",  # Dense INT4 fake-quant TE hook (OPEN_TRAINING_INT4_FAKE_QAT_FLAG)
        "venus/qat/loss",  # --custom-loss-function-path venus.qat.loss.distill_loss
        "venus/qat/qad",  # --rollout-function-path venus.qat.qad.generate_rollout
        "venus/qat/native_resume_audit",  # Opt-in TE checkpoint resume audit (VENUS_RESUME_AUDIT_DIR)
        "venus/qat/sglang_models/models",  # SGLANG_EXTERNAL_MODEL_PACKAGE=venus.qat.sglang_models
        "venus/sandbox/tcloud",  # TCloudSandbox public backend
    }
)


def _is_type_checking_guard(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _collect_module_level_imports(stmts: list[ast.stmt], found: set[str]) -> None:
    for node in stmts:
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
        elif isinstance(node, ast.If):
            if _is_type_checking_guard(node.test):
                _collect_module_level_imports(node.orelse, found)
            else:
                _collect_module_level_imports(node.body, found)
                _collect_module_level_imports(node.orelse, found)
        elif isinstance(node, ast.Try):
            _collect_module_level_imports(node.body, found)
            for handler in node.handlers:
                _collect_module_level_imports(handler.body, found)
            _collect_module_level_imports(node.orelse, found)
            _collect_module_level_imports(node.finalbody, found)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            _collect_module_level_imports(node.body, found)


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    _collect_module_level_imports(tree.body, found)
    return found


def _existing_venus_modules() -> dict[str, Path]:
    mods: dict[str, Path] = {}
    for py_file in sorted((REPO_ROOT / "venus").rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).with_suffix("")
        parts = list(rel.parts)
        mods[".".join(parts)] = py_file
        if parts[-1] == "__init__":
            mods[".".join(parts[:-1])] = py_file
    return mods


def _resolve_import_targets(py_file: Path, tree: ast.AST) -> list[tuple[int, str]]:
    rel = py_file.relative_to(REPO_ROOT).with_suffix("")
    parts = list(rel.parts)
    base_pkg = parts[:-1]
    targets: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                if node.level - 1 > len(base_pkg):
                    targets.append((node.lineno, f"<invalid-relative-level:{node.level}>"))
                    continue
                up = base_pkg[: len(base_pkg) - (node.level - 1)]
                prefix = ".".join(up + ([node.module] if node.module else []))
            else:
                prefix = node.module or ""
            if prefix:
                targets.append((node.lineno, prefix))
                for alias in node.names:
                    if alias.name != "*":
                        targets.append((node.lineno, f"{prefix}.{alias.name}"))
    return targets


def _extract_target_names(target: ast.expr, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _extract_target_names(elt, out)


def _collect_defined_symbols(stmts: list[ast.stmt], syms: set[str]) -> None:
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            syms.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                _extract_target_names(tgt, syms)
        elif isinstance(node, ast.AnnAssign):
            _extract_target_names(node.target, syms)
        elif isinstance(node, ast.ImportFrom):
            syms.update(a.asname or a.name for a in node.names if a.name != "*")
        elif isinstance(node, ast.Import):
            syms.update(a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.If):
            _collect_defined_symbols(node.body, syms)
            _collect_defined_symbols(node.orelse, syms)
        elif isinstance(node, ast.Try):
            _collect_defined_symbols(node.body, syms)
            for handler in node.handlers:
                _collect_defined_symbols(handler.body, syms)
            _collect_defined_symbols(node.orelse, syms)
            _collect_defined_symbols(node.finalbody, syms)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            _collect_defined_symbols(node.body, syms)


def _defined_symbols(py_file: Path, mod_name: str, all_mods: dict[str, Path]) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    syms: set[str] = set()
    _collect_defined_symbols(tree.body, syms)
    # Resolve explicit lazy __getattr__ facades without allowing arbitrary missing names
    if mod_name == "venus.harnesses":
        from venus.harness.catalog import HARNESS_SPECS

        syms.update(spec.export_name for spec in HARNESS_SPECS.values())
    elif mod_name == "venus.agent.adapters":
        from venus.agent.adapters import _ADAPTER_BASES

        syms.update(_ADAPTER_BASES)
    elif mod_name == "venus.opd" and "venus.opd.vanilla" in all_mods:
        syms.update(_defined_symbols(all_mods["venus.opd.vanilla"], "venus.opd.vanilla", all_mods))
    return syms


@pytest.mark.parametrize("subpkg", ["agent", "config", "harness", "harnesses", "sandbox"])
def test_standalone_venus_subpackages_have_zero_gpu_or_slime_top_level_imports(subpkg: str) -> None:
    pkg_dir = REPO_ROOT / "venus" / subpkg
    assert pkg_dir.is_dir()
    for py_file in sorted(pkg_dir.rglob("*.py")):
        imports = _top_level_imports(py_file)
        forbidden = imports & (FORBIDDEN_RUNTIME_DEPS | {"slime"})
        assert not forbidden, f"{py_file.relative_to(REPO_ROOT)} imports forbidden modules: {sorted(forbidden)}"


def _check_venus_target(target: str, existing: dict[str, Path]) -> bool:
    if target.startswith("slime.venus"):
        return False
    if target == "venus" or target.startswith("venus."):
        return target in existing or any(m.startswith(target + ".") for m in existing)
    return True


def _check_file_imports(py_file: Path, existing: dict[str, Path]) -> tuple[list[str], list[str]]:
    src = py_file.read_text(encoding="utf-8")
    rel = str(py_file.relative_to(REPO_ROOT))
    stale = [f"{rel}:{n}" for n, line in enumerate(src.splitlines(), 1) if "slime.venus" in line]
    broken: list[str] = []
    base_pkg = list(py_file.relative_to(REPO_ROOT).with_suffix("").parts)[:-1]
    for node in ast.walk(ast.parse(src, filename=rel)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _check_venus_target(alias.name, existing):
                    broken.append(f"{rel}:{node.lineno} -> {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                if node.level - 1 > len(base_pkg):
                    broken.append(f"{rel}:{node.lineno} -> <invalid-relative-level:{node.level}>")
                    continue
                up = base_pkg[: len(base_pkg) - (node.level - 1)]
                target = ".".join(up + ([node.module] if node.module else []))
            else:
                target = node.module or ""
            if not _check_venus_target(target, existing):
                broken.append(f"{rel}:{node.lineno} -> {target}")
    return stale, broken


def test_zero_broken_internal_imports_or_stale_slime_venus_refs() -> None:
    existing = _existing_venus_modules()
    broken: list[str] = []
    stale: list[str] = []
    for py_file in sorted((REPO_ROOT / "venus").rglob("*.py")):
        file_stale, file_broken = _check_file_imports(py_file, existing)
        stale.extend(file_stale)
        broken.extend(file_broken)
    assert not broken, "Broken internal Venus imports:\n" + "\n".join(broken)
    assert not stale, "Stale slime.venus references:\n" + "\n".join(stale)


def test_venus_subpackage_dependency_graph_is_acyclic() -> None:
    graph: dict[str, set[str]] = defaultdict(set)
    for py_file in sorted((REPO_ROOT / "venus").rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT)
        if len(rel.parts) < 3:
            continue
        src_pkg = rel.parts[1]
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
        for _, target in _resolve_import_targets(py_file, tree):
            if target.startswith("venus."):
                dst_parts = target.split(".")
                if len(dst_parts) >= 2 and dst_parts[1] != src_pkg and not dst_parts[1].startswith("_"):
                    graph[src_pkg].add(dst_parts[1])

    state: dict[str, int] = {}
    cycles: list[list[str]] = []

    def dfs(node: str, stack: list[str]) -> None:
        state[node] = 1
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt) == 1:
                cycles.append(stack[stack.index(nxt) :] + [nxt])
            elif state.get(nxt, 0) == 0:
                dfs(nxt, stack + [nxt])
        state[node] = 2

    for node in sorted(list(graph)):
        if state.get(node, 0) == 0:
            dfs(node, [node])

    assert not cycles, f"Circular dependencies across venus/* subpackages: {cycles}"


def test_zero_missing_imported_symbols_across_venus() -> None:
    all_mods = _existing_venus_modules()
    mod_symbols: dict[str, set[str]] = {
        mod: _defined_symbols(path, mod, all_mods) for mod, path in all_mods.items() if not mod.endswith(".__init__")
    }

    missing: list[str] = []
    for py_file in sorted((REPO_ROOT / "venus").rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT).with_suffix("")
        base_pkg = list(rel.parts)[:-1]
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level > 0:
                assert node.level - 1 <= len(base_pkg), f"{rel}:{node.lineno} relative level exceeds package root"
                up = base_pkg[: len(base_pkg) - (node.level - 1)]
                target_mod = ".".join(up + ([node.module] if node.module else []))
            else:
                target_mod = node.module or ""
            if target_mod not in mod_symbols:
                continue
            syms = mod_symbols[target_mod]
            for alias in node.names:
                if alias.name == "*":
                    continue
                if alias.name not in syms and f"{target_mod}.{alias.name}" not in all_mods:
                    missing.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} -> {target_mod}.{alias.name}")
    assert not missing, "Missing imported symbols across venus:\n" + "\n".join(missing)


def _mod_key(mod_path: Path) -> str:
    key = str(mod_path.relative_to(REPO_ROOT).with_suffix(""))
    return key[:-9] if key.endswith("/__init__") else key


def _string_literals(tree: ast.AST) -> list[str]:
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def _contains_token(text: str, token: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_.]){re.escape(token)}(?![A-Za-z0-9_])", text) is not None


def _build_venus_forward_graph(all_mods: dict[str, Path], venus_files: dict[str, Path]) -> dict[str, set[str]]:
    fwd: dict[str, set[str]] = defaultdict(set)
    for py_file in sorted((REPO_ROOT / "venus").rglob("*.py")):
        src_key = str(py_file.relative_to(REPO_ROOT).with_suffix(""))
        src_pkg = _mod_key(py_file)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=src_key)
        for _, target in _resolve_import_targets(py_file, tree):
            if target in all_mods:
                tgt_path = all_mods[target]
                fwd[src_pkg].add(str(tgt_path.relative_to(REPO_ROOT).with_suffix("")))
                fwd[src_pkg].add(_mod_key(tgt_path))
        if src_key.startswith("venus/harnesses/"):
            literals = _string_literals(tree)
            for cand_key, cand_path in venus_files.items():
                if (
                    cand_key.startswith("venus/harnesses/")
                    and cand_key != src_key
                    and any(_contains_token(lit, cand_path.name) for lit in literals)
                ):
                    fwd[src_pkg].add(cand_key)
    return fwd


def _collect_external_roots(all_mods: dict[str, Path]) -> set[str]:
    from venus.harness.catalog import HARNESS_SPECS

    roots: set[str] = set(EXPLICIT_ENTRYPOINTS)
    for spec in HARNESS_SPECS.values():
        roots.add(spec.harness.split(":", 1)[0].replace(".", "/"))
        if spec.adapter and spec.adapter.startswith("venus."):
            roots.add(spec.adapter.split(":", 1)[0].replace(".", "/"))
    venus_mod_items = [(m, _mod_key(p)) for m, p in all_mods.items() if m.startswith("venus.")]
    for scan_dir in (REPO_ROOT / "slime", REPO_ROOT / "docker" / "patch"):
        for src_file in scan_dir.rglob("*"):
            if not src_file.is_file() or src_file.suffix not in {".py", ".patch"}:
                continue
            txt = src_file.read_text(encoding="utf-8", errors="replace")
            if src_file.suffix == ".py":
                tree = ast.parse(txt, filename=str(src_file.relative_to(REPO_ROOT)))
                roots.update(
                    _mod_key(all_mods[t]) for _, t in _resolve_import_targets(src_file, tree) if t in all_mods
                )
                literals = _string_literals(tree)
                roots.update(k for m, k in venus_mod_items if any(_contains_token(lit, m) for lit in literals))
            else:
                roots.update(k for m, k in venus_mod_items if _contains_token(txt, m))
    return roots


def test_no_orphan_venus_modules() -> None:
    """Every non-__init__ module in venus/ must be reachable from slime/, docker/patch/, catalog, or EXPLICIT_ENTRYPOINTS."""
    all_mods = _existing_venus_modules()
    venus_files = {
        str(p.relative_to(REPO_ROOT).with_suffix("")): p
        for p in sorted((REPO_ROOT / "venus").rglob("*.py"))
        if p.name != "__init__.py"
    }
    fwd = _build_venus_forward_graph(all_mods, venus_files)
    visited: set[str] = set()
    stack = list(_collect_external_roots(all_mods))
    while stack:
        cur = stack.pop()
        if cur not in visited:
            visited.add(cur)
            stack.extend(fwd.get(cur, set()) - visited)

    orphans = sorted(key for key in venus_files if key not in visited)
    assert not orphans, "Unreferenced orphan modules in venus/:\n" + "\n".join(orphans)


def _max_control_nesting(func_node: ast.AST, depth: int = 0) -> int:
    best = depth
    for child in ast.iter_child_nodes(func_node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        inc = (
            1 if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)) else 0
        )
        best = max(best, _max_control_nesting(child, depth + inc))
    return best


def test_venus_complexity_and_nesting_ceilings() -> None:
    nest_violations: list[str] = []
    for py_file in sorted((REPO_ROOT / "venus").rglob("*.py")):
        rel = str(py_file.relative_to(REPO_ROOT))
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            nest = _max_control_nesting(node)
            if nest > 6:
                nest_violations.append(f"{rel}:{node.lineno} {node.name} (nesting={nest} > 6)")
    assert not nest_violations, "Functions exceeding nesting ceiling:\n" + "\n".join(nest_violations)

    ruff_bin = shutil.which("ruff") or str(Path(sys.executable).with_name("ruff"))
    if not Path(ruff_bin).is_file():
        pytest.skip("ruff binary not installed; cannot enforce McCabe C901 <= 15 ceiling")
    proc = subprocess.run(
        [ruff_bin, "check", "--select", "C901", "--config", "lint.mccabe.max-complexity=15", "venus"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Functions exceeding McCabe C901 > 15:\n{proc.stdout}\n{proc.stderr}"


def test_all_standalone_venus_modules_import_without_gpu_runtime() -> None:
    """Import every standalone venus/{agent,config,harness,harnesses,sandbox} module with GPU/slime blocked via meta_path."""
    probe = r"""
import importlib, pathlib, sys
BLOCKED = {"torch", "megatron", "ray", "sglang", "vllm", "slime"}

class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked forbidden runtime dependency: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())
sys.path.insert(0, ".")
failures = []
for subpkg in ("agent", "config", "harness", "harnesses", "sandbox"):
    for py_file in sorted((pathlib.Path("venus") / subpkg).rglob("*.py")):
        if py_file.name.endswith("_runner.py") or py_file.name == "__main__.py":
            continue
        parts = list(py_file.with_suffix("").parts)
        mod_name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        try:
            importlib.import_module(mod_name)
        except Exception as exc:
            failures.append(f"{mod_name}: {type(exc).__name__}: {exc}")
try:
    from venus.harness.spec import builtin_registry
    reg = builtin_registry()
    reg.validate_options("codex", {})
except Exception as exc:
    failures.append(f"builtin_registry(): {type(exc).__name__}: {exc}")
if failures:
    print("\n".join(failures), file=sys.stderr)
    sys.exit(1)
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Standalone Venus modules failed isolated import:\n{proc.stderr}\n{proc.stdout}"


def test_no_personal_host_paths_or_custom_forbidden_patterns() -> None:
    """Reject hardcoded personal workstation paths and optional env-supplied forbidden patterns."""
    import os

    patterns: list[str] = [r"/Users/[A-Za-z0-9._-]+/", r"C:\\Users\\[A-Za-z0-9._-]+\\"]
    extra_file = os.environ.get("VENUS_FORBIDDEN_PATTERNS_FILE")
    if extra_file and Path(extra_file).is_file():
        patterns.extend(
            line.strip()
            for line in Path(extra_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
    pattern = re.compile("|".join(patterns), re.IGNORECASE)
    listed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    hits: list[str] = []
    for raw_rel in listed.stdout.decode("utf-8", errors="replace").split("\0"):
        if not raw_rel or not (
            raw_rel.startswith(("venus/", "examples/", "tests/test_venus", "tests/test_tcloud", "README"))
            or raw_rel == "NOTICE"
        ):
            continue
        file_path = REPO_ROOT / raw_rel
        if not file_path.is_file():
            continue
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{raw_rel}:{lineno}: {line.strip()[:120]}")
    assert not hits, "Forbidden paths/patterns leaked into Venus files:\n" + "\n".join(hits[:40])
