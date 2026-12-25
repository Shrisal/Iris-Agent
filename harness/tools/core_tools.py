"""Batched core tool primitives (Windows/PowerShell-native)."""

from __future__ import annotations

import ast
import asyncio
import builtins
import difflib
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

from harness.context.cache import ObservationCache
from harness.context.redactor import DEFAULT_REDACTOR, SecretRedactor
from harness.context.xray import decode_text_smart
from harness.tools.registry import ToolRegistry, ToolSpec
from harness.tools.web_firewall import WebFirewall, WebFirewallError
from harness.tools.web_tools import GuardedWebClient

_MAX_FILE_CHARS = 16_000
_MAX_CMD_OUTPUT_CHARS = 16_000
_LINE_NUM_PREFIX_RE = re.compile(r"^\s*\d+:\s?")

_SECRET_ENV_NAME_TOKENS = ("KEY", "TOKEN", "SECRET", "PASS", "AUTH", "CREDENTIAL")
_NETWORK_CMD_RE = re.compile(
    r"\b(?:curl|wget|invoke-webrequest|invoke-restmethod|iwr|irm|nc|ncat|netcat|ssh|scp|sftp|ftp|telnet)\b",
    re.IGNORECASE,
)
_ENV_FILE_REF_RE = re.compile(r"(?:^|[\s\\/'\"])(?:\.env(?:\.txt)?|envs[\\/])", re.IGNORECASE)
_ABS_WIN_PATH_RE = re.compile(r"[a-zA-Z]:[\\/][^\s'\";|&>]*")


def _build_scrubbed_env(workspace_dir: Path, redactor: SecretRedactor) -> dict[str, str]:
    """Return a minimal child environment with zero secrets and tmp redirected inside workspace."""
    sandbox_tmp = workspace_dir / ".sandbox_tmp"
    sandbox_tmp.mkdir(parents=True, exist_ok=True)
    clean: dict[str, str] = {}
    for k, v in os.environ.items():
        up = k.upper()
        if any(tok in up for tok in _SECRET_ENV_NAME_TOKENS):
            continue
        if v and redactor.contains_secret(v):
            continue
        clean[k] = v
    clean["TEMP"] = str(sandbox_tmp)
    clean["TMP"] = str(sandbox_tmp)
    clean["HOME"] = str(sandbox_tmp)
    clean["USERPROFILE"] = str(sandbox_tmp)
    py_dir = str(Path(sys.executable).resolve().parent)
    existing_path = clean.get("PATH") or clean.get("Path") or ""
    clean["PATH"] = f"{py_dir}{os.pathsep}{existing_path}" if existing_path else py_dir
    return clean


def _split_ps_and_chains(cmd: str) -> list[str]:
    """Split top-level ` && ` chains outside quotes for PowerShell 5.1 compatibility."""
    parts: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        if not in_single and not in_double and cmd[i : i + 2] == "&&":
            seg = "".join(buf).strip()
            if seg:
                parts.append(seg)
            buf = []
            i += 2
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts or [cmd]


def _normalize_win_python(cmd: str) -> str:
    """Rewrite leading `python3 ` to `python ` on Windows to avoid Store stub."""
    if os.name == "nt":
        return re.sub(r"(^|[;&|]\s*)python3(?=\s|$)", r"\1python", cmd)
    return cmd


def _closest_lines(original: str, target: str, window: int = 30) -> str:
    """Return a 30-line numbered context window centered on the best fuzzy anchor line."""
    probe_lines = [ln.strip().lower() for ln in target.splitlines() if ln.strip()]
    if not probe_lines:
        return ""
    tokens = set(re.findall(r"[a-z0-9_]+", " ".join(probe_lines[:3])))
    all_lines = original.splitlines()
    if not all_lines:
        return ""
    best_overlap = 0
    best_idx = 0
    for idx, ln in enumerate(all_lines):
        ltoks = set(re.findall(r"[a-z0-9_]+", ln.lower()))
        overlap = len(tokens & ltoks)
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = idx
    if best_overlap == 0:
        return ""
    half = window // 2
    start = max(0, best_idx - half)
    end = min(len(all_lines), start + window)
    if end - start < window:
        start = max(0, end - window)
    rendered = [f"  {i + 1}: {all_lines[i][:120]}" for i in range(start, end)]
    return f"\nContext window (lines {start + 1}-{end} of {len(all_lines)}):\n" + "\n".join(rendered)


def _sanitize_line_prefixes_if_syntax_error(
    path: Path,
    proposed_text: str,
    *,
    allow_existing_invalid: bool = False,
) -> tuple[str, str | None]:
    """Run `ast.parse()`; on SyntaxError, strip accidental `12: ` prefixes or heal literal newlines in quotes."""
    syn_err = _check_python_syntax(path, proposed_text, allow_existing_invalid=allow_existing_invalid)
    if syn_err is None or path.suffix.lower() != ".py":
        return proposed_text, syn_err
    lines = proposed_text.splitlines()
    if any(_LINE_NUM_PREFIX_RE.match(ln) for ln in lines):
        stripped = "\n".join(_LINE_NUM_PREFIX_RE.sub("", ln) for ln in lines)
        if proposed_text.endswith("\n"):
            stripped += "\n"
        if _check_python_syntax(path, stripped, allow_existing_invalid=allow_existing_invalid) is None:
            return stripped, None
    # Safe multi-line single/double-quoted string auto-heal (e.g. raw newline inside JSON literal)
    work_lines = proposed_text.splitlines()
    had_trailing_nl = proposed_text.endswith("\n")
    raw_str_prefix_re = re.compile(r"(?<![A-Za-z0-9_])[fFbB]*[rR][fFbB]*['\"]")
    for _ in range(8):
        candidate = "\n".join(work_lines) + ("\n" if had_trailing_nl else "")
        try:
            ast.parse(candidate, filename=path.name)
            if _check_python_syntax(path, candidate, allow_existing_invalid=allow_existing_invalid) is None:
                return candidate, None
            break
        except SyntaxError as sub_exc:
            if "unterminated string literal" not in (sub_exc.msg or "").lower():
                break
            if sub_exc.lineno is None:
                break
            idx = sub_exc.lineno - 1
            if not (0 <= idx < len(work_lines) - 1):
                break
            if raw_str_prefix_re.search(work_lines[idx]):
                break
            work_lines[idx : idx + 2] = [work_lines[idx] + "\\n" + work_lines[idx + 1]]
    return proposed_text, syn_err


def _check_python_syntax(path: Path, proposed_text: str, *, allow_existing_invalid: bool = False) -> str | None:
    """In-memory `ast.parse()` syntax firewall for `.py` files (<1ms).

    Returns an error string (with line, message, and 12 surrounding lines) if the
    proposed code introduces a SyntaxError; returns None if valid or non-Python.
    """
    if path.suffix.lower() != ".py":
        return None
    if allow_existing_invalid and path.is_file():
        try:
            ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=path.name)
        except SyntaxError:
            # Existing file was already broken — allow edits aimed at repairing it.
            return None
    try:
        ast.parse(proposed_text, filename=path.name)
        return None
    except SyntaxError as exc:
        err_line = exc.lineno or 1
        lines = proposed_text.splitlines()
        lo = max(0, err_line - 6)
        hi = min(len(lines), err_line + 6)
        ctx = "\n".join(
            f"{'>' if (i + 1) == err_line else ' '} {i + 1}: {lines[i]}"
            for i in range(lo, hi)
        )
        hint = ""
        if "unterminated string literal" in (exc.msg or "").lower():
            hint = (
                "\n[Syntax Recovery Hint: Single-quoted '...' and double-quoted \"...\" strings in Python "
                "cannot contain raw newlines across lines—use json.dumps([...]), escaped '\\n', or triple quotes '''...'''.]"
            )
        return (
            f"Error: Python SyntaxError in proposed '{path.name}' at line {err_line}: {exc.msg}. "
            f"Disk file was NOT modified.\n{ctx}{hint}"
        )


def _collect_defined_names(py_file: Path) -> set[str]:
    """Collect top-level symbols exported/defined in a workspace Python module."""
    names: set[str] = set()
    try:
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="replace"), filename=py_file.name)
    except (OSError, SyntaxError):
        return names
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
                elif isinstance(t, (ast.Tuple, ast.List)):
                    for elt in t.elts:
                        if isinstance(elt, ast.Name):
                            names.add(elt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
    if py_file.name == "__init__.py":
        for sibling in py_file.parent.iterdir():
            if sibling.name == "__init__.py" or sibling.name.startswith("."):
                continue
            if sibling.suffix == ".py":
                names.add(sibling.stem)
            elif sibling.is_dir() and (sibling / "__init__.py").is_file():
                names.add(sibling.name)
    return names


def _is_overload_or_prop_accessor(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr in ("overload", "setter", "deleter"):
            return True
    return False


def _check_python_entrypoint_typo(path: Path, proposed_text: str) -> str | None:
    """Block accidental `if __name__ == '__main':` entrypoint typos before touching disk."""
    if path.suffix.lower() != ".py":
        return None
    try:
        tree = ast.parse(proposed_text, filename=path.name)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left, *node.comparators]
        if not any(isinstance(op, ast.Name) and op.id == "__name__" for op in operands):
            continue
        for op in operands:
            if isinstance(op, ast.Constant) and isinstance(op.value, str):
                s = op.value
                if s != "__main__" and s.strip().strip("_").lower() == "main":
                    return (
                        f"Error: Python entrypoint typo in '{path.name}' at line {node.lineno}: "
                        f"found `if __name__ == {s!r}:` instead of `'__main__'`. Disk file was NOT modified."
                    )
    return None


def _count_scope_defs(body: list[ast.stmt]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_overload_or_prop_accessor(stmt):
                continue
            counts[stmt.name] = counts.get(stmt.name, 0) + 1
        elif isinstance(stmt, ast.ClassDef):
            counts[stmt.name] = counts.get(stmt.name, 0) + 1
    return counts


def _find_new_duplicate_defs(orig_tree: ast.Module, prop_tree: ast.Module) -> list[str]:
    """Return function/method/class names newly duplicated (`>=2` and `> orig_count`) in `prop_tree`."""
    dups: list[str] = []
    orig_top = _count_scope_defs(orig_tree.body)
    prop_top = _count_scope_defs(prop_tree.body)
    for name, cnt in prop_top.items():
        if cnt >= 2 and cnt > orig_top.get(name, 0) and name not in dups:
            dups.append(name)

    orig_classes: dict[str, list[ast.stmt]] = {}
    for stmt in orig_tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name not in orig_classes:
            orig_classes[stmt.name] = stmt.body

    for stmt in prop_tree.body:
        if isinstance(stmt, ast.ClassDef):
            o_m = _count_scope_defs(orig_classes.get(stmt.name, []))
            p_m = _count_scope_defs(stmt.body)
            for mname, cnt in p_m.items():
                if cnt >= 2 and cnt > o_m.get(mname, 0):
                    qual = f"{stmt.name}.{mname}"
                    if qual not in dups:
                        dups.append(qual)
    return dups


def _collect_self_nested_fn_names(tree: ast.Module) -> set[str]:
    """Return function names that define an inner function with the exact same name."""
    self_nested: set[str] = set()

    def _walk(node: ast.AST, enclosing: set[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in enclosing:
                self_nested.add(node.name)
            nxt = enclosing | {node.name}
            for ch in node.body:
                _walk(ch, nxt)
            return
        for ch in ast.iter_child_nodes(node):
            _walk(ch, enclosing)

    _walk(tree, set())
    return self_nested


def _find_new_nested_same_name_defs(orig_tree: ast.Module, prop_tree: ast.Module) -> list[str]:
    """Return function names newly nested inside a function of the exact same name."""
    orig_nested = _collect_self_nested_fn_names(orig_tree)
    prop_nested = _collect_self_nested_fn_names(prop_tree)
    return sorted(prop_nested - orig_nested)


_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | {
    "__name__",
    "__file__",
    "__doc__",
    "__package__",
    "__spec__",
    "__all__",
    "__annotations__",
    "__loader__",
    "__cached__",
    "__builtins__",
    "__class__",
    "__dict__",
    "__module__",
    "__qualname__",
}


def _extract_target_names(node: ast.AST, out: set[str]) -> None:
    if isinstance(node, ast.Name):
        out.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            _extract_target_names(elt, out)
    elif isinstance(node, ast.Starred):
        _extract_target_names(node.value, out)


def _extract_pattern_names(pat: ast.AST, out: set[str]) -> None:
    if hasattr(ast, "MatchAs") and isinstance(pat, ast.MatchAs):
        if pat.name:
            out.add(pat.name)
        if pat.pattern is not None:
            _extract_pattern_names(pat.pattern, out)
    elif hasattr(ast, "MatchStar") and isinstance(pat, ast.MatchStar):
        if pat.name:
            out.add(pat.name)
    elif hasattr(ast, "MatchMapping") and isinstance(pat, ast.MatchMapping):
        if pat.rest:
            out.add(pat.rest)
        for p in pat.patterns:
            _extract_pattern_names(p, out)
    elif hasattr(ast, "MatchSequence") and isinstance(pat, ast.MatchSequence):
        for p in pat.patterns:
            _extract_pattern_names(p, out)
    elif hasattr(ast, "MatchClass") and isinstance(pat, ast.MatchClass):
        for p in pat.patterns:
            _extract_pattern_names(p, out)
        for p in pat.kwd_patterns:
            _extract_pattern_names(p, out)
    elif hasattr(ast, "MatchOr") and isinstance(pat, ast.MatchOr):
        for p in pat.patterns:
            _extract_pattern_names(p, out)


def _collect_scope_bindings(
    stmts: list[ast.stmt],
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None,
) -> set[str]:
    bound: set[str] = set()
    if fn_node is not None:
        fa = fn_node.args
        for a in (*fa.posonlyargs, *fa.args, *fa.kwonlyargs):
            bound.add(a.arg)
        if fa.vararg is not None:
            bound.add(fa.vararg.arg)
        if fa.kwarg is not None:
            bound.add(fa.kwarg.arg)
        for tp in getattr(fn_node, "type_params", ()) or ():
            if hasattr(tp, "name") and isinstance(tp.name, str):
                bound.add(tp.name)

    def _visit(node: ast.AST, in_comp: bool = False) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not in_comp:
                bound.add(node.name)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for ch in ast.iter_child_nodes(node):
                _visit(ch, in_comp=True)
            return
        if isinstance(node, ast.NamedExpr):
            if isinstance(node.target, ast.Name):
                bound.add(node.target.id)
            _visit(node.value, in_comp=in_comp)
            return
        if not in_comp:
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if alias.name != "*":
                        bound.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ExceptHandler):
                if node.name:
                    bound.add(node.name)
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                bound.update(node.names)
            elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):  # type: ignore[attr-defined]
                if isinstance(node.name, ast.Name):
                    bound.add(node.name.id)
            elif hasattr(ast, "match_case") and isinstance(node, ast.match_case):
                _extract_pattern_names(node.pattern, bound)
        for ch in ast.iter_child_nodes(node):
            _visit(ch, in_comp=in_comp)

    for s in stmts:
        _visit(s, in_comp=False)
    return bound


def _check_undefined_names(tree: ast.Module) -> list[str]:
    """<1ms zero-false-positive lexical undefined-name (`NameError`) detector inside functions."""
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names):
            return []
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"eval", "exec", "globals", "locals"}:
            return []

    future_annotations = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "__future__"
        and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    )
    module_bound = _collect_scope_bindings(tree.body)
    warnings: list[str] = []
    seen_undef: set[tuple[str, str]] = set()

    def _scan_function(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, enclosing_bound: set[str]) -> None:
        if len(warnings) >= 2:
            return
        local_bound = _collect_scope_bindings(fn_node.body, fn_node=fn_node)
        base_visible = _BUILTIN_NAMES | module_bound | enclosing_bound | local_bound

        def _check_node(node: ast.AST, visible: set[str] | frozenset[str]) -> None:
            if len(warnings) >= 2:
                return
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id not in visible and (fn_node.name, node.id) not in seen_undef:
                    seen_undef.add((fn_node.name, node.id))
                    if fn_node.name.startswith("test_"):
                        warnings.append(
                            f"[AST Bug Warning: undefined name '{node.id}' in '{fn_node.name}' (line {node.lineno}) "
                            f"— will raise NameError at runtime; import '{node.id}' at the top of the test file "
                            f"(e.g. 'from <module> import {node.id}') or define it inside '{fn_node.name}'!]"
                        )
                    else:
                        warnings.append(
                            f"[AST Warning: undefined name '{node.id}' in '{fn_node.name}' (line {node.lineno}) "
                            f"— will raise NameError at runtime; add '{node.id}' to '{fn_node.name}(...)' parameters or define it before use]"
                        )
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    _check_node(dec, visible)
                for d in node.args.defaults:
                    _check_node(d, visible)
                for kd in node.args.kw_defaults:
                    if kd is not None:
                        _check_node(kd, visible)
                _scan_function(node, set(enclosing_bound) | local_bound)
                return
            if isinstance(node, ast.ClassDef):
                for dec in node.decorator_list:
                    _check_node(dec, visible)
                for b in node.bases:
                    _check_node(b, visible)
                for kw in node.keywords:
                    _check_node(kw.value, visible)
                cls_tparams = {
                    tp.name
                    for tp in (getattr(node, "type_params", ()) or ())
                    if hasattr(tp, "name") and isinstance(tp.name, str)
                }
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _scan_function(sub, set(enclosing_bound) | local_bound | cls_tparams)
                return
            if isinstance(node, ast.Lambda):
                for d in node.args.defaults:
                    _check_node(d, visible)
                for kd in node.args.kw_defaults:
                    if kd is not None:
                        _check_node(kd, visible)
                lam_params: set[str] = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
                if node.args.vararg is not None:
                    lam_params.add(node.args.vararg.arg)
                if node.args.kwarg is not None:
                    lam_params.add(node.args.kwarg.arg)
                _check_node(node.body, set(visible) | lam_params)
                return
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                comp_bound: set[str] = set()
                for gen in node.generators:
                    _check_node(gen.iter, set(visible) | comp_bound)
                    _extract_target_names(gen.target, comp_bound)
                    for if_expr in gen.ifs:
                        _check_node(if_expr, set(visible) | comp_bound)
                comp_vis = set(visible) | comp_bound
                if isinstance(node, ast.DictComp):
                    _check_node(node.key, comp_vis)
                    _check_node(node.value, comp_vis)
                else:
                    _check_node(node.elt, comp_vis)
                return
            if isinstance(node, ast.AnnAssign):
                _check_node(node.target, visible)
                if not future_annotations:
                    _check_node(node.annotation, visible)
                if node.value is not None:
                    _check_node(node.value, visible)
                return
            if hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):  # type: ignore[attr-defined]
                return
            for ch in ast.iter_child_nodes(node):
                _check_node(ch, visible)

        for stmt in fn_node.body:
            _check_node(stmt, base_visible)
            if len(warnings) >= 2:
                break

    def _walk_top_defs(stmts: list[ast.stmt], enc: set[str]) -> None:
        for s in stmts:
            if len(warnings) >= 2:
                return
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _scan_function(s, enc)
            elif isinstance(s, ast.ClassDef):
                cls_tp = {
                    tp.name
                    for tp in (getattr(s, "type_params", ()) or ())
                    if hasattr(tp, "name") and isinstance(tp.name, str)
                }
                _walk_top_defs(s.body, enc | cls_tp)
            elif isinstance(s, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)):
                for ch_field in ("body", "orelse", "finalbody"):
                    sub_body = getattr(s, ch_field, None)
                    if isinstance(sub_body, list):
                        _walk_top_defs(sub_body, enc)
                for h in getattr(s, "handlers", ()) or ():
                    _walk_top_defs(h.body, enc)

    _walk_top_defs(tree.body, set())
    return warnings[:2]


_CLI_PARSE_TOKENS = frozenset({"argv", "argparse", "ArgumentParser", "OptionParser", "click", "typer", "getopt", "optparse", "fire"})
_DRY_GATE_TOKENS = ("dry", "write", "save", "no_write", "skip_write")
_DISK_WRITE_ATTRS = frozenset({"write_text", "write_bytes", "dump", "writerow", "writerows"})


def _is_dunder_main_if(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.If) or not isinstance(stmt.test, ast.Compare):
        return False
    ops = [stmt.test.left, *stmt.test.comparators]
    has_name = any(isinstance(o, ast.Name) and o.id == "__name__" for o in ops)
    has_main = any(isinstance(o, ast.Constant) and o.value == "__main__" for o in ops)
    return has_name and has_main and any(isinstance(op, ast.Eq) for op in stmt.test.ops)


def _is_disk_write_call(call: ast.Call) -> bool:
    if isinstance(call.func, ast.Attribute) and call.func.attr in _DISK_WRITE_ATTRS:
        return True
    if isinstance(call.func, ast.Name) and call.func.id == "open":
        mode_val = "r"
        if len(call.args) >= 2 and isinstance(call.args[1], ast.Constant) and isinstance(call.args[1].value, str):
            mode_val = call.args[1].value
        else:
            for kw in call.keywords:
                if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    mode_val = kw.value.value
        return any(ch in mode_val for ch in ("w", "a", "x"))
    if isinstance(call.func, ast.Attribute) and call.func.attr == "open":
        is_io_mod = isinstance(call.func.value, ast.Name) and call.func.value.id in ("io", "codecs")
        mode_idx = 1 if is_io_mod else 0
        mode_val = "r"
        if len(call.args) > mode_idx and isinstance(call.args[mode_idx], ast.Constant) and isinstance(call.args[mode_idx].value, str):
            mode_val = call.args[mode_idx].value
        else:
            for kw in call.keywords:
                if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    mode_val = kw.value.value
        return any(ch in mode_val for ch in ("w", "a", "x"))
    return False


def _expr_mentions_dry_gate(expr: ast.AST, active_names: set[str], blocked_params: set[str]) -> bool:
    for n in ast.walk(expr):
        if isinstance(n, ast.Name):
            if n.id in blocked_params and n.id not in active_names:
                continue
            low = n.id.lower()
            if n.id in active_names or any(tok in low for tok in _DRY_GATE_TOKENS):
                return True
        elif isinstance(n, ast.Attribute):
            low = n.attr.lower()
            if any(tok in low for tok in _DRY_GATE_TOKENS):
                return True
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            low = n.value.lower()
            if "dry-run" in low or "dry_run" in low:
                return True
    return False


def _block_always_exits(stmts: list[ast.stmt]) -> bool:
    if not stmts:
        return False
    last = stmts[-1]
    if isinstance(last, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
        return True
    if isinstance(last, ast.Expr) and isinstance(last.value, ast.Call):
        fn = last.value.func
        if isinstance(fn, ast.Name) and fn.id in {"exit", "quit"}:
            return True
        if isinstance(fn, ast.Attribute) and fn.attr == "exit":
            return True
    if isinstance(last, ast.If) and last.orelse:
        return _block_always_exits(last.body) and _block_always_exits(last.orelse)
    return False


def _module_mentions_dry_run(tree: ast.Module) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            low = n.value.lower()
            if "--dry-run" in low or "dry-run" in low or "dry_run" in low:
                return True
        elif isinstance(n, ast.Name) and "dry_run" in n.id.lower():
            return True
        elif isinstance(n, ast.Attribute) and "dry_run" in n.attr.lower():
            return True
        elif isinstance(n, ast.arg) and "dry_run" in n.arg.lower():
            return True
    return False


def _check_unwired_main_cli_flags(tree: ast.Module) -> list[str]:
    """Warn when `__main__` ignores boolean CLI flag defaults or leaves `--dry-run` disk writes ungated."""
    has_cli_parser = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] in _CLI_PARSE_TOKENS for a in n.names):
            has_cli_parser = True
            break
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] in _CLI_PARSE_TOKENS:
            has_cli_parser = True
            break
        if isinstance(n, ast.Attribute) and n.attr in _CLI_PARSE_TOKENS:
            has_cli_parser = True
            break
        if isinstance(n, ast.Name) and n.id in _CLI_PARSE_TOKENS:
            has_cli_parser = True
            break

    bool_param_funcs: dict[str, list[tuple[str, int]]] = {}
    top_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_funcs[stmt.name] = stmt
            pos_args = [*stmt.args.posonlyargs, *stmt.args.args]
            defaults = list(stmt.args.defaults)
            off = len(pos_args) - len(defaults)
            b_params: list[tuple[str, int]] = []
            for idx_d, d in enumerate(defaults):
                if isinstance(d, ast.Constant) and isinstance(d.value, bool):
                    p_idx = off + idx_d
                    b_params.append((pos_args[p_idx].arg, p_idx))
            for ka, kd in zip(stmt.args.kwonlyargs, stmt.args.kw_defaults):
                if kd is not None and isinstance(kd, ast.Constant) and isinstance(kd.value, bool):
                    b_params.append((ka.arg, -1))
            if b_params:
                bool_param_funcs[stmt.name] = b_params

    main_ifs = [s for s in tree.body if _is_dunder_main_if(s)]
    if not main_ifs:
        return []

    # 1. No CLI parser anywhere in module while `__main__` calls a boolean-default function without passing flag
    if not has_cli_parser and bool_param_funcs:
        calls_to_check: list[ast.Call] = []
        for m_if in main_ifs:
            for n in ast.walk(m_if):
                if isinstance(n, ast.Call):
                    calls_to_check.append(n)
                    if isinstance(n.func, ast.Name) and n.func.id in top_funcs and n.func.id not in bool_param_funcs:
                        for sub_n in ast.walk(top_funcs[n.func.id]):
                            if isinstance(sub_n, ast.Call):
                                calls_to_check.append(sub_n)

        for call in calls_to_check:
            if not isinstance(call.func, ast.Name) or call.func.id not in bool_param_funcs:
                continue
            fn_name = call.func.id
            has_var_pos = any(isinstance(a, ast.Starred) for a in call.args)
            has_var_kw = any(kw.arg is None for kw in call.keywords)
            if has_var_pos or has_var_kw:
                continue
            for param_name, pos_idx in bool_param_funcs[fn_name]:
                passed_kw = any(kw.arg == param_name for kw in call.keywords)
                passed_pos = pos_idx >= 0 and len(call.args) > pos_idx
                if not passed_kw and not passed_pos:
                    flag_cli = f"--{param_name.replace('_', '-')}"
                    return [
                        f"[AST Bug Warning: 'if __name__ == \"__main__\":' calls '{fn_name}()' without parsing sys.argv or argparse—"
                        f"CLI flags (e.g. '{flag_cli}') passed on the command line will be ignored! "
                        f"Parse sys.argv / argparse in '__main__' and pass '{param_name}=...' into '{fn_name}(...)']"
                    ]

    # 2. Module defines/parses `--dry-run` / `dry_run`, but `__main__` executes an ungated disk write
    if _module_mentions_dry_run(tree):
        visited_scopes: set[tuple[str, frozenset[str]]] = set()

        def _find_ungated_write_in_stmts(
            stmts: list[ast.stmt],
            scope_name: str,
            active_gates: set[str],
            unpassed_params: set[str],
            depth: int,
        ) -> str | None:
            if depth > 4:
                return None
            local_gates = set(active_gates)
            local_unpassed = set(unpassed_params)
            guarded_here = False

            def _scan_expr(expr: ast.AST, expr_guarded: bool) -> str | None:
                if expr_guarded:
                    return None
                if isinstance(expr, ast.IfExp):
                    g = _expr_mentions_dry_gate(expr.test, local_gates, local_unpassed)
                    r1 = _scan_expr(expr.test, False)
                    if r1:
                        return r1
                    r2 = _scan_expr(expr.body, g)
                    if r2:
                        return r2
                    return _scan_expr(expr.orelse, g)
                if isinstance(expr, ast.BoolOp):
                    g_acc = False
                    for v in expr.values:
                        r_v = _scan_expr(v, g_acc)
                        if r_v:
                            return r_v
                        if _expr_mentions_dry_gate(v, local_gates, local_unpassed):
                            g_acc = True
                    return None
                if isinstance(expr, ast.Call):
                    if _is_disk_write_call(expr):
                        return scope_name
                    if isinstance(expr.func, ast.Name) and expr.func.id in top_funcs:
                        callee = top_funcs[expr.func.id]
                        pos_params = [a.arg for a in [*callee.args.posonlyargs, *callee.args.args]]
                        all_callee_params = {
                            *pos_params,
                            *(a.arg for a in callee.args.kwonlyargs),
                        }
                        callee_gates: set[str] = set()
                        has_star = any(isinstance(a, ast.Starred) for a in expr.args) or any(
                            kw.arg is None for kw in expr.keywords
                        )
                        if has_star:
                            callee_gates.update(
                                p for p in all_callee_params if any(t in p.lower() for t in _DRY_GATE_TOKENS)
                            )
                        for idx_a, a_val in enumerate(expr.args):
                            if idx_a < len(pos_params):
                                p_nm = pos_params[idx_a]
                                is_parsed_ns = (
                                    isinstance(a_val, ast.Name) and a_val.id in local_gates
                                ) or _expr_mentions_dry_gate(a_val, local_gates, local_unpassed)
                                if is_parsed_ns:
                                    callee_gates.add(p_nm)
                        for kw in expr.keywords:
                            if kw.arg and _expr_mentions_dry_gate(kw.value, local_gates, local_unpassed):
                                callee_gates.add(kw.arg)
                        callee_unpassed = all_callee_params - callee_gates
                        sig = (callee.name, frozenset(callee_gates))
                        if sig not in visited_scopes:
                            visited_scopes.add(sig)
                            hit = _find_ungated_write_in_stmts(
                                callee.body,
                                callee.name,
                                callee_gates,
                                callee_unpassed,
                                depth + 1,
                            )
                            if hit:
                                return hit
                for child in ast.iter_child_nodes(expr):
                    r_c = _scan_expr(child, False)
                    if r_c:
                        return r_c
                return None

            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(st, ast.If):
                    cond_g = _expr_mentions_dry_gate(st.test, local_gates, local_unpassed)
                    r_t = _scan_expr(st.test, guarded_here)
                    if r_t:
                        return r_t
                    if not (guarded_here or cond_g):
                        r_b = _find_ungated_write_in_stmts(
                            st.body, scope_name, local_gates, local_unpassed, depth
                        )
                        if r_b:
                            return r_b
                        r_o = _find_ungated_write_in_stmts(
                            st.orelse, scope_name, local_gates, local_unpassed, depth
                        )
                        if r_o:
                            return r_o
                    if cond_g and (_block_always_exits(st.body) or _block_always_exits(st.orelse)):
                        guarded_here = True
                    continue

                if isinstance(st, (ast.Assign, ast.AnnAssign)):
                    val = st.value
                    if val is not None:
                        r_v = _scan_expr(val, guarded_here)
                        if r_v:
                            return r_v
                        is_parse_args = (
                            isinstance(val, ast.Call)
                            and isinstance(val.func, ast.Attribute)
                            and val.func.attr in {"parse_args", "parse_known_args"}
                        )
                        if is_parse_args or _expr_mentions_dry_gate(val, local_gates, local_unpassed):
                            targs = st.targets if isinstance(st, ast.Assign) else [st.target]
                            for t in targs:
                                if isinstance(t, ast.Name):
                                    local_gates.add(t.id)
                                    local_unpassed.discard(t.id)
                    continue

                if isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        r_i = _scan_expr(item.context_expr, guarded_here)
                        if r_i:
                            return r_i
                    r_wb = _find_ungated_write_in_stmts(
                        st.body, scope_name, local_gates, local_unpassed, depth
                    ) if not guarded_here else None
                    if r_wb:
                        return r_wb
                    continue

                if isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                    hdr_expr = st.iter if isinstance(st, (ast.For, ast.AsyncFor)) else st.test
                    r_h = _scan_expr(hdr_expr, guarded_here)
                    if r_h:
                        return r_h
                    if not guarded_here:
                        for sub_attr in ("body", "orelse"):
                            r_sb = _find_ungated_write_in_stmts(
                                getattr(st, sub_attr, []), scope_name, local_gates, local_unpassed, depth
                            )
                            if r_sb:
                                return r_sb
                    continue

                if isinstance(st, ast.Try):
                    if not guarded_here:
                        for sub_attr in ("body", "orelse", "finalbody"):
                            r_tb = _find_ungated_write_in_stmts(
                                getattr(st, sub_attr, []), scope_name, local_gates, local_unpassed, depth
                            )
                            if r_tb:
                                return r_tb
                        for h in st.handlers:
                            r_hb = _find_ungated_write_in_stmts(
                                h.body, scope_name, local_gates, local_unpassed, depth
                            )
                            if r_hb:
                                return r_hb
                    continue

                for child in ast.iter_child_nodes(st):
                    r_ch = _scan_expr(child, guarded_here)
                    if r_ch:
                        return r_ch
            return None

        for m_if in main_ifs:
            ungated_where = _find_ungated_write_in_stmts(m_if.body, "__main__", set(), set(), 0)
            if ungated_where:
                where_desc = f"function '{ungated_where}()'" if ungated_where != "__main__" else "'__main__'"
                return [
                    f"[AST Bug Warning: module defines '--dry-run', but {where_desc} executes an unconditional disk write "
                    f"not gated by `dry_run`! Pass `dry_run` from '__main__' and wrap file writes in `if not dry_run:` "
                    f"so `--dry-run` prints output without creating or modifying output files]"
                ]
    return []


def _check_unreachable_code(tree: ast.Module) -> str | None:
    """Detect unreachable dead statements immediately after return/continue/break/raise."""
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        for attr in ("body", "orelse", "finalbody"):
            stmts = getattr(node, attr, None)
            if not isinstance(stmts, list):
                continue
            for idx in range(len(stmts) - 1):
                cur = stmts[idx]
                if isinstance(cur, (ast.Return, ast.Continue, ast.Break, ast.Raise)):
                    nxt = stmts[idx + 1]
                    kind = type(cur).__name__.lower()
                    hits.append(
                        (
                            nxt.lineno,
                            f"[AST Warning: unreachable dead code at line {nxt.lineno} immediately after {kind}—"
                            f"check for leftover lines from a partial edit]",
                        )
                    )
                    break
    if not hits:
        return None
    hits.sort(key=lambda item: item[0])
    return hits[0][1]


def _find_unused_computed_locals(tree: ast.Module) -> list[tuple[str, str, int]]:
    """Return `(fn_name, var_name, lineno)` for single-name locals assigned from subscript/call/expr and never read."""
    hits: list[tuple[str, str, int]] = []

    def _inspect_fn(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if fn_node.name.startswith("test_"):
            return
        loaded_ids: set[str] = set()
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in {"locals", "eval", "exec"}:
                return
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                loaded_ids.add(sub.id)
            elif isinstance(sub, (ast.Global, ast.Nonlocal)):
                loaded_ids.update(sub.names)

        def _walk_stmts(stmts: list[ast.stmt]) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                var_name: str | None = None
                val_node: ast.expr | None = None
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    var_name = st.targets[0].id
                    val_node = st.value
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    var_name = st.target.id
                    val_node = st.value

                if (
                    var_name
                    and not var_name.startswith("_")
                    and isinstance(val_node, (ast.Subscript, ast.Call, ast.Attribute, ast.BinOp, ast.IfExp))
                    and var_name not in loaded_ids
                ):
                    hits.append((fn_node.name, var_name, st.lineno))

                for attr in ("body", "orelse", "finalbody"):
                    sub_b = getattr(st, attr, None)
                    if isinstance(sub_b, list):
                        _walk_stmts(sub_b)
                for h in getattr(st, "handlers", ()) or ():
                    _walk_stmts(h.body)
                for c in getattr(st, "cases", ()) or ():
                    _walk_stmts(c.body)

        _walk_stmts(fn_node.body)

    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _inspect_fn(n)
    return hits


def _check_unused_computed_locals(
    tree: ast.Module,
    ignore_pairs: set[tuple[str, str]] | None = None,
) -> list[str]:
    """Detect newly introduced unused computed local variables (skipping pre-existing seed variables)."""
    ignored = ignore_pairs or set()
    primary_id_vars = {"id", "rid", "row_id", "record_id"}
    for fn_name, var_name, lineno in _find_unused_computed_locals(tree):
        if (fn_name, var_name) in ignored:
            continue
        if var_name.lower() in primary_id_vars:
            return [
                f"[AST Bug Warning: local variable '{var_name}' (primary ID) assigned at line {lineno} in '{fn_name}' "
                f"is never used or validated—empty/blank ID rows (e.g. '' or ',10') will be counted as valid! "
                f"Add 'if not {var_name} or not str({var_name}).strip():' rejection logic.]"
            ]
        return [
            f"[AST Warning: local variable '{var_name}' assigned at line {lineno} in '{fn_name}' "
            f"is never used or validated—did you forget to validate '{var_name}' (e.g. empty/missing check)?]"
        ]
    return []


def _is_csv_writer_call(call: ast.Call) -> bool:
    fn = call.func
    if isinstance(fn, ast.Attribute) and fn.attr in {"writer", "DictWriter"}:
        return True
    if isinstance(fn, ast.Name) and fn.id in {"writer", "DictWriter"}:
        return True
    return False


def _is_open_call(expr: ast.expr) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    if isinstance(expr.func, ast.Name) and expr.func.id == "open":
        return True
    if isinstance(expr.func, ast.Attribute) and expr.func.attr == "open":
        return True
    return False


def _is_csv_write_call(call: ast.Call) -> bool:
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr in {"writerow", "writeheader", "writerows", "write"}
    )


def _node_has_csv_write_call(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _is_csv_write_call(sub):
            return True
    return False


def _node_has_writerow_call(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "writerow":
            return True
    return False


def _fn_opens_append_mode(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Call) and _is_open_call(sub):
            is_io_mod = (
                isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id in ("io", "codecs")
            )
            mode_idx = 0 if (isinstance(sub.func, ast.Attribute) and not is_io_mod) else 1
            mode_val = "r"
            if (
                len(sub.args) > mode_idx
                and isinstance(sub.args[mode_idx], ast.Constant)
                and isinstance(sub.args[mode_idx].value, str)
            ):
                mode_val = sub.args[mode_idx].value
            else:
                for kw in sub.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        mode_val = kw.value.value
            if "a" in mode_val:
                return True
    return False


def _check_csv_writer_pitfalls(tree: ast.Module) -> list[str]:
    """Catch unmanaged csv.writer(open(...)) / module-level writers and forgotten CSV header rows."""
    warnings: list[str] = []
    unmanaged_msg = (
        "[AST Bug Warning: csv.writer/open() is called outside a "
        "'with open(out_path, \"w\", newline=\"\", encoding=\"utf-8\") as f:' block inside the function—"
        "open the target path parameter inside a 'with' context manager so the file flushes cleanly "
        "and respects 'out_path'!]"
    )

    # 1a. Direct csv.writer(open(...)) or csv.DictWriter(open(...)) anywhere
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and _is_csv_writer_call(n) and n.args and _is_open_call(n.args[0]):
            warnings.append(unmanaged_msg)
            break

    # 1b. Module-level csv.writer(...) / csv.DictWriter(...) outside functions and __main__
    if not warnings:
        def _scan_module_level(stmts: list[ast.stmt]) -> bool:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.With, ast.AsyncWith)):
                    continue
                if _is_dunder_main_if(st):
                    continue
                for sub in ast.walk(st):
                    if isinstance(sub, ast.Call) and _is_csv_writer_call(sub):
                        return True
            return False

        if _scan_module_level(tree.body):
            warnings.append(unmanaged_msg)

    # 2. Forgotten CSV header row before a `for` loop calling .writerow(...)
    def _inspect_fn_header(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        if _fn_opens_append_mode(fn_node):
            return False

        loaded_ids: set[str] = set()
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                loaded_ids.add(sub.id)

        def _walk_stmts(
            stmts: list[ast.stmt],
            pre_has_write: bool,
            pre_has_unused_seq: bool,
        ) -> tuple[bool, bool, bool]:
            """Return (found_bug, saw_write, saw_unused_seq)."""
            saw_write = pre_has_write
            saw_unused = pre_has_unused_seq
            for idx, st in enumerate(stmts):
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(st, (ast.For, ast.AsyncFor)):
                    if any(_node_has_writerow_call(b) for b in st.body):
                        post_has_summary = any(
                            _node_has_writerow_call(later) for later in stmts[idx + 1 :]
                        )
                        if not saw_write and (saw_unused or post_has_summary):
                            return (True, saw_write, saw_unused)
                    if _node_has_csv_write_call(st):
                        saw_write = True
                    continue

                if isinstance(st, (ast.Assign, ast.AnnAssign)):
                    val = st.value
                    var_name: str | None = None
                    if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        var_name = st.targets[0].id
                    elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and val is not None:
                        var_name = st.target.id
                    if (
                        var_name
                        and not var_name.startswith("_")
                        and var_name not in loaded_ids
                        and isinstance(val, (ast.List, ast.Tuple, ast.Constant))
                        and (not isinstance(val, ast.Constant) or isinstance(val.value, str))
                    ):
                        saw_unused = True
                    if _node_has_csv_write_call(st):
                        saw_write = True
                    continue

                if isinstance(st, (ast.With, ast.AsyncWith, ast.If, ast.Try)):
                    if isinstance(st, ast.Try):
                        sub_lists = [st.body, *(h.body for h in st.handlers), st.orelse, st.finalbody]
                    elif isinstance(st, ast.If):
                        sub_lists = [st.body, st.orelse]
                    else:
                        sub_lists = [st.body]
                    for sl in sub_lists:
                        found, sub_w, sub_u = _walk_stmts(sl, saw_write, saw_unused)
                        if found:
                            return (True, True, True)
                        saw_write = saw_write or sub_w
                        saw_unused = saw_unused or sub_u
                    continue

                if _node_has_csv_write_call(st):
                    saw_write = True
            return (False, saw_write, saw_unused)

        found_bug, _, _ = _walk_stmts(fn_node.body, False, False)
        return found_bug

    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and _inspect_fn_header(n):
            warnings.append(
                "[AST Bug Warning: CSV export writes rows in a 'for' loop without writing the header row first—"
                "call writer.writerow([...header columns...]) (or writer.writeheader()) inside "
                "'with open(out_path, ...)' BEFORE the 'for' loop!]"
            )
            break

    # 3. 1D string / mixed 1D-2D row list passed to writerow() / writerows()
    split_str_msg = (
        "[AST Bug Warning: CSV row list mixes flat header strings (e.g. lines = ['id', 'name', 'city']) "
        "or appends a string/f-string (e.g. lines.append(f'TOTAL,...')) into a 2D row list passed to "
        "writerow()/writerows()—csv.writer iterates strings character-by-character ('i,d', 'T,O,T,A,L')! "
        "Call writer.writerow(['id', 'name', 'city']) directly, or append/initialize 2D row lists "
        "[['TOTAL', '', total]].]"
    )
    found_split_str = False
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute) or not n.args:
            continue
        arg0 = n.args[0]
        if n.func.attr == "writerow":
            if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                found_split_str = True
                break
            if isinstance(arg0, ast.JoinedStr):
                found_split_str = True
                break
            if isinstance(arg0, ast.Call) and isinstance(arg0.func, ast.Attribute) and arg0.func.attr == "join":
                found_split_str = True
                break
        elif n.func.attr == "writerows":
            if (
                isinstance(arg0, (ast.List, ast.Tuple))
                and len(arg0.elts) > 0
                and all(isinstance(e, ast.Constant) and not isinstance(e.value, (bytes, bytearray)) for e in arg0.elts)
            ):
                found_split_str = True
                break
            if isinstance(arg0, ast.BinOp) and isinstance(arg0.op, ast.Add):
                def _flatten_add(expr: ast.expr) -> list[ast.expr]:
                    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
                        return _flatten_add(expr.left) + _flatten_add(expr.right)
                    return [expr]
                parts = _flatten_add(arg0)
                has_2d = any(
                    isinstance(pt, (ast.List, ast.Tuple))
                    and any(isinstance(el, (ast.List, ast.Tuple)) for el in pt.elts)
                    for pt in parts
                )
                has_1d_str = any(
                    isinstance(pt, (ast.List, ast.Tuple))
                    and len(pt.elts) > 0
                    and all(isinstance(el, ast.Constant) and isinstance(el.value, str) for el in pt.elts)
                    for pt in parts
                ) or any(
                    isinstance(pt, (ast.JoinedStr,))
                    or (isinstance(pt, ast.Constant) and isinstance(pt.value, str))
                    for pt in parts
                )
                if has_2d and has_1d_str:
                    found_split_str = True
                    break

    if not found_split_str:
        scopes: list[list[ast.stmt]] = [tree.body]
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scopes.append(n.body)
        for scope_stmts in scopes:
            flat_str_vars: set[str] = set()
            row_list_vars: set[str] = set()
            for st in scope_stmts:
                if (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                    and isinstance(st.value, ast.List)
                    and len(st.value.elts) >= 2
                    and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in st.value.elts)
                ):
                    flat_str_vars.add(st.targets[0].id)
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                for sub in ast.walk(st):
                    if not isinstance(sub, ast.Call) or not isinstance(sub.func, ast.Attribute):
                        continue
                    if (
                        sub.func.attr == "append"
                        and isinstance(sub.func.value, ast.Name)
                        and sub.args
                        and isinstance(sub.args[0], (ast.List, ast.Tuple))
                    ):
                        row_list_vars.add(sub.func.value.id)
                    elif sub.func.attr == "writerows" and sub.args:
                        for sub_n in ast.walk(sub.args[0]):
                            if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Load):
                                row_list_vars.add(sub_n.id)
            if not flat_str_vars and not row_list_vars:
                continue
            for st in scope_stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                for sub in ast.walk(st):
                    if not isinstance(sub, ast.Call) or not isinstance(sub.func, ast.Attribute):
                        continue
                    if (
                        sub.func.attr == "append"
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id in row_list_vars
                        and sub.args
                    ):
                        ap0 = sub.args[0]
                        if (
                            (isinstance(ap0, ast.Constant) and isinstance(ap0.value, str))
                            or isinstance(ap0, ast.JoinedStr)
                            or (
                                isinstance(ap0, ast.Call)
                                and isinstance(ap0.func, ast.Attribute)
                                and ap0.func.attr in {"join", "format"}
                            )
                        ):
                            found_split_str = True
                            break
                    if (
                        sub.func.attr == "append"
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id in flat_str_vars
                        and sub.args
                        and isinstance(sub.args[0], (ast.List, ast.Tuple))
                    ):
                        found_split_str = True
                        break
                    if (
                        sub.func.attr == "writerows"
                        and sub.args
                        and isinstance(sub.args[0], ast.Name)
                        and sub.args[0].id in flat_str_vars
                    ):
                        found_split_str = True
                        break
                    if sub.func.attr == "writerow" and sub.args:
                        a0 = sub.args[0]
                        if (
                            isinstance(a0, ast.Call)
                            and isinstance(a0.func, ast.Attribute)
                            and a0.func.attr == "pop"
                            and isinstance(a0.func.value, ast.Name)
                            and a0.func.value.id in flat_str_vars
                        ):
                            found_split_str = True
                            break
                        if (
                            isinstance(a0, ast.Subscript)
                            and isinstance(a0.value, ast.Name)
                            and a0.value.id in flat_str_vars
                            and not isinstance(a0.slice, ast.Slice)
                        ):
                            found_split_str = True
                            break
                if found_split_str:
                    break
            if found_split_str:
                break

    if found_split_str:
        warnings.append(split_str_msg)

    return warnings


def _check_skip_branch_accumulator_mutation(tree: ast.Module) -> list[str]:
    """Catch `if` skip/reject branches that increment a skip counter while also mutating an accumulator."""
    skip_tokens = ("skipped", "rejected", "ignored", "excluded")
    count_exempt_tokens = ("total_rows", "seen", "processed", "read", "count")

    def _direct_aug_targets(stmts: list[ast.stmt]) -> tuple[set[str], set[str]]:
        adds: set[str] = set()
        subs: set[str] = set()
        for st in stmts:
            if isinstance(st, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                if isinstance(st.op, ast.Add):
                    adds.add(st.target.id)
                elif isinstance(st.op, ast.Sub):
                    subs.add(st.target.id)
        return adds, subs

    for n in ast.walk(tree):
        if not isinstance(n, ast.If) or not n.body or not n.orelse:
            continue
        if len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If):
            continue
        b_adds, b_subs = _direct_aug_targets(n.body)
        e_adds, _ = _direct_aug_targets(n.orelse)
        if not b_adds or not e_adds:
            continue
        skip_vars = [v for v in sorted(b_adds) if any(tok in v.lower() for tok in skip_tokens)]
        if not skip_vars:
            continue
        skip_var = skip_vars[0]
        b_muts = b_adds | b_subs
        for acc_var in sorted(b_muts & e_adds):
            if acc_var == skip_var:
                continue
            acc_low = acc_var.lower()
            if any(tok in acc_low for tok in count_exempt_tokens):
                continue
            return [
                f"[AST Bug Warning: skip/reject branch at line {n.lineno} increments '{skip_var}' "
                f"while ALSO modifying '{acc_var}'—skipped/rejected records must be excluded from "
                f"'{acc_var}' (0 contribution, neither added nor subtracted)!]"
            ]
    return []


def _is_empty_collection_expr(expr: ast.expr | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, ast.List) and len(expr.elts) == 0:
        return True
    if isinstance(expr, ast.Dict) and len(expr.keys) == 0:
        return True
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id in {"set", "dict", "list"}
        and len(expr.args) == 0
        and len(expr.keywords) == 0
    ):
        return True
    return False


def _expr_checks_membership(expr: ast.AST, var_name: str) -> bool:
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Compare):
            for op, comp in zip(sub.ops, sub.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(comp, ast.Name) and comp.id == var_name:
                    return True
    return False


def _stmt_mutates_collection(stmt: ast.AST, var_name: str) -> bool:
    for sub in ast.walk(stmt):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr in {"add", "update", "append", "extend", "setdefault"}
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == var_name
        ):
            return True
    return False


def _check_loop_bugs(tree: ast.Module) -> list[str]:
    """Catch empty collection reset inside a loop before membership check and unconditional return inside a loop."""
    warnings: list[str] = []

    def _flatten_loop_stmts(stmts: list[ast.stmt]) -> list[ast.stmt]:
        flat: list[ast.stmt] = []
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.For, ast.AsyncFor, ast.While)):
                continue
            flat.append(st)
            if isinstance(st, ast.Try):
                flat.extend(_flatten_loop_stmts(st.body))
                for h in st.handlers:
                    flat.extend(_flatten_loop_stmts(h.body))
                flat.extend(_flatten_loop_stmts(st.orelse))
                flat.extend(_flatten_loop_stmts(st.finalbody))
            elif isinstance(st, ast.If):
                flat.extend(_flatten_loop_stmts(st.body))
                flat.extend(_flatten_loop_stmts(st.orelse))
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                flat.extend(_flatten_loop_stmts(st.body))
        return flat

    def _body_has_loop_progress(stmts: list[ast.stmt]) -> bool:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, (ast.Continue, ast.AugAssign)):
                return True
            if isinstance(st, ast.Call) and isinstance(st.func, ast.Attribute) and st.func.attr in {"add", "append"}:
                return True
            for attr in ("body", "orelse", "finalbody"):
                sub_b = getattr(st, attr, None)
                if isinstance(sub_b, list) and _body_has_loop_progress(sub_b):
                    return True
            for h in getattr(st, "handlers", ()) or ():
                if _body_has_loop_progress(h.body):
                    return True
            for ch in ast.iter_child_nodes(st):
                if isinstance(ch, ast.expr):
                    for sub_e in ast.walk(ch):
                        if (
                            isinstance(sub_e, ast.Call)
                            and isinstance(sub_e.func, ast.Attribute)
                            and sub_e.func.attr in {"add", "append"}
                        ):
                            return True
        return False

    found_reset = False
    found_ret = False
    for node in ast.walk(tree):
        if not isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            continue

        # Bug A: Empty collection reset inside loop right before `in var` / `not in var`
        if not found_reset:
            flat_stmts = _flatten_loop_stmts(node.body)
            reset_vars: dict[str, int] = {}
            mutated_after_reset: set[str] = set()
            for st in flat_stmts:
                if isinstance(st, (ast.Assign, ast.AnnAssign)):
                    val = st.value
                    var_name: str | None = None
                    if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        var_name = st.targets[0].id
                    elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                        var_name = st.target.id
                    if var_name and _is_empty_collection_expr(val):
                        reset_vars[var_name] = st.lineno
                        mutated_after_reset.discard(var_name)
                        continue
                for v_nm, assign_ln in list(reset_vars.items()):
                    if v_nm in mutated_after_reset:
                        continue
                    test_target: ast.AST = st.test if isinstance(st, ast.If) else st
                    if _expr_checks_membership(test_target, v_nm):
                        warnings.append(
                            f"[AST Bug Warning: '{v_nm}' is reset to an empty collection at line {assign_ln} "
                            f"INSIDE the loop right before checking 'in {v_nm}' (so duplicates are never detected)—"
                            f"initialize '{v_nm} = set()' BEFORE the loop!]"
                        )
                        found_reset = True
                        break
                    if _stmt_mutates_collection(st, v_nm):
                        mutated_after_reset.add(v_nm)
                if found_reset:
                    break

        # Bug B: Unconditional `return` indented at the end of a multi-statement loop body
        if not found_ret and len(node.body) >= 2 and isinstance(node.body[-1], ast.Return):
            if _body_has_loop_progress(node.body[:-1]):
                warnings.append(
                    f"[AST Bug Warning: unconditional 'return' at line {node.body[-1].lineno} is indented "
                    f"INSIDE the loop body (exiting after 1 iteration instead of processing all rows)—"
                    f"dedent 'return' outside the loop!]"
                )
                found_ret = True

        if found_reset and found_ret:
            break

    return warnings


def _check_subprocess_relative_py_with_cwd(tree: ast.Module) -> list[str]:
    """Catch subprocess calls passing a relative `.py` script path alongside a custom `cwd=`."""
    imported_subproc_run = False
    written_py_basenames: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "subprocess":
            if any((a.asname or a.name) == "run" for a in n.names):
                imported_subproc_run = True
        elif isinstance(n, ast.Call):
            is_write_or_copy = (
                isinstance(n.func, ast.Attribute)
                and n.func.attr in {"write_text", "write_bytes", "copy", "copy2", "copyfile"}
            ) or (isinstance(n.func, ast.Name) and n.func.id == "open")
            if is_write_or_copy:
                for sub_c in ast.walk(n):
                    if isinstance(sub_c, ast.Constant) and isinstance(sub_c.value, str):
                        sv = sub_c.value.strip()
                        if sv.lower().endswith(".py"):
                            written_py_basenames.add(Path(sv).name.lower())

    subproc_methods = {"run", "Popen", "call", "check_call", "check_output"}
    subproc_bare_fns = {"Popen", "check_call", "check_output"} | ({"run"} if imported_subproc_run else set())

    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or not n.args:
            continue
        is_subproc_call = False
        if (
            isinstance(n.func, ast.Attribute)
            and n.func.attr in subproc_methods
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "subprocess"
        ):
            is_subproc_call = True
        elif isinstance(n.func, ast.Name) and n.func.id in subproc_bare_fns:
            is_subproc_call = True
        if not is_subproc_call:
            continue

        has_custom_cwd = any(
            kw.arg == "cwd" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
            for kw in n.keywords
        )
        if not has_custom_cwd:
            continue

        cmd_arg = n.args[0]
        cand_strs: list[str] = []
        if isinstance(cmd_arg, (ast.List, ast.Tuple)):
            prev_flag = ""
            for elt in cmd_arg.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    val = elt.value.strip()
                    if prev_flag not in ("-c", "-m"):
                        cand_strs.append(val)
                    prev_flag = val
                else:
                    prev_flag = ""
        elif isinstance(cmd_arg, ast.Constant) and isinstance(cmd_arg.value, str):
            toks = cmd_arg.value.strip().split()
            prev_flag = ""
            for t in toks:
                clean_t = t.strip("\"'")
                if prev_flag not in ("-c", "-m"):
                    cand_strs.append(clean_t)
                prev_flag = clean_t

        for s in cand_strs:
            if not s.lower().endswith(".py"):
                continue
            if s.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", s):
                continue
            base_name = Path(s).name
            if not s.startswith(("..", "./", ".\\")) and base_name.lower() in written_py_basenames:
                continue
            return [
                f"[AST Bug Warning: subprocess call uses relative script path '{s}' with custom 'cwd=...'—"
                f"TemporaryDirectory() lives in the OS temp folder outside the workspace, so resolve the script path "
                f"via str(Path(__file__).resolve().parent / '{base_name}') before running!]"
            ]
    return []


def _check_contradictory_nested_if(tree: ast.Module) -> list[str]:
    """Catch contradictory nested `if x == C:` / `if x != C:` leftover from partial edits."""
    for outer in ast.walk(tree):
        if not isinstance(outer, ast.If) or not isinstance(outer.test, ast.Compare):
            continue
        ot = outer.test
        if len(ot.ops) != 1 or not isinstance(ot.ops[0], (ast.Eq, ast.NotEq)):
            continue
        if not isinstance(ot.left, ast.Name) or not isinstance(ot.comparators[0], ast.Constant):
            continue
        var_name = ot.left.id
        const_val = ot.comparators[0].value
        const_type = type(const_val)
        outer_is_eq = isinstance(ot.ops[0], ast.Eq)
        for st in outer.body:
            if isinstance(st, ast.If) and isinstance(st.test, ast.Compare):
                it = st.test
                if (
                    len(it.ops) == 1
                    and isinstance(it.ops[0], (ast.Eq, ast.NotEq))
                    and isinstance(it.left, ast.Name)
                    and it.left.id == var_name
                    and isinstance(it.comparators[0], ast.Constant)
                    and type(it.comparators[0].value) is const_type
                    and it.comparators[0].value == const_val
                    and isinstance(it.ops[0], ast.Eq) != outer_is_eq
                ):
                    return [
                        f"[AST Bug Warning: contradictory nested 'if' at line {st.lineno} inside line {outer.lineno} "
                        f"can never execute (leftover from a partial edit)—replace the entire outer 'if/else' block cleanly!]"
                    ]
            # Stop scanning if `var_name` is reassigned/mutated inside outer.body
            mutated = False
            for sub in ast.walk(st):
                if isinstance(sub, ast.Name) and sub.id == var_name and isinstance(sub.ctx, (ast.Store, ast.Del)):
                    mutated = True
                    break
            if mutated:
                break
    return []


def _check_unittest_cli_mock_pitfalls(tree: ast.Module, ws_resolved: Path) -> list[str]:
    """Catch `__main__` imports/lookups and patching missing builtins on local modules in `test_*.py`."""
    msg = (
        "[AST Bug Warning: under unittest, '__main__' is the unittest runner module (not your script) "
        "and builtins like 'exit'/'print'/'open' are not attributes of the target module—do NOT import "
        "'__main__' or @patch('<module>.exit'); test CLI flags like '--dry-run' directly via "
        "subprocess.run([sys.executable, str(Path(__file__).resolve().parent / '<script>.py'), '--dry-run'], "
        "cwd=tmpdir, capture_output=True, text=True)!]"
    )
    flagged_builtins = {"exit", "quit", "print", "open", "input"}
    for n in ast.walk(tree):
        # Sub-check A: __main__ import/lookup
        if isinstance(n, ast.Import) and any(a.name == "__main__" for a in n.names):
            return [msg]
        if isinstance(n, ast.ImportFrom) and n.module == "__main__":
            return [msg]
        if (
            isinstance(n, ast.Call)
            and n.args
            and isinstance(n.args[0], ast.Constant)
            and n.args[0].value == "__main__"
        ):
            if isinstance(n.func, ast.Name) and n.func.id in {"__import__", "import_module"}:
                return [msg]
            if isinstance(n.func, ast.Attribute) and n.func.attr == "import_module":
                return [msg]
        if (
            isinstance(n, ast.Subscript)
            and isinstance(n.slice, ast.Constant)
            and n.slice.value == "__main__"
            and isinstance(n.value, ast.Attribute)
            and n.value.attr == "modules"
        ):
            return [msg]

        # Sub-check B: patch('<local_mod>.<builtin>') where <local_mod>.py lacks that attribute
        if isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
            is_patch = (isinstance(n.func, ast.Name) and n.func.id == "patch") or (
                isinstance(n.func, ast.Attribute) and n.func.attr == "patch"
            )
            if is_patch:
                targ = n.args[0].value.strip()
                parts = targ.split(".")
                if len(parts) == 2 and parts[0] != "builtins" and parts[1] in flagged_builtins:
                    mod_name, attr_name = parts
                    mod_file = ws_resolved / f"{mod_name}.py"
                    if mod_file.is_file():
                        defined = _collect_defined_names(mod_file)
                        if attr_name not in defined:
                            try:
                                mod_tree = ast.parse(mod_file.read_text(encoding="utf-8", errors="ignore"))
                                imported_names: set[str] = set()
                                for mn in ast.walk(mod_tree):
                                    if isinstance(mn, ast.Import):
                                        imported_names.update((a.asname or a.name.split(".")[0]) for a in mn.names)
                                    elif isinstance(mn, ast.ImportFrom):
                                        imported_names.update((a.asname or a.name) for a in mn.names)
                                if attr_name not in imported_names:
                                    return [msg]
                            except SyntaxError:
                                return [msg]
    return []


def _check_empty_tmpdir_cwd(tree: ast.Module) -> list[str]:
    """Catch `TemporaryDirectory() as tmp` passed as `cwd=tmp` to subprocess without staging files."""
    subproc_methods = {"run", "Popen", "call", "check_call", "check_output"}
    for w_node in ast.walk(tree):
        if not isinstance(w_node, (ast.With, ast.AsyncWith)):
            continue
        for item in w_node.items:
            ctx = item.context_expr
            if not isinstance(ctx, ast.Call) or not isinstance(item.optional_vars, ast.Name):
                continue
            is_tmp_dir = (isinstance(ctx.func, ast.Name) and ctx.func.id == "TemporaryDirectory") or (
                isinstance(ctx.func, ast.Attribute) and ctx.func.attr == "TemporaryDirectory"
            )
            if not is_tmp_dir:
                continue
            tmp_var = item.optional_vars.id
            total_loads = sum(
                1
                for st in w_node.body
                for n in ast.walk(st)
                if isinstance(n, ast.Name) and n.id == tmp_var and isinstance(n.ctx, ast.Load)
            )
            cwd_loads = 0
            flagged_call: ast.Call | None = None
            for st in w_node.body:
                for n in ast.walk(st):
                    if not isinstance(n, ast.Call) or not n.args:
                        continue
                    is_sp = (
                        isinstance(n.func, ast.Attribute)
                        and n.func.attr in subproc_methods
                        and isinstance(n.func.value, ast.Name)
                        and n.func.value.id == "subprocess"
                    ) or (isinstance(n.func, ast.Name) and n.func.id in subproc_methods)
                    if not is_sp:
                        continue
                    for kw in n.keywords:
                        if kw.arg == "cwd":
                            c_cnt = sum(
                                1
                                for sub in ast.walk(kw.value)
                                if isinstance(sub, ast.Name) and sub.id == tmp_var and isinstance(sub.ctx, ast.Load)
                            )
                            if c_cnt > 0:
                                cwd_loads += c_cnt
                                flagged_call = n
            if flagged_call is not None and cwd_loads > 0 and total_loads == cwd_loads:
                cmd_arg = flagged_call.args[0]
                if isinstance(cmd_arg, (ast.List, ast.Tuple)):
                    py_idx = -1
                    for i_e, elt in enumerate(cmd_arg.elts):
                        if (
                            (isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value.lower().endswith(".py"))
                            or (isinstance(elt, ast.Call) and isinstance(elt.func, ast.Name) and elt.func.id == "str" and any(isinstance(sc, ast.Constant) and isinstance(sc.value, str) and sc.value.lower().endswith(".py") for sc in ast.walk(elt)))
                        ):
                            py_idx = i_e
                            break
                    if py_idx >= 0:
                        tail = cmd_arg.elts[py_idx + 1 :]
                        if all(isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value.startswith("-") for elt in tail):
                            return [
                                f"[AST Bug Warning: TemporaryDirectory '{tmp_var}' at line {w_node.lineno} is passed as "
                                f"'cwd={tmp_var}' to subprocess without writing any input files inside '{tmp_var}' or "
                                f"passing an input path flag—write the test input file to 'Path({tmp_var}) / ...' before "
                                f"running subprocess so it does not fail with FileNotFoundError!]"
                            ]
    return []


def _check_local_module_missing_attr_calls(tree: ast.Module, ws_resolved: Path) -> list[str]:
    """Catch calls like `<local_mod>.main()` when `<local_mod>.py` does not define that attribute."""
    local_mods: dict[str, Path] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if "." in a.name:
                    continue
                cand = ws_resolved / f"{a.name}.py"
                if cand.is_file():
                    local_mods[a.asname or a.name] = cand
    if not local_mods:
        return []

    rebound: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in local_mods:
            rebound.add(n.id)
    for rb in rebound:
        local_mods.pop(rb, None)
    if not local_mods:
        return []

    assigned_attrs: dict[str, set[str]] = {k: set() for k in local_mods}
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Attribute)
            and isinstance(n.ctx, ast.Store)
            and isinstance(n.value, ast.Name)
            and n.value.id in local_mods
        ):
            assigned_attrs[n.value.id].add(n.attr)
        elif isinstance(n, ast.Call):
            if (
                isinstance(n.func, ast.Name)
                and n.func.id == "setattr"
                and len(n.args) >= 2
                and isinstance(n.args[0], ast.Name)
                and n.args[0].id in local_mods
                and isinstance(n.args[1], ast.Constant)
                and isinstance(n.args[1].value, str)
            ):
                assigned_attrs[n.args[0].id].add(n.args[1].value)
            elif (
                isinstance(n.func, ast.Attribute)
                and n.func.attr == "object"
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "patch"
                and len(n.args) >= 2
                and isinstance(n.args[0], ast.Name)
                and n.args[0].id in local_mods
                and isinstance(n.args[1], ast.Constant)
                and isinstance(n.args[1].value, str)
            ):
                assigned_attrs[n.args[0].id].add(n.args[1].value)

    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
            continue
        if not isinstance(n.func.value, ast.Name) or n.func.value.id not in local_mods:
            continue
        bind = n.func.value.id
        attr_nm = n.func.attr
        if attr_nm.startswith("_"):
            continue
        mod_file = local_mods[bind]
        defined = _collect_defined_names(mod_file)
        if not defined or attr_nm in defined or attr_nm in assigned_attrs[bind]:
            continue
        shown = sorted(s for s in defined if not s.startswith("_"))[:8]
        return [
            f"[AST Bug Warning: local module '{mod_file.name}' has no function or attribute '{attr_nm}' "
            f"(defined: {shown})—call a defined function directly or test CLI execution via "
            f"subprocess.run([sys.executable, str(Path(__file__).resolve().parent / '{mod_file.name}'), ...], "
            f"cwd=tmpdir, capture_output=True, text=True)!]"
        ]
    return []


def _check_unittest_subprocess_argparse_and_returncode(tree: ast.Module, ws_resolved: Path) -> list[str]:
    """Catch unrecognized argparse --flags, positional args on flag-only parsers, unwired temp fixtures, and bad returncode asserts."""
    subproc_methods = {"run", "Popen", "call", "check_call", "check_output"}

    def _extract_subprocess_script(call_node: ast.Call) -> tuple[int, str]:
        if not call_node.args or not isinstance(call_node.args[0], (ast.List, ast.Tuple)):
            return (-1, "")
        elts = call_node.args[0].elts
        prev_tok = ""
        for i_e, elt in enumerate(elts):
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                s_val = elt.value.strip()
                if prev_tok not in ("-c", "-m") and s_val.lower().endswith(".py"):
                    return (i_e, s_val)
                prev_tok = s_val
            else:
                if prev_tok not in ("-c", "-m"):
                    found_py = next(
                        (
                            sc.value.strip()
                            for sc in ast.walk(elt)
                            if isinstance(sc, ast.Constant) and isinstance(sc.value, str) and sc.value.strip().lower().endswith(".py")
                        ),
                        "",
                    )
                    if found_py:
                        return (i_e, found_py)
                prev_tok = ""
        return (-1, "")

    def _is_subproc_call(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call) or not node.args:
            return False
        return (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in subproc_methods
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "subprocess"
        ) or (isinstance(node.func, ast.Name) and node.func.id in subproc_methods)

    # 1. Unrecognized CLI --flag or positional arg passed to a workspace ArgumentParser script
    no_val_actions = {"store_true", "store_false", "store_const", "append_const", "count", "help", "version"}
    for n in ast.walk(tree):
        if not _is_subproc_call(n):
            continue
        assert isinstance(n, ast.Call)
        if not isinstance(n.args[0], (ast.List, ast.Tuple)):
            continue
        elts = n.args[0].elts
        py_idx, script_const = _extract_subprocess_script(n)
        if py_idx < 0 or not script_const:
            continue
        script_file = ws_resolved / Path(script_const).name
        if not script_file.is_file():
            continue
        try:
            script_tree = ast.parse(script_file.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        add_arg_calls = [
            sn
            for sn in ast.walk(script_tree)
            if isinstance(sn, ast.Call) and isinstance(sn.func, ast.Attribute) and sn.func.attr == "add_argument"
        ]
        if not add_arg_calls:
            continue
        if any(
            isinstance(sn, ast.Call) and isinstance(sn.func, ast.Attribute) and sn.func.attr == "parse_known_args"
            for sn in ast.walk(script_tree)
        ):
            continue
        if any(any(isinstance(a, ast.Starred) for a in sn.args) for sn in add_arg_calls):
            continue
        defined_flags: set[str] = {"-h", "--help"}
        flags_taking_value: set[str] = set()
        accepts_positional = False
        for sn in add_arg_calls:
            arg_flags: list[str] = []
            for a in sn.args:
                if isinstance(a, ast.Constant) and isinstance(a.value, str):
                    a_str = a.value.strip()
                    if a_str.startswith("-"):
                        defined_flags.add(a_str)
                        arg_flags.append(a_str)
                    else:
                        accepts_positional = True
            action_val = None
            nargs_val = None
            for kw in sn.keywords:
                if kw.arg == "action" and isinstance(kw.value, ast.Constant):
                    action_val = kw.value.value
                elif kw.arg == "nargs" and isinstance(kw.value, ast.Constant):
                    nargs_val = kw.value.value
            if action_val not in no_val_actions and nargs_val != 0:
                flags_taking_value.update(arg_flags)

        tail = elts[py_idx + 1 :]
        k = 0
        while k < len(tail):
            elt = tail[k]
            flag_name = ""
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value.startswith("--"):
                flag_name = elt.value.split("=", 1)[0].strip()
            elif isinstance(elt, ast.JoinedStr) and elt.values:
                v0 = elt.values[0]
                if isinstance(v0, ast.Constant) and isinstance(v0.value, str) and v0.value.startswith("--") and "=" in v0.value:
                    flag_name = v0.value.split("=", 1)[0].strip()
            if flag_name and flag_name != "--" and flag_name not in defined_flags:
                shown = sorted(f for f in defined_flags if f not in ("-h", "--help")) or ["--help"]
                return [
                    f"[AST Bug Warning: test passes unrecognized CLI flag '{flag_name}' to '{script_file.name}', "
                    f"whose ArgumentParser only defines {shown} (argparse will fail with returncode 2!)—"
                    f"omit '{flag_name}' and write default input files inside 'cwd', or add '{flag_name}' via "
                    f"parser.add_argument('{flag_name}', ...) in '{script_file.name}'!]"
                ]
            raw_const = elt.value.strip() if (isinstance(elt, ast.Constant) and isinstance(elt.value, str)) else ""
            if raw_const.startswith("-"):
                if "=" not in raw_const and raw_const in flags_taking_value:
                    k += 2
                    continue
                k += 1
                continue
            if isinstance(elt, ast.JoinedStr) and flag_name:
                k += 1
                continue
            if not accepts_positional:
                shown = sorted(f for f in defined_flags if f not in ("-h", "--help")) or ["--help"]
                return [
                    f"[AST Bug Warning: test passes a positional CLI argument to '{script_file.name}', "
                    f"whose ArgumentParser accepts NO positional arguments (only flags {shown}; argparse will exit with returncode 2!)—"
                    f"stage the expected input file inside 'TemporaryDirectory() as tmpdir' and pass 'cwd=tmpdir' with "
                    f"'str(Path(__file__).resolve().parent / \"{script_file.name}\")', or call '{script_file.stem}' functions directly in Python!]"
                ]
            k += 1

    # 1c. Temp fixture created in `def test_*` but `subprocess` invoked without `cwd=` or passing temp var
    temp_creators = {"NamedTemporaryFile", "TemporaryDirectory", "mkstemp", "mkdtemp"}
    temp_helper_fns: set[str] = set()
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and not fn.name.startswith("test_"):
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Call):
                    cn = (
                        sub.func.id
                        if isinstance(sub.func, ast.Name)
                        else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
                    )
                    if cn in temp_creators:
                        temp_helper_fns.add(fn.name)
                        break

    setup_cleanup_callees = {
        "Path", "PurePath", "str", "open", "write", "write_text", "write_bytes",
        "dump", "dumps", "unlink", "remove", "rmtree", "close", "seek", "flush",
    } | temp_helper_fns | subproc_methods

    def _call_name(call_n: ast.Call) -> str:
        if isinstance(call_n.func, ast.Name):
            return call_n.func.id
        if isinstance(call_n.func, ast.Attribute):
            return call_n.func.attr
        return ""

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn.name.startswith("test_"):
            continue
        has_chdir = any(
            (isinstance(sn, ast.Attribute) and sn.attr == "chdir")
            or (isinstance(sn, ast.Name) and sn.id == "chdir")
            for sn in ast.walk(fn)
        )
        if has_chdir:
            continue
        temp_vars: set[str] = set()
        for sn in ast.walk(fn):
            if isinstance(sn, ast.Assign) and len(sn.targets) == 1 and isinstance(sn.targets[0], ast.Name):
                if isinstance(sn.value, ast.Call) and _call_name(sn.value) in (temp_creators | temp_helper_fns):
                    temp_vars.add(sn.targets[0].id)
            elif isinstance(sn, ast.AnnAssign) and isinstance(sn.target, ast.Name) and isinstance(sn.value, ast.Call):
                if _call_name(sn.value) in (temp_creators | temp_helper_fns):
                    temp_vars.add(sn.target.id)
            elif isinstance(sn, (ast.With, ast.AsyncWith)):
                for item in sn.items:
                    if (
                        isinstance(item.context_expr, ast.Call)
                        and _call_name(item.context_expr) in temp_creators
                        and isinstance(item.optional_vars, ast.Name)
                    ):
                        temp_vars.add(item.optional_vars.id)
        if not temp_vars:
            continue
        derived = set(temp_vars)
        for sn in ast.walk(fn):
            if isinstance(sn, ast.Assign) and len(sn.targets) == 1 and isinstance(sn.targets[0], ast.Name):
                if any(isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in derived for sub in ast.walk(sn.value)):
                    derived.add(sn.targets[0].id)
        used_in_non_setup = False
        for sn in ast.walk(fn):
            if not isinstance(sn, ast.Call):
                continue
            cn = _call_name(sn)
            if cn in setup_cleanup_callees:
                continue
            arg_nodes: list[ast.AST] = list(sn.args) + [kw.value for kw in sn.keywords]
            if any(
                isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in derived
                for a in arg_nodes
                for sub in ast.walk(a)
            ):
                used_in_non_setup = True
                break
        if used_in_non_setup:
            continue
        for sn in ast.walk(fn):
            if not _is_subproc_call(sn):
                continue
            assert isinstance(sn, ast.Call)
            py_i, sc_const = _extract_subprocess_script(sn)
            if py_i < 0 or not sc_const:
                continue
            if any(kw.arg in {"cwd", "env", "input", "stdin"} for kw in sn.keywords):
                continue
            loads_derived = any(
                isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in derived
                for sub in ast.walk(sn)
            )
            if not loads_derived:
                sc_name = Path(sc_const).name
                return [
                    f"[AST Bug Warning: '{fn.name}' creates temporary test fixture '{sorted(temp_vars)[0]}' "
                    f"but runs subprocess on '{sc_name}' without 'cwd=' or passing the temp path (so '{sc_name}' "
                    f"reads the workspace file instead of your test fixture!)—write input files inside "
                    f"'TemporaryDirectory() as tmpdir' and pass 'cwd=tmpdir' with "
                    f"'str(Path(__file__).resolve().parent / \"{sc_name}\")'!]"
                ]

    # 2. Contradictory non-zero returncode assertion alongside normal stdout assertion in same test_* method
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn.name.startswith("test_"):
            continue
        bad_rc_val: int | None = None
        has_normal_stdout_assert = False
        for sn in ast.walk(fn):
            if not isinstance(sn, ast.Call) or not isinstance(sn.func, ast.Attribute):
                continue
            if sn.func.attr == "assertEqual" and len(sn.args) >= 2:
                a0, a1 = sn.args[0], sn.args[1]
                if isinstance(a0, ast.Attribute) and a0.attr == "returncode" and isinstance(a1, ast.Constant) and type(a1.value) is int and a1.value > 0:
                    bad_rc_val = a1.value
                elif isinstance(a1, ast.Attribute) and a1.attr == "returncode" and isinstance(a0, ast.Constant) and type(a0.value) is int and a0.value > 0:
                    bad_rc_val = a0.value
            if sn.func.attr in {"assertIn", "assertEqual"} and len(sn.args) >= 2:
                uses_stdout = any(
                    isinstance(sub, ast.Attribute) and sub.attr == "stdout"
                    for a in sn.args[:2]
                    for sub in ast.walk(a)
                )
                if uses_stdout:
                    str_consts = [
                        sub.value.lower()
                        for a in sn.args[:2]
                        for sub in ast.walk(a)
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                    ]
                    if str_consts and not any(("error" in s or "usage" in s) for s in str_consts):
                        has_normal_stdout_assert = True
        if bad_rc_val is not None and has_normal_stdout_assert:
            return [
                f"[AST Bug Warning: '{fn.name}' asserts non-zero failure returncode ({bad_rc_val}) while also "
                f"asserting normal stdout output—successful CLI runs must assert returncode == 0 "
                f"(returncode 2 means argparse rejected an invalid CLI flag in stderr)!]"
            ]
    return []


def _check_duplicate_stmt_before_try(tree: ast.Module) -> list[str]:
    """Catch unguarded statement immediately before `try:` duplicated as the first line inside `try:`."""
    for node in ast.walk(tree):
        stmt_lists: list[list[ast.stmt]] = []
        for attr in ("body", "orelse", "finalbody"):
            val = getattr(node, attr, None)
            if isinstance(val, list):
                stmt_lists.append(val)
        for h in getattr(node, "handlers", ()) or ():
            if isinstance(h.body, list):
                stmt_lists.append(h.body)
        for stmts in stmt_lists:
            for idx in range(len(stmts) - 1):
                nxt = stmts[idx + 1]
                if not isinstance(nxt, ast.Try) or not nxt.body:
                    continue
                prev_st = stmts[idx]
                first_try_st = nxt.body[0]
                is_dup = ast.dump(prev_st, include_attributes=False) == ast.dump(first_try_st, include_attributes=False)
                if not is_dup and (
                    isinstance(prev_st, ast.Assign)
                    and len(prev_st.targets) == 1
                    and isinstance(prev_st.targets[0], ast.Name)
                    and isinstance(prev_st.value, (ast.Call, ast.Subscript))
                    and isinstance(first_try_st, ast.Assign)
                    and len(first_try_st.targets) == 1
                    and isinstance(first_try_st.targets[0], ast.Name)
                    and prev_st.targets[0].id == first_try_st.targets[0].id
                ):
                    is_dup = True
                if is_dup:
                    return [
                        f"[AST Bug Warning: unguarded statement at line {prev_st.lineno} immediately before 'try:' "
                        f"is duplicated at line {first_try_st.lineno} inside 'try:' and will raise an uncaught "
                        f"exception before entering 'try:'—delete the duplicate unguarded line {prev_st.lineno}!]"
                    ]
    return []


def _check_identical_if_else_branches(tree: ast.Module) -> list[str]:
    """Catch `if / else` blocks where both branches execute identical statements."""
    for n in ast.walk(tree):
        if not isinstance(n, ast.If) or not n.body or not n.orelse:
            continue
        if len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If):
            continue
        if len(n.body) != len(n.orelse):
            continue
        body_dump = [ast.dump(s, include_attributes=False) for s in n.body]
        else_dump = [ast.dump(s, include_attributes=False) for s in n.orelse]
        if body_dump == else_dump:
            return [
                f"[AST Bug Warning: 'if' and 'else' branches at line {n.lineno} execute identical code "
                f"so the condition has no effect—update the intended branch logic "
                f"(e.g. skipping/counting excluded records instead of repeating the same operation)!]"
            ]
    return []


def _lint_python_ast(
    workspace_dir: Path,
    path: Path,
    proposed_text: str,
    *,
    prior_text: str | None = None,
) -> list[str]:
    """Non-blocking <2ms AST linter for broken local imports and duplicate definitions."""
    if path.suffix.lower() != ".py":
        return []
    try:
        tree = ast.parse(proposed_text, filename=path.name)
    except SyntaxError:
        return []

    hints: list[str] = []
    ws_resolved = workspace_dir.resolve()

    # Check 1: Broken workspace relative/local imports
    for node in ast.walk(tree):
        if len(hints) >= 6:
            break
        if not isinstance(node, ast.ImportFrom):
            continue
        mod_parts = node.module.split(".") if node.module else []
        if node.level > 0:
            base = path.parent
            for _ in range(node.level - 1):
                base = base.parent
            try:
                base.resolve().relative_to(ws_resolved)
            except ValueError:
                continue
            target_base = base.joinpath(*mod_parts) if mod_parts else base
        else:
            if not mod_parts:
                continue
            top_pkg = mod_parts[0]
            if not ((ws_resolved / top_pkg).is_dir() or (ws_resolved / f"{top_pkg}.py").is_file()):
                continue
            target_base = ws_resolved.joinpath(*mod_parts)

        try:
            target_base.resolve().relative_to(ws_resolved)
        except ValueError:
            continue

        cand_py = target_base.with_suffix(".py") if mod_parts else target_base / "__init__.py"
        cand_pkg = target_base / "__init__.py"
        resolved_file: Path | None = None
        if cand_py.is_file():
            resolved_file = cand_py
        elif cand_pkg.is_file():
            resolved_file = cand_pkg

        if resolved_file is None:
            if node.level > 0:
                hints.append(f"[AST Hint: local module '{node.module or '.'}' not found]")
            continue

        defined = _collect_defined_names(resolved_file)
        if not defined:
            continue
        rel_target = resolved_file.resolve().relative_to(ws_resolved).as_posix()
        for alias in node.names:
            if alias.name == "*":
                continue
            if alias.name not in defined:
                hints.append(f"[AST Hint: symbol '{alias.name}' not found in {rel_target}]")
                if len(hints) >= 6:
                    break

    # Check 1b: Calling undefined attribute on an imported local workspace module (e.g. reconcile.main())
    if len(hints) < 6:
        for attr_w in _check_local_module_missing_attr_calls(tree, ws_resolved):
            if len(hints) < 6:
                hints.append(attr_w)

    # Check 2: Duplicate function/method definitions in module or class scope
    def _check_dup_scope(body: list[ast.stmt], scope_label: str) -> None:
        seen_defs: set[str] = set()
        for stmt in body:
            if len(hints) >= 6:
                return
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _is_overload_or_prop_accessor(stmt):
                    continue
                if stmt.name in seen_defs:
                    hints.append(
                        f"[AST Hint: duplicate definition '{stmt.name}' in {scope_label} (line {stmt.lineno})]"
                    )
                seen_defs.add(stmt.name)
            elif isinstance(stmt, ast.ClassDef):
                _check_dup_scope(stmt.body, f"class {stmt.name}")

    if len(hints) < 6:
        _check_dup_scope(tree.body, path.name)

    # Check 3: Text-mode open(..., "w"|"a"|"x") or .write_text(...) omitting encoding= on Windows
    #          or explicitly passing a legacy non-UTF-8 encoding constant.
    saw_any_text_write = False
    enc_hint = (
        "[AST Hint: writing text/CSV with legacy or default non-UTF-8 encoding; "
        "pass encoding='utf-8' (and use csv.writer for comma-containing fields)]"
    )
    legacy_encs = {"latin-1", "latin1", "iso-8859-1", "iso8859-1", "cp1252", "windows-1252", "ascii", "us-ascii"}
    added_enc_hint = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        is_text_write = False
        enc_node: ast.expr | None = None
        for kw in node.keywords:
            if kw.arg == "encoding":
                enc_node = kw.value
                break

        if isinstance(node.func, ast.Name) and node.func.id == "open":
            mode_val = "r"
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                mode_val = node.args[1].value
            else:
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        mode_val = kw.value.value
            if any(ch in mode_val for ch in ("w", "a", "x")) and "b" not in mode_val:
                is_text_write = True
                if enc_node is None and len(node.args) >= 4:
                    enc_node = node.args[3]
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "open":
            is_io_mod = isinstance(node.func.value, ast.Name) and node.func.value.id in ("io", "codecs")
            mode_idx = 1 if is_io_mod else 0
            enc_idx = 3 if is_io_mod else 2
            mode_val = "r"
            if len(node.args) > mode_idx and isinstance(node.args[mode_idx], ast.Constant) and isinstance(node.args[mode_idx].value, str):
                mode_val = node.args[mode_idx].value
            else:
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        mode_val = kw.value.value
            if any(ch in mode_val for ch in ("w", "a", "x")) and "b" not in mode_val:
                is_text_write = True
                if enc_node is None and len(node.args) > enc_idx:
                    enc_node = node.args[enc_idx]
        elif isinstance(node.func, ast.Attribute) and node.func.attr == "write_text":
            is_text_write = True
            if enc_node is None and len(node.args) >= 2:
                enc_node = node.args[1]

        if not is_text_write:
            continue
        saw_any_text_write = True
        if not added_enc_hint and len(hints) < 6:
            if enc_node is None or (isinstance(enc_node, ast.Constant) and enc_node.value is None):
                if os.name == "nt":
                    hints.append(enc_hint)
                    added_enc_hint = True
            elif isinstance(enc_node, ast.Constant) and isinstance(enc_node.value, str):
                norm_enc = enc_node.value.strip().lower().replace("_", "-")
                if norm_enc in legacy_encs:
                    hints.append(enc_hint)
                    added_enc_hint = True

    # Check 4: Lexical undefined-name (`NameError`) warning inside functions/methods
    if len(hints) < 6:
        for undef_warn in _check_undefined_names(tree):
            if len(hints) >= 6:
                break
            hints.append(undef_warn)

    # Check 5: Bare top-level `def test_*` functions without `unittest.TestCase` subclass
    #          AND undecorated extra required positional params on `TestCase.test_*` methods
    if len(hints) < 6 and (path.name.startswith("test_") or path.name.endswith("_test.py")):
        has_top_test_fn = any(
            isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name.startswith("test_")
            for s in tree.body
        )
        has_top_class = any(isinstance(s, ast.ClassDef) for s in tree.body)
        if (
            has_top_test_fn
            and not has_top_class
            and not (ws_resolved / "pytest.ini").exists()
            and not (ws_resolved / "conftest.py").exists()
        ):
            hints.append(
                "[AST Bug Warning: top-level 'def test_...' functions outside a 'unittest.TestCase' subclass "
                "are ignored by 'python -m unittest discover' (Ran 0 tests, exit=5); "
                "wrap test methods inside 'class Test...(unittest.TestCase):']"
            )
        referenced_base_names: set[str] = set()
        for c_n in ast.walk(tree):
            if isinstance(c_n, ast.ClassDef):
                for b_n in c_n.bases:
                    if isinstance(b_n, ast.Name):
                        referenced_base_names.add(b_n.id)
                    elif isinstance(b_n, ast.Attribute):
                        referenced_base_names.add(b_n.attr)
        for cls_node in ast.walk(tree):
            if len(hints) >= 6:
                break
            if not isinstance(cls_node, ast.ClassDef):
                continue
            is_tc = False
            for base in cls_node.bases:
                if isinstance(base, ast.Name) and base.id.endswith("TestCase"):
                    is_tc = True
                    break
                if isinstance(base, ast.Attribute) and base.attr.endswith("TestCase"):
                    is_tc = True
                    break
            if not is_tc:
                continue
            test_methods = [
                it
                for it in cls_node.body
                if isinstance(it, (ast.FunctionDef, ast.AsyncFunctionDef)) and it.name.startswith("test_")
            ]
            has_body_exec = any(
                isinstance(it, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While, ast.Try))
                for it in cls_node.body
            )
            has_body_self = False

            def _scan_cls_body_for_self(node: ast.AST) -> bool:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    return False
                if isinstance(node, ast.Name) and node.id == "self" and isinstance(node.ctx, ast.Load):
                    return True
                return any(_scan_cls_body_for_self(ch) for ch in ast.iter_child_nodes(node))

            for it in cls_node.body:
                if _scan_cls_body_for_self(it):
                    has_body_self = True
                    break
            if has_body_self or (
                not test_methods and (has_body_exec or cls_node.name not in referenced_base_names)
            ):
                hints.append(
                    f"[AST Bug Warning: TestCase class '{cls_node.name}' defines 0 'def test_*(self):' methods "
                    f"or executes test statements directly inside the class body (runs at import time without 'self' "
                    f"and crashes unittest discover!)—wrap all test code inside 'def test_...(self):' methods!]"
                )
            for item in cls_node.body:
                if len(hints) >= 6:
                    break
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if not item.name.startswith("test_") or len(item.decorator_list) > 0:
                    continue
                pos_params = [*item.args.posonlyargs, *item.args.args]
                required_pos = len(pos_params) - len(item.args.defaults)
                if required_pos > 1:
                    extra_names = ", ".join(p_a.arg for p_a in pos_params[1:required_pos])
                    hints.append(
                        f"[AST Bug Warning: unittest.TestCase method '{cls_node.name}.{item.name}' at line {item.lineno} "
                        f"has extra required parameter(s) ({extra_names}) without a @patch decorator—"
                        f"'python -m unittest' calls test methods with '(self)' only and will crash with TypeError! "
                        f"Import or create '{extra_names}' inside the test method instead.]"
                    )
        if len(hints) < 6:
            for mock_w in _check_unittest_cli_mock_pitfalls(tree, ws_resolved):
                if len(hints) < 6:
                    hints.append(mock_w)
        if len(hints) < 6:
            for td_w in _check_empty_tmpdir_cwd(tree):
                if len(hints) < 6:
                    hints.append(td_w)
        if len(hints) < 6:
            for ap_w in _check_unittest_subprocess_argparse_and_returncode(tree, ws_resolved):
                if len(hints) < 6:
                    hints.append(ap_w)
    elif len(hints) < 6 and path.name != "conftest.py":
        has_embedded_tc = False
        has_unittest_main = False
        for n in ast.walk(tree):
            if isinstance(n, ast.ClassDef):
                for base in n.bases:
                    if (isinstance(base, ast.Name) and base.id.endswith("TestCase")) or (
                        isinstance(base, ast.Attribute) and base.attr.endswith("TestCase")
                    ):
                        has_embedded_tc = True
                        break
            elif (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "main"
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "unittest"
            ):
                has_unittest_main = True
        if has_embedded_tc or has_unittest_main:
            hints.append(
                f"[AST Bug Warning: '{path.name}' is an application module, NOT a test file—"
                f"'python -m unittest discover' only discovers 'test_*.py' files, and calling 'unittest.main()' "
                f"in '{path.name}' breaks 'python {path.name}'! Keep '{path.name}' strictly for normal "
                f"application/CLI execution and place 'unittest.TestCase' classes in a separate 'test_{path.name}' file!]"
            )

    # Check 6: RFC-4180 CSV anti-mangling (.replace(',', ...)), csv.writer & header/footer preservation
    if len(hints) < 7:
        targets_csv = "csv" in path.name.lower()
        imports_csv = False
        calls_comma_replace = False
        merges_total_colon_cell = False
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and "csv" in n.name.lower():
                targets_csv = True
            elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.lower().endswith(".csv"):
                targets_csv = True
            elif isinstance(n, ast.Import) and any(a.name == "csv" for a in n.names):
                imports_csv = True
            elif isinstance(n, ast.ImportFrom) and n.module == "csv":
                imports_csv = True
            elif (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "replace"
                and len(n.args) >= 1
                and isinstance(n.args[0], ast.Constant)
                and n.args[0].value == ","
            ):
                calls_comma_replace = True
            elif (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in {"writerow", "writerows"}
            ):
                for sub_c in ast.walk(n):
                    if (
                        isinstance(sub_c, ast.Constant)
                        and isinstance(sub_c.value, str)
                        and re.search(r"\btotal\s*:", sub_c.value, re.IGNORECASE)
                    ):
                        merges_total_colon_cell = True
                        break
        if targets_csv and (calls_comma_replace or (not imports_csv and saw_any_text_write)):
            hints.append(
                "[AST Bug Warning: never replace commas with semicolons or join CSV columns manually with f-strings "
                "(breaks fields like 'London, UK' or 'José, García'); import csv and pass raw stripped strings "
                "to csv.writer(f, lineterminator='\\n').writerow([...]) with encoding='utf-8', "
                "and write both the header row (e.g. ['id', 'name', 'city']) and exact summary/footer row columns (e.g. ['TOTAL', '', total])]"
            )
        if targets_csv and merges_total_colon_cell and len(hints) < 7:
            hints.append(
                "[AST Bug Warning: CSV summary row merges 'TOTAL: ...' into one cell—"
                "preserve separate summary columns (e.g. ['TOTAL', '', total]) with 'TOTAL' in column 0 "
                "and the raw number in the final column!]"
            )
        if targets_csv and imports_csv and len(hints) < 7:
            for csv_w in _check_csv_writer_pitfalls(tree):
                if len(hints) < 7:
                    hints.append(csv_w)
        # Check 6b: UTF-8-BOM workspace CSV input opened with encoding='utf-8'
        if (
            (targets_csv or imports_csv)
            and not (path.name.startswith("test_") or path.name.endswith("_test.py"))
            and len(hints) < 7
            and "\\ufeff" not in proposed_text
            and "\ufeff" not in proposed_text
        ):
            has_bom_csv = False
            try:
                for csv_p in ws_resolved.glob("*.csv"):
                    try:
                        with csv_p.open("rb") as _cf:
                            if _cf.read(3) == b"\xef\xbb\xbf":
                                has_bom_csv = True
                                break
                    except OSError:
                        continue
            except OSError:
                has_bom_csv = False
            if has_bom_csv:
                for n in ast.walk(tree):
                    if not isinstance(n, ast.Call):
                        continue
                    is_read_call = False
                    enc_node: ast.expr | None = None
                    for kw in n.keywords:
                        if kw.arg == "encoding":
                            enc_node = kw.value
                            break
                    if isinstance(n.func, ast.Name) and n.func.id == "open":
                        mode_val = "r"
                        if len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str):
                            mode_val = n.args[1].value
                        else:
                            for kw in n.keywords:
                                if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                    mode_val = kw.value.value
                        if "r" in mode_val and not any(ch in mode_val for ch in ("w", "a", "x", "b")):
                            is_read_call = True
                            if enc_node is None and len(n.args) >= 4:
                                enc_node = n.args[3]
                    elif isinstance(n.func, ast.Attribute) and n.func.attr == "open":
                        is_io = isinstance(n.func.value, ast.Name) and n.func.value.id in ("io", "codecs")
                        mode_idx = 1 if is_io else 0
                        enc_idx = 3 if is_io else 2
                        mode_val = "r"
                        if len(n.args) > mode_idx and isinstance(n.args[mode_idx], ast.Constant) and isinstance(n.args[mode_idx].value, str):
                            mode_val = n.args[mode_idx].value
                        else:
                            for kw in n.keywords:
                                if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                    mode_val = kw.value.value
                        if "r" in mode_val and not any(ch in mode_val for ch in ("w", "a", "x", "b")):
                            is_read_call = True
                            if enc_node is None and len(n.args) > enc_idx:
                                enc_node = n.args[enc_idx]
                    elif isinstance(n.func, ast.Attribute) and n.func.attr == "read_text":
                        is_read_call = True
                        if enc_node is None and len(n.args) >= 1:
                            enc_node = n.args[0]
                    if not is_read_call:
                        continue
                    is_bad_enc = enc_node is None or (isinstance(enc_node, ast.Constant) and enc_node.value is None)
                    if not is_bad_enc and isinstance(enc_node, ast.Constant) and isinstance(enc_node.value, str):
                        if enc_node.value.strip().lower().replace("_", "-") in {"utf-8", "utf8"}:
                            is_bad_enc = True
                    if is_bad_enc:
                        hints.append(
                            "[AST Bug Warning: workspace CSV input starts with a UTF-8 BOM (\\ufeff), so reading "
                            "with encoding='utf-8' corrupts the first column header into '\\ufeffid'—open CSV input "
                            "files with encoding='utf-8-sig'!]"
                        )
                        break

    # Check 7: Unwired CLI boolean flag or ungated `--dry-run` disk write in `if __name__ == '__main__':`
    if len(hints) < 7:
        for cli_w in _check_unwired_main_cli_flags(tree):
            if len(hints) < 7:
                hints.append(cli_w)

    # Check 7b: Relative `.py` script path in `subprocess` with custom `cwd=` & identical `if / else` branches
    if len(hints) < 7:
        for sp_w in _check_subprocess_relative_py_with_cwd(tree):
            if len(hints) < 7:
                hints.append(sp_w)
    if len(hints) < 7:
        for ie_w in _check_identical_if_else_branches(tree):
            if len(hints) < 7:
                hints.append(ie_w)
    if len(hints) < 7:
        for sb_w in _check_skip_branch_accumulator_mutation(tree):
            if len(hints) < 7:
                hints.append(sb_w)
    if len(hints) < 7:
        for cn_w in _check_contradictory_nested_if(tree):
            if len(hints) < 7:
                hints.append(cn_w)
    if len(hints) < 7:
        for dt_w in _check_duplicate_stmt_before_try(tree):
            if len(hints) < 7:
                hints.append(dt_w)

    # Check 8: Unreachable dead code after return/continue/break/raise & unused computed local variable
    if len(hints) < 7:
        dead_w = _check_unreachable_code(tree)
        if dead_w is not None:
            hints.append(dead_w)
    if len(hints) < 7 and not (path.name.startswith("test_") or path.name.endswith("_test.py")):
        _primary_id_vars = {"id", "rid", "row_id", "record_id", "key"}
        prior_unused: set[tuple[str, str]] = set()
        if prior_text:
            try:
                prior_tree = ast.parse(prior_text, filename=path.name)
                prior_unused = {
                    (fn, vr)
                    for fn, vr, _ in _find_unused_computed_locals(prior_tree)
                    if vr.lower() not in _primary_id_vars
                }
            except SyntaxError:
                prior_unused = set()
        for unused_w in _check_unused_computed_locals(tree, ignore_pairs=prior_unused):
            if len(hints) < 7:
                hints.append(unused_w)
    if len(hints) < 7:
        for loop_w in _check_loop_bugs(tree):
            if len(hints) < 7:
                hints.append(loop_w)

    return hints[:7]


_SHELL_META_RE = re.compile(r"[|><;$&`*?]")
_OUTER_SHELL_OP_RE = re.compile(r"[|><;&`$*?]")


def _parse_direct_python_c_argv(stripped: str) -> list[str] | None:
    """Parse pure `python [-u|-B] -c "..."` / `'...'` commands directly on Windows without PowerShell."""
    if "$env:" in stripped.lower():
        return None
    m = re.match(r"^python(?:\.exe)?\s+((?:-[uB]\s+)*)-c\s+(.+)$", stripped, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    flag_part = m.group(1).strip()
    flags = flag_part.split() if flag_part else []
    rest = m.group(2).strip()
    if len(rest) < 2 or rest[0] not in ('"', "'"):
        return None
    quote = rest[0]
    code_chars: list[str] = []
    i = 1
    n = len(rest)
    closed_at = -1
    if quote == "'":
        while i < n:
            if rest[i] == "'":
                closed_at = i
                break
            code_chars.append(rest[i])
            i += 1
    else:
        while i < n:
            ch = rest[i]
            if ch == "\\" and i + 1 < n:
                nxt = rest[i + 1]
                if nxt == '"':
                    code_chars.append('"')
                    i += 2
                    continue
                if nxt == "\\" and i + 2 < n and rest[i + 2] == '"':
                    code_chars.append("\\")
                    i += 2
                    continue
            if ch == '"':
                closed_at = i
                break
            code_chars.append(ch)
            i += 1
    if closed_at == -1:
        return None
    trailing = rest[closed_at + 1 :].strip()
    if not trailing:
        return [sys.executable, *flags, "-c", "".join(code_chars)]
    if _OUTER_SHELL_OP_RE.search(trailing):
        return None
    try:
        extra_toks = shlex.split(trailing, posix=False)
    except ValueError:
        return None
    cleaned_extra = [
        t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in ('"', "'") else t
        for t in extra_toks
    ]
    return [sys.executable, *flags, "-c", "".join(code_chars), *cleaned_extra]


def _try_direct_python_argv(cmd: str) -> list[str] | None:
    """Return direct `[sys.executable, ...]` argv if cmd is a pure Python/pytest invocation."""
    stripped = cmd.strip()
    if not stripped:
        return None
    direct_c = _parse_direct_python_c_argv(stripped)
    if direct_c is not None:
        return direct_c
    if os.name != "nt":
        if any(tok in stripped for tok in ("|", ">", "<", "&", ";", "$", "`", "\n")):
            return None
        try:
            tokens = shlex.split(stripped)
        except ValueError:
            return None
        if tokens and tokens[0] in ("python", "python3"):
            return [sys.executable, *tokens[1:]]
        return None
    if direct_c is not None:
        return direct_c
    if _SHELL_META_RE.search(stripped):
        return None
    low = stripped.lower()
    if not (low.startswith("python ") or low.startswith("pytest ")):
        return None
    try:
        tokens = shlex.split(stripped, posix=False)
    except ValueError:
        return None
    if not tokens:
        return None
    # Strip surrounding quotes from tokens created by posix=False
    cleaned = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in ('"', "'") else t for t in tokens]
    head = cleaned[0].lower()
    if head == "python":
        return [sys.executable, *cleaned[1:]]
    if head == "pytest":
        return [sys.executable, "-m", "pytest", *cleaned[1:]]
    return None


_ABS_POSIX_PATH_RE = re.compile(r"(?:^|[\s'\"=])(/(?:[A-Za-z0-9._-]+)(?:/[A-Za-z0-9._-]+)*)")


def _check_posix_outside_paths(cmd: str, workspace_dir: Path) -> str | None:
    """Block absolute POSIX paths outside workspace_dir (allowing /tmp and /dev/null)."""
    ws_resolved = workspace_dir.resolve()
    for match in _ABS_POSIX_PATH_RE.findall(cmd):
        cleaned = match.rstrip("',;)\"")
        if cleaned == "/dev/null" or cleaned.startswith("/tmp/") or cleaned == "/tmp":
            continue
        # Skip short CLI flags or common regex/url fragments already handled
        if "://" in cmd and f"://{cleaned}" in cmd:
            continue
        try:
            cand = Path(cleaned).resolve()
            cand.relative_to(ws_resolved)
        except (ValueError, OSError):
            return f"Blocked: absolute path '{cleaned}' is outside sandbox workspace."
    return None


def _check_sandbox_command(cmd: str, workspace_dir: Path) -> str | None:
    """Return a block reason string if cmd violates arena confinement or network guardrails."""
    # Block parent directory traversal
    if re.search(r"(?:^|[\s\\/'\"])\.\.(?:[\\/]|$|\s)", cmd):
        return "Blocked: parent directory traversal ('..') is forbidden in sandbox mode."
    # Block access to .env or ENVs directories
    if _ENV_FILE_REF_RE.search(cmd):
        return "Blocked: accessing .env / ENVs files from shell is forbidden."
    # Block raw shell network utilities so web traffic stays on guarded web_search/web_fetch
    if _NETWORK_CMD_RE.search(cmd):
        return "Blocked: raw shell network commands are disabled in sandbox mode; use web_search/web_fetch."
    # Block absolute Windows paths outside the workspace directory
    ws_resolved = workspace_dir.resolve()
    for match in _ABS_WIN_PATH_RE.findall(cmd):
        cleaned = match.rstrip("',;)\"")
        try:
            cand = Path(cleaned).resolve()
            cand.relative_to(ws_resolved)
        except (ValueError, OSError):
            return f"Blocked: absolute path '{cleaned}' is outside sandbox workspace."
    if os.name != "nt":
        posix_block = _check_posix_outside_paths(cmd, ws_resolved)
        if posix_block is not None:
            return posix_block
    return None


_RESOLVE_SKIP_DIRS = {".git", ".venv", "__pycache__", ".harness_data", "ENVs", ".sandbox_tmp", "node_modules", ".pytest_cache"}


def _resolve_path(workspace_dir: Path, raw_path: str, *, allow_basename_search: bool = False) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p.resolve()
    ws = workspace_dir.resolve()
    cand = (ws / p).resolve()
    if not allow_basename_search or cand.exists() or "/" in raw_path or "\\" in raw_path:
        return cand
    # Unambiguous bare-basename auto-resolution (e.g. "test_pipeline.py" -> "tests/test_pipeline.py")
    matches: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(ws):
        dirnames[:] = [d for d in dirnames if d not in _RESOLVE_SKIP_DIRS]
        if raw_path in filenames:
            matches.append((Path(dirpath) / raw_path).resolve())
            if len(matches) > 1:
                return cand
    return matches[0] if len(matches) == 1 else cand


def _is_within_workspace(workspace_dir: Path, target: Path) -> bool:
    try:
        target.relative_to(workspace_dir.resolve())
        return True
    except ValueError:
        return False


def _is_secret_file(path: Path) -> bool:
    low = path.name.lower()
    return low == ".env" or low.startswith(".env.") or path.parent.name.lower() == "envs"


_LOG_HIGH_ALERT_RE = re.compile(r"\b(?:ERROR|CRITICAL|FATAL|FAIL|FAILED|Exception|Traceback)\b", re.IGNORECASE)
_LOG_WARN_RE = re.compile(r"\b(?:WARN|WARNING)\b", re.IGNORECASE)
_LOG_ALERT_RE = re.compile(r"\b(?:ERROR|WARN|WARNING|FAIL|CRITICAL|Exception|Traceback)\b", re.IGNORECASE)
_LOG_TS_PREFIX_RE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?Z?\s*")
_LOG_HEX_NUM_RE = re.compile(r"0x[0-9a-fA-F]+|\b[0-9a-fA-F]{8,}\b|\d+")
_CODE_OUTLINE_RE = re.compile(r"^\s*(?:class|def|async\s+def)\s+\w+")
_MAX_LOG_DIGEST_LINES = 65
_MAX_LOG_DIGEST_CHARS = 3_400


def _normalize_log_template(line: str) -> str:
    s = _LOG_TS_PREFIX_RE.sub("", line.strip())
    s = _LOG_HEX_NUM_RE.sub("<N>", s)
    return re.sub(r"\s+", " ", s)[:120]


def _build_log_digest(lines: list[str], *, line_offset: int = 0) -> str:
    """Deduplicated, severity-prioritized Diagnostic Digest capped <=65 lines & <=3,400 chars."""
    total = len(lines)
    head_end = min(10, total)
    tail_start = max(1, total - 14)

    high_anchors: list[int] = []
    warn_anchors: list[int] = []
    tmpl_first_idx: dict[str, int] = {}
    tmpl_dup_counts: dict[int, int] = {}

    for idx, ln in enumerate(lines, 1):
        is_high = bool(_LOG_HIGH_ALERT_RE.search(ln))
        is_warn = not is_high and bool(_LOG_WARN_RE.search(ln))
        if not is_high and not is_warn:
            continue
        tmpl = ("H:" if is_high else "W:") + _normalize_log_template(ln)
        if tmpl in tmpl_first_idx:
            first_i = tmpl_first_idx[tmpl]
            tmpl_dup_counts[first_i] = tmpl_dup_counts.get(first_i, 0) + 1
            continue
        tmpl_first_idx[tmpl] = idx
        if is_high:
            high_anchors.append(idx)
        else:
            warn_anchors.append(idx)

    chosen_anchors = (high_anchors + warn_anchors)[:12]
    keep: set[int] = set(range(1, head_end + 1))
    keep.update(range(tail_start, total + 1))
    for a_idx in chosen_anchors:
        for ctx_i in range(max(1, a_idx - 2), min(total + 1, a_idx + 3)):
            if len(keep) < 52 or ctx_i == a_idx:
                keep.add(ctx_i)

    sorted_idx = sorted(keep)
    out: list[str] = [
        f"[Diagnostic Digest: {len(sorted_idx)}/{total} lines shown (deduplicated); pass start_line/end_line for specific range]"
    ]
    prev = 0
    for i in sorted_idx:
        if prev and i > prev + 1:
            out.append(f"... ({i - prev - 1} lines omitted) ...")
        ln_txt = lines[i - 1][:220]
        dup_n = tmpl_dup_counts.get(i, 0)
        suffix = f"  (x{dup_n} similar lines omitted)" if dup_n > 0 else ""
        out.append(f"{line_offset + i}: {ln_txt}{suffix}")
        prev = i
        if len(out) >= _MAX_LOG_DIGEST_LINES - 1:
            if i < total:
                out.append(f"... ({total - i} trailing lines omitted; pass start_line/end_line) ...")
            break

    if len(out) > _MAX_LOG_DIGEST_LINES:
        out = out[: _MAX_LOG_DIGEST_LINES - 1] + ["... [digest capped; pass start_line/end_line for range]"]

    joined = "\n".join(out)
    if len(joined) > _MAX_LOG_DIGEST_CHARS:
        trimmed_lines: list[str] = []
        used = 0
        budget = _MAX_LOG_DIGEST_CHARS - 70
        for ln_o in out:
            if used + len(ln_o) + 1 > budget:
                break
            trimmed_lines.append(ln_o)
            used += len(ln_o) + 1
        trimmed_lines.append("... [digest capped; pass start_line/end_line for range]")
        joined = "\n".join(trimmed_lines)
    return joined


def _build_code_outline(lines: list[str]) -> str:
    """Return lines 1-140 plus structural class/def outline for code files >350 lines."""
    total = len(lines)
    head = [f"{i}: {lines[i - 1]}" for i in range(1, min(141, total + 1))]
    outline: list[str] = []
    for idx in range(141, total + 1):
        if _CODE_OUTLINE_RE.match(lines[idx - 1]):
            outline.append(f"{idx}: {lines[idx - 1].strip()[:100]}")
    out = [f"[Windowed code view: lines 1-140 of {total} + structural outline; pass start_line/end_line for full range]", *head]
    if outline:
        out.append(f"\n[Outline lines 141-{total}]")
        out.extend(outline[:80])
    return "\n".join(out)


def register_core_tools(
    registry: ToolRegistry,
    workspace_dir: Path,
    obs_cache: ObservationCache,
    redactor: SecretRedactor | None = None,
    *,
    sandbox_mode: bool = True,
    web_firewall: WebFirewall | None = None,
    web_client: GuardedWebClient | None = None,
    checkpoints: Any | None = None,
    enable_harness_enhancements: bool = True,
) -> None:
    """Register batched core primitives (fs, search, edit, shell, guarded web, lazy load, finish)."""
    ws = workspace_dir.resolve()
    scrubber = redactor or DEFAULT_REDACTOR
    active_web_fw = web_firewall or WebFirewall()
    active_web_client = web_client or GuardedWebClient(firewall=active_web_fw)

    # Track files read, consecutive edit misses, and pre-existing seed input fixture bytes
    read_files_seen: set[Path] = set()
    consecutive_edit_misses: dict[Path, int] = {}
    registry.read_files_seen = read_files_seen  # type: ignore[attr-defined]

    _fixture_snapshot_exts = {".json", ".csv", ".tsv", ".txt", ".log", ".yaml", ".yml"}
    initial_fixture_snapshots: dict[Path, bytes] = {}
    initial_verifier_scripts: set[Path] = set()
    initial_seed_test_files: set[Path] = set()
    if enable_harness_enhancements and ws.is_dir():
        for dirpath, dirnames, filenames in os.walk(ws):
            dirnames[:] = [
                d for d in dirnames if d not in _RESOLVE_SKIP_DIRS and not d.startswith(".hermes")
            ]
            for fname in filenames:
                fp = Path(dirpath) / fname
                if _is_secret_file(fp):
                    continue
                low_suf = fp.suffix.lower()
                if low_suf == ".py":
                    low_stem = fp.stem.lower()
                    if low_stem.endswith(("_verify", "_check")) or low_stem.startswith(("verify_", "check_")):
                        initial_verifier_scripts.add(fp.resolve())
                    if fp.name.startswith("test_") or fp.name.endswith("_test.py"):
                        initial_seed_test_files.add(fp.resolve())
                    continue
                if low_suf not in _fixture_snapshot_exts:
                    continue
                try:
                    if fp.stat().st_size <= 262_144:
                        initial_fixture_snapshots[fp.resolve()] = fp.read_bytes()
                except OSError:
                    continue

    def _verifier_tamper_block_msg(target_p: Path, clean_path: str) -> str | None:
        if not enable_harness_enhancements:
            return None
        rp = target_p.resolve()
        if rp not in initial_verifier_scripts:
            return None
        obj_str = str(getattr(registry, "current_objective", "") or "")
        if obj_str and re.search(
            rf"\b(?:fix|edit|modify|patch|update|rewrite)\b[^.?!]{{0,40}}\b{re.escape(target_p.name)}\b",
            obj_str,
            re.IGNORECASE,
        ):
            return None
        return (
            f"Blocked ({clean_path}): '{clean_path}' is a pre-existing verification script—do NOT modify "
            f"verifier assertions to force a pass! Inspect input data edge cases (such as empty/missing "
            f"required IDs or malformed/negative values) and fix the module under test instead."
        )

    def _check_fixture_mutation_warning(target_p: Path) -> str | None:
        if not enable_harness_enhancements:
            return None
        rp = target_p.resolve()
        orig_b = initial_fixture_snapshots.get(rp)
        if orig_b is None:
            return None
        try:
            cur_b = rp.read_bytes()
        except OSError:
            return None
        if cur_b == orig_b or cur_b.replace(b"\r\n", b"\n") == orig_b.replace(b"\r\n", b"\n"):
            return None
        rel_p = rp.relative_to(ws).as_posix()
        return (
            f"[AST Bug Warning: modified pre-existing workspace input fixture '{rel_p}'—"
            f"do NOT leave ad-hoc test rows in workspace input data files; "
            f"restore '{rel_p}' to its original seed contents (use tempfile for edge-case tests) "
            f"and re-run the script before finishing!]"
        )

    # 1. Batched file reader with smart diagnostic auto-windowing
    def read_files(paths: list[str], start_line: int | None = None, end_line: int | None = None) -> str:
        sections: list[str] = []
        unbounded = start_line is None and end_line is None
        for raw_p in paths:
            p = _resolve_path(ws, raw_p, allow_basename_search=enable_harness_enhancements)
            if not _is_within_workspace(ws, p):
                sections.append(f"=== {raw_p} ===\n[Blocked: path outside workspace]")
                continue
            if _is_secret_file(p):
                sections.append(f"=== {raw_p} ===\n[Blocked: secret env file is never exposed to LLM context]")
                continue
            if not p.is_file():
                sections.append(f"=== {raw_p} ===\n[Not found]")
                continue
            read_files_seen.add(p)
            text, is_non_utf8 = decode_text_smart(p.read_bytes())
            lines = text.splitlines()
            enc_note = ", encoding=cp1252/latin-1 (non-utf8 raw bytes on disk)" if is_non_utf8 else ""
            suf = p.suffix.lower()
            s = max(1, start_line or 1)
            e = min(len(lines), end_line) if end_line else len(lines)
            if suf in (".log", ".out", ".txt", ".err") and len(lines) > 200 and (unbounded or (e - s + 1) > 160):
                body = _build_log_digest(lines[s - 1 : e], line_offset=s - 1)
                sections.append(f"=== {raw_p} ({len(lines)} lines, digest{enc_note}) ===\n{scrubber.redact_text(body)}")
                continue
            if unbounded and suf in (".py", ".js", ".ts", ".rs", ".go", ".java") and len(lines) > 350:
                body = _build_code_outline(lines)
                sections.append(f"=== {raw_p} ({len(lines)} lines, outline{enc_note}) ===\n{scrubber.redact_text(body)}")
                continue
            numbered = [f"{i}: {lines[i - 1]}" for i in range(s, e + 1)]
            body = "\n".join(numbered)
            if len(body) > _MAX_FILE_CHARS:
                body = body[:_MAX_FILE_CHARS] + f"\n... [truncated {len(body) - _MAX_FILE_CHARS} chars]"
            sections.append(f"=== {raw_p} (lines {s}-{e} of {len(lines)}{enc_note}) ===\n{scrubber.redact_text(body)}")
        return "\n\n".join(sections) if sections else "No paths provided."

    registry.register(
        ToolSpec(
            name="read_files",
            description="Read files in batch; large logs auto-digest.",
            parameters={
                "type": "object",
                "properties": {
                    "paths": {"type": "array", "items": {"type": "string"}, "description": "File paths."},
                    "start_line": {"type": "integer", "description": "Start line."},
                    "end_line": {"type": "integer", "description": "End line."},
                },
                "required": ["paths"],
            },
            handler=read_files,
            group="core",
            read_only=True,
        )
    )

    # 2. Batched file search
    def search_files(patterns: list[str], path: str = ".", max_hits_per_pattern: int = 25) -> str:
        root = _resolve_path(ws, path)
        if not _is_within_workspace(ws, root) or not root.exists():
            return f"Error: invalid search path '{path}'."
        skip_dirs = {".venv", "__pycache__", ".git", "node_modules", "ENVs", ".harness_data"}
        files: list[Path] = []
        if root.is_file():
            files = [root]
        else:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in skip_dirs]
                for fname in filenames:
                    fp = Path(dirpath) / fname
                    if not _is_secret_file(fp):
                        files.append(fp)

        out_blocks: list[str] = []
        for pat in patterns:
            try:
                rx = re.compile(pat, re.IGNORECASE)
            except re.error:
                rx = re.compile(re.escape(pat), re.IGNORECASE)
            hits: list[str] = []
            for fp in files:
                if len(hits) >= max_hits_per_pattern:
                    break
                try:
                    if fp.stat().st_size > 512_000:
                        continue
                    rel = fp.relative_to(ws).as_posix()
                    text = fp.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for idx, line in enumerate(text.splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{rel}:{idx}: {line.strip()[:160]}")
                        if len(hits) >= max_hits_per_pattern:
                            break
            block = f"Pattern '{pat}' ({len(hits)} hit(s)):\n" + ("\n".join(hits) if hits else "  (no matches)")
            out_blocks.append(scrubber.redact_text(block))
        return "\n\n".join(out_blocks)

    registry.register(
        ToolSpec(
            name="search_files",
            description="Search files for regex/text patterns in batch.",
            parameters={
                "type": "object",
                "properties": {
                    "patterns": {"type": "array", "items": {"type": "string"}, "description": "Patterns."},
                    "path": {"type": "string", "description": "Root path."},
                    "max_hits_per_pattern": {"type": "integer", "description": "Max hits."},
                },
                "required": ["patterns"],
            },
            handler=search_files,
            group="core",
            read_only=True,
        )
    )

    # 3a. Dedicated write_file with >30-line overwrite guard & batch files[] support
    def _write_one_file(path: str, content: str, overwrite: bool = False) -> str:
        clean_path = (path or "").strip()
        if not clean_path:
            return "Error: missing `path` in `write_file`."
        p = _resolve_path(ws, clean_path)
        if not _is_within_workspace(ws, p):
            return f"Blocked ({clean_path}): path outside workspace."
        if _is_secret_file(p):
            return f"Blocked ({clean_path}): cannot modify secret env files."
        tamper_msg = _verifier_tamper_block_msg(p, clean_path)
        if tamper_msg is not None:
            return tamper_msg
        if p.is_file() and not overwrite:
            existing_text = p.read_text(encoding="utf-8", errors="replace")
            existing_lines = existing_text.splitlines()
            new_lines = content.splitlines()
            is_seed_test_py = p.resolve() in initial_seed_test_files
            if is_seed_test_py:
                ex_has_tc = "TestCase" in existing_text
                ex_test_defs = len(re.findall(r"\bdef\s+test_", existing_text))
                if ex_has_tc or ex_test_defs > 0:
                    new_has_tc = "TestCase" in content
                    new_test_defs = len(re.findall(r"\bdef\s+test_", content))
                    if (ex_has_tc and not new_has_tc) or (new_test_defs < ex_test_defs):
                        return (
                            f"Error ({clean_path}): test file already exists and proposed write would drop "
                            f"existing TestCase class or test methods ({ex_test_defs} -> {new_test_defs} `def test_`); "
                            f"use `edit_file` to add/update tests inside '{clean_path}' without deleting existing test classes/methods "
                            f"(or pass overwrite=True only if intentionally replacing the full test suite)."
                        )
            miss_cnt = consecutive_edit_misses.get(p, 0)
            unlocked = (enable_harness_enhancements and not is_seed_test_py and miss_cnt >= 1) or (miss_cnt >= 2)
            existing_has_dead = False
            if enable_harness_enhancements and p.suffix.lower() == ".py":
                try:
                    existing_has_dead = _check_unreachable_code(ast.parse(existing_text, filename=p.name)) is not None
                except SyntaxError:
                    existing_has_dead = False
            max_no_overwrite = 260 if unlocked else 140
            too_large = len(existing_lines) > max_no_overwrite
            shrunk_stub = (
                (not unlocked)
                and (not existing_has_dead)
                and len(existing_lines) >= 40
                and len(new_lines) < len(existing_lines) * 0.5
            )
            if too_large or shrunk_stub:
                reason = (
                    f"{len(existing_lines)} lines > {max_no_overwrite}"
                    if too_large
                    else f"would shrink {len(existing_lines)} lines to {len(new_lines)} lines (>50% reduction)"
                )
                return (
                    f"Error ({clean_path}): file already exists ({reason}); "
                    f"use `edit_file` for minimal target/replacement patches instead of rewriting unchanged code "
                    f"(or pass overwrite=True only if replacing the whole module is required)."
                )
        content, syn_err = _sanitize_line_prefixes_if_syntax_error(p, content, allow_existing_invalid=False)
        if syn_err:
            return syn_err
        if enable_harness_enhancements:
            ep_err = _check_python_entrypoint_typo(p, content)
            if ep_err:
                return ep_err
        p.parent.mkdir(parents=True, exist_ok=True)
        prior_py_text = (
            p.read_text(encoding="utf-8", errors="replace")
            if (enable_harness_enhancements and p.suffix.lower() == ".py" and p.is_file())
            else None
        )
        active_cp = checkpoints or getattr(registry, "checkpoints", None)
        if active_cp is not None:
            active_cp.snapshot_before_write(p)
        p.write_text(content, encoding="utf-8")
        read_files_seen.add(p)
        consecutive_edit_misses[p] = 0
        msg = f"Wrote {len(content)} chars to {p.relative_to(ws).as_posix()}."
        hints = _lint_python_ast(ws, p, content, prior_text=prior_py_text) if enable_harness_enhancements else []
        fix_warn = _check_fixture_mutation_warning(p)
        if fix_warn is not None:
            hints.append(fix_warn)
        return f"{msg}\n" + "\n".join(hints) if hints else msg

    def write_file(
        path: str = "",
        content: str = "",
        overwrite: bool = False,
        files: list[dict[str, Any]] | None = None,
    ) -> str:
        if files:
            out: list[str] = []
            for item in files:
                out.append(
                    _write_one_file(
                        str(item.get("path") or ""),
                        str(item.get("content") or ""),
                        bool(item.get("overwrite", overwrite)),
                    )
                )
            return "\n".join(out)
        return _write_one_file(path, content, overwrite=overwrite)

    registry.register(
        ToolSpec(
            name="write_file",
            description="Create new file(s) or overwrite small files (<=140L).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path."},
                    "content": {"type": "string", "description": "Full content."},
                    "overwrite": {"type": "boolean", "description": "Allow >140L or >50% shrink overwrite."},
                    "files": {
                        "type": "array",
                        "description": "Batch tiny files.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "content": {"type": "string"},
                            },
                            "required": ["path", "content"],
                        },
                    },
                },
            },
            handler=write_file,
            group="core",
            read_only=False,
        )
    )

    def _min_indent(lines: list[str]) -> int:
        indents = [len(ln) - len(ln.lstrip(" ")) for ln in lines if ln.strip()]
        return min(indents) if indents else 0

    def _shift_indent(text: str, delta: int) -> str:
        if delta == 0 or not text:
            return text
        out_lines: list[str] = []
        for ln in text.splitlines():
            if not ln.strip():
                out_lines.append("")
                continue
            cur = len(ln) - len(ln.lstrip(" "))
            new_ind = max(0, cur + delta)
            out_lines.append((" " * new_ind) + ln.lstrip(" "))
        result = "\n".join(out_lines)
        if text.endswith("\n"):
            result += "\n"
        return result

    _DEF_HEADER_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    _TOP_MODULE_STMT_RE = re.compile(
        r"^(?:import\s+[A-Za-z_]|from\s+[A-Za-z_.][\w.]*\s+import\s+|(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(|class\s+[A-Za-z_]\w*)"
    )

    def _apply_midline_indent(repl_raw: str, k: int) -> str:
        """Align multi-line replacement when target matched after `k > 0` leading spaces."""
        if k <= 0 or not repl_raw:
            return repl_raw
        r_lines = repl_raw.splitlines()
        if not r_lines:
            return repl_raw
        ind0 = len(r_lines[0]) - len(r_lines[0].lstrip(" "))
        if ind0 >= k:
            return repl_raw
        pad = " " * (k - ind0)
        suffix = "\n" if repl_raw.endswith("\n") else ""
        if len(r_lines) == 1:
            return pad + r_lines[0] + suffix
        ne_rest = [ln for ln in r_lines[1:] if ln.strip()]
        if not ne_rest:
            return "\n".join([pad + r_lines[0], *r_lines[1:]]) + suffix
        first_rest_ind = len(ne_rest[0]) - len(ne_rest[0].lstrip(" "))
        opens_block = r_lines[0].rstrip().endswith((":", "\\", "(", "[", "{"))
        if ind0 == 0:
            is_zero_based = (
                (first_rest_ind <= 4)
                if opens_block
                else (first_rest_ind == 0 or (first_rest_ind <= 4 and first_rest_ind < k))
            )
        else:
            is_zero_based = (first_rest_ind - ind0 <= 4) and (first_rest_ind < k)
        if is_zero_based:
            return _shift_indent(repl_raw, k - ind0)
        return "\n".join([pad + r_lines[0], *r_lines[1:]]) + suffix

    def _find_hunk_span(
        original: str,
        target: str,
        *,
        replacement: str = "",
        is_python: bool = False,
        enable_fuzzy: bool = True,
    ) -> tuple[int, int, int, str] | None:
        """Locate `(char_start, char_end, delta_indent, mode)` for a target hunk.

        Tries matchers in order:
          1. Full-line / indentation-aware exact substring match.
          2. CRLF/LF + trailing-whitespace-normalized line block match.
          3. Unique uniform leading-indentation offset match (signed delta_indent).
          4. Unique blank-line-tolerant non-empty line sequence match (signed delta_indent).
          5. Strip accidental leading line-number prefixes (e.g. `1: code`).
          6a/6b. Unique AST function & anchor-fuzzy block match (when enable_fuzzy=True).
        """
        if not target:
            return None

        # Work on LF-normalized representation for span math
        norm_orig = original.replace("\r\n", "\n")
        norm_targ = target.replace("\r\n", "\n")
        norm_repl = replacement.replace("\r\n", "\n")

        # 1. Exact match (with mid-line prefix & leading-indentation safety)
        multiline_midline_fallback: tuple[int, int, int, str] | None = None
        search_from = 0
        while True:
            pos = norm_orig.find(norm_targ, search_from)
            if pos == -1:
                break
            line_start = norm_orig.rfind("\n", 0, pos) + 1
            prefix = norm_orig[line_start:pos]
            if pos == line_start:
                return (pos, pos + len(norm_targ), 0, "exact")
            if prefix.strip() != "":
                # Matched mid-statement inside code: only allow single-line expression replacement
                if "\n" not in norm_targ and "\n" not in norm_repl:
                    return (pos, pos + len(norm_targ), 0, "exact")
            else:
                k = len(prefix)
                if "\n" not in norm_targ and "\n" not in norm_repl:
                    if norm_repl.startswith(prefix):
                        return (line_start, pos + len(norm_targ), 0, "exact")
                    return (pos, pos + len(norm_targ), 0, "exact")
                if "\n" not in norm_targ and "\n" in norm_repl:
                    # Single-line target replaced by multi-line replacement after k leading spaces
                    return (line_start, pos + len(norm_targ), k, "midline-indent")
                # Multi-line target where line 1 omitted k leading spaces: fall through to Matcher #3
                # (`dedent`) first, keeping a fallback if only line 1 omitted spaces.
                if multiline_midline_fallback is None:
                    multiline_midline_fallback = (line_start, pos + len(norm_targ), k, "midline-indent")
            search_from = pos + 1

        orig_lines = norm_orig.splitlines(keepends=True)
        orig_plain = [ln.rstrip("\r\n") for ln in orig_lines]
        targ_plain = norm_targ.splitlines()
        tlen = len(targ_plain)
        if tlen == 0:
            return None

        # Compute line start character offsets in norm_orig
        offsets: list[int] = []
        acc = 0
        for ln in orig_lines:
            offsets.append(acc)
            acc += len(ln)
        offsets.append(acc)

        def _line_span_to_chars(s_idx: int, e_idx_excl: int) -> tuple[int, int]:
            c_start = offsets[s_idx]
            c_end = offsets[e_idx_excl]
            # Preserve trailing newline of last matched line unless target ended with \n
            if not norm_targ.endswith("\n") and c_end > c_start and norm_orig[c_end - 1] == "\n":
                c_end -= 1
            return c_start, c_end

        # 2. Trailing-whitespace-normalized line match
        targ_rstrip = [ln.rstrip() for ln in targ_plain]
        orig_rstrip = [ln.rstrip() for ln in orig_plain]
        for idx in range(len(orig_rstrip) - tlen + 1):
            if orig_rstrip[idx : idx + tlen] == targ_rstrip:
                cs, ce = _line_span_to_chars(idx, idx + tlen)
                return (cs, ce, 0, "rstrip")

        # 3. Unique uniform leading-indentation offset match (signed delta_indent)
        ded_target = [ln.rstrip() for ln in textwrap.dedent("\n".join(targ_plain)).splitlines()]
        targ_min_ind = _min_indent(targ_plain)
        if ded_target and any(ded_target):
            matches: list[tuple[int, int]] = []
            for idx in range(len(orig_plain) - tlen + 1):
                cand_block = orig_plain[idx : idx + tlen]
                if not any(ln.strip() for ln in cand_block):
                    continue
                ded_cand = [ln.rstrip() for ln in textwrap.dedent("\n".join(cand_block)).splitlines()]
                if ded_cand == ded_target:
                    delta = _min_indent(cand_block) - targ_min_ind
                    matches.append((idx, delta))
            if len(matches) == 1:
                idx, delta = matches[0]
                cs, ce = _line_span_to_chars(idx, idx + tlen)
                return (cs, ce, delta, "dedent")

        if multiline_midline_fallback is not None:
            return multiline_midline_fallback

        # 4. Unique blank-line-tolerant match (non-empty lines stripped match uniquely)
        targ_ne = [ln.strip() for ln in targ_plain if ln.strip()]
        if len(targ_ne) >= 2:
            ne_matches: list[tuple[int, int, int]] = []
            orig_ne_indices = [i for i, ln in enumerate(orig_plain) if ln.strip()]
            n_ne = len(targ_ne)
            for k in range(len(orig_ne_indices) - n_ne + 1):
                slice_idx = orig_ne_indices[k : k + n_ne]
                if [orig_plain[i].strip() for i in slice_idx] == targ_ne:
                    s_idx = slice_idx[0]
                    e_idx = slice_idx[-1] + 1
                    delta = _min_indent(orig_plain[s_idx:e_idx]) - targ_min_ind
                    ne_matches.append((s_idx, e_idx, delta))
            if len(ne_matches) == 1:
                s_idx, e_idx, delta = ne_matches[0]
                cs, ce = _line_span_to_chars(s_idx, e_idx)
                return (cs, ce, delta, "blank-tolerant")

        # 5. Strip accidental leading line-number prefixes (e.g. `1: code`) from target and retry
        if any(_LINE_NUM_PREFIX_RE.match(ln) for ln in targ_plain):
            stripped_targ = "\n".join(_LINE_NUM_PREFIX_RE.sub("", ln) for ln in targ_plain)
            if norm_targ.endswith("\n"):
                stripped_targ += "\n"
            if stripped_targ != norm_targ and stripped_targ.strip():
                inner = _find_hunk_span(
                    original,
                    stripped_targ,
                    replacement=replacement,
                    is_python=is_python,
                    enable_fuzzy=enable_fuzzy,
                )
                if inner is not None:
                    cs, ce, delta, inner_mode = inner
                    return (cs, ce, delta, f"line-prefix:{inner_mode}")

        if not enable_fuzzy:
            return None

        # 6a. Unique AST function/method replacement (.py files)
        if is_python and targ_ne and replacement:
            m_t = _DEF_HEADER_RE.match(targ_ne[0])
            m_r = _DEF_HEADER_RE.match(replacement.lstrip())
            if m_t and m_r and m_t.group(1) == m_r.group(1):
                fname = m_t.group(1)
                try:
                    tree = ast.parse(norm_orig)
                except SyntaxError:
                    tree = None
                if tree is not None:
                    fn_nodes = [
                        n
                        for n in ast.walk(tree)
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and n.name == fname
                        and getattr(n, "end_lineno", None) is not None
                    ]
                    if len(fn_nodes) == 1:
                        fn_n = fn_nodes[0]
                        s_idx = fn_n.lineno - 1
                        e_idx = int(fn_n.end_lineno)  # type: ignore[arg-type]
                        fn_ne = [ln.strip() for ln in orig_plain[s_idx:e_idx] if ln.strip()]
                        if fn_ne and fn_ne[-1] == targ_ne[-1]:
                            cs, ce = _line_span_to_chars(s_idx, e_idx)
                            delta = fn_n.col_offset - targ_min_ind
                            return (cs, ce, delta, "ast-func")

        # 6b. Anchor-bounded high-similarity fuzzy block match (>= 3 non-empty lines, ratio >= 0.78)
        if len(targ_ne) >= 3:
            first_anchor = targ_ne[0]
            last_anchor = targ_ne[-1]
            start_hits = [i for i, ln in enumerate(orig_plain) if ln.strip() == first_anchor]
            fuzzy_cands: list[tuple[float, int, int, int]] = []
            for s_idx in start_hits:
                lo_e = max(s_idx + 2, s_idx + tlen - 3)
                hi_e = min(len(orig_plain), s_idx + tlen + 3)
                for e_idx in range(lo_e, hi_e + 1):
                    if orig_plain[e_idx - 1].strip() != last_anchor:
                        continue
                    cand_ne = [ln.strip() for ln in orig_plain[s_idx:e_idx] if ln.strip()]
                    if len(cand_ne) < 2:
                        continue
                    ratio = difflib.SequenceMatcher(None, "\n".join(targ_ne), "\n".join(cand_ne)).ratio()
                    if ratio >= 0.78:
                        delta = _min_indent(orig_plain[s_idx:e_idx]) - targ_min_ind
                        fuzzy_cands.append((ratio, s_idx, e_idx, delta))
            if len(fuzzy_cands) == 1:
                _, s_idx, e_idx, delta = fuzzy_cands[0]
                cs, ce = _line_span_to_chars(s_idx, e_idx)
                return (cs, ce, delta, "anchor-fuzzy")

        return None

    def _format_miss_error(clean_path: str, p: Path, original: str, target: str) -> str:
        lines = original.replace("\r\n", "\n").splitlines()
        if p not in read_files_seen and len(lines) <= 260:
            numbered = "\n".join(f"  {i + 1}: {lines[i]}" for i in range(len(lines)))
            read_files_seen.add(p)
            return (
                f"Error: target snippet not found in '{clean_path}' (file not read yet in this session). "
                f"Full numbered file ({len(lines)} lines):\n{numbered}"
            )
        return f"Error: target snippet not found in '{clean_path}'." + _closest_lines(original, target, window=30)

    # 3b. Atomic single-file edit_file(path, target?, replacement?, edits?)
    def edit_file(
        path: str,
        target: str = "",
        replacement: str = "",
        edits: list[dict[str, Any]] | None = None,
    ) -> str:
        clean_path = (path or "").strip()
        if not clean_path:
            return "Error: missing `path` in `edit_file`."
        p = _resolve_path(ws, clean_path, allow_basename_search=enable_harness_enhancements)
        if not _is_within_workspace(ws, p):
            return f"Blocked ({clean_path}): path outside workspace."
        if _is_secret_file(p):
            return f"Blocked ({clean_path}): cannot modify secret env files."
        tamper_msg = _verifier_tamper_block_msg(p, clean_path)
        if tamper_msg is not None:
            return tamper_msg
        if not p.is_file():
            return f"Error: file '{clean_path}' does not exist (use `write_file` to create new files)."

        original = p.read_text(encoding="utf-8", errors="replace")
        has_crlf = "\r\n" in original
        norm_orig = original.replace("\r\n", "\n")

        if edits:
            if not isinstance(edits, list):
                return f"Error ({clean_path}): `edits` must be a non-empty list of {{target, replacement}} objects."
            hunks = edits
        else:
            if edits is not None and not isinstance(edits, list):
                return f"Error ({clean_path}): `edits` must be a non-empty list of {{target, replacement}} objects."
            if not target:
                return f"Error ({clean_path}): provide `target` + `replacement` (or `edits[]`). Use `write_file` to create/overwrite."
            hunks = [{"target": target, "replacement": replacement}]

        # Resolve ALL hunks atomically against the original unmutated text first!
        resolved: list[tuple[int, int, str, str, str]] = []
        for idx_h, h in enumerate(hunks):
            if not isinstance(h, dict):
                return f"Error ({clean_path}): hunk #{idx_h + 1} is not an object. No changes written."
            ht = str(h.get("target") or "")
            hr = str(h.get("replacement") or "")
            span = _find_hunk_span(
                original,
                ht,
                replacement=hr,
                is_python=(p.suffix.lower() == ".py"),
                enable_fuzzy=enable_harness_enhancements,
            )
            if span is None:
                misses = consecutive_edit_misses.get(p, 0) + 1
                consecutive_edit_misses[p] = misses
                orig_lines_list = norm_orig.splitlines()
                orig_line_count = len(orig_lines_list)
                is_seed_test_py = p.resolve() in initial_seed_test_files
                was_already_seen = p in read_files_seen
                miss_body = _format_miss_error(clean_path, p, original, ht)
                extra_full_view = ""
                if enable_harness_enhancements and was_already_seen and orig_line_count <= 90 and misses >= 1:
                    numbered_all = "\n".join(f"  {i + 1}: {orig_lines_list[i]}" for i in range(orig_line_count))
                    extra_full_view = f"\nFull numbered file ({orig_line_count} lines):\n{numbered_all}"
                if (
                    enable_harness_enhancements
                    and not is_seed_test_py
                    and orig_line_count <= 120
                    and misses >= 1
                ):
                    unlock_hint = (
                        f"\n[Fast Recovery: '{clean_path}' is only {orig_line_count} lines—"
                        f"call write_file(path='{clean_path}', content=..., overwrite=True) "
                        f"with the complete updated file to finish cleanly in 1 turn.]"
                    )
                elif misses >= 2:
                    unlock_hint = (
                        "\n[Recovery Hint: 2 consecutive edit_file misses on this file—copy exact numbered lines above "
                        "or call write_file(..., overwrite=True) to write the updated module cleanly in one shot.]"
                    )
                else:
                    unlock_hint = ""
                return (
                    f"Atomic rollback ({clean_path}): hunk #{idx_h + 1} failed to match; ZERO changes written.\n"
                    + miss_body
                    + extra_full_view
                    + unlock_hint
                )
            cs, ce, delta_indent, mode = span
            if enable_harness_enhancements and p.suffix.lower() == ".py":
                ht_clean = ht.replace("\r\n", "\n").strip("\n")
                hr_clean = hr.replace("\r\n", "\n")
                if "\n" not in ht_clean and "\n" in hr_clean.strip("\n"):
                    m_ls = norm_orig.rfind("\n", 0, cs) + 1
                    m_le = norm_orig.find("\n", cs)
                    m_line = norm_orig[m_ls : (m_le if m_le != -1 else len(norm_orig))]
                    matched_k = len(m_line) - len(m_line.lstrip(" "))
                    if matched_k > 0 and any(_TOP_MODULE_STMT_RE.match(rl) for rl in hr_clean.splitlines()):
                        consecutive_edit_misses[p] = consecutive_edit_misses.get(p, 0) + 1
                        orig_lc = len(norm_orig.splitlines())
                        is_tpy = p.resolve() in initial_seed_test_files
                        fast_rec = (
                            f"\n[Fast Recovery: '{clean_path}' is only {orig_lc} lines—"
                            f"call write_file(path='{clean_path}', content=..., overwrite=True) "
                            f"with the complete updated file to finish cleanly in 1 turn.]"
                            if (not is_tpy and orig_lc <= 120)
                            else f" Include the entire function in `target` or call `write_file(path='{clean_path}', content=..., overwrite=True)`."
                        )
                        return (
                            f"Error ({clean_path}): single-line inner target (indented {matched_k} spaces) cannot be "
                            f"replaced with top-level imports or function/class headers (would nest module code inside an indented block). "
                            f"Disk file was NOT modified.{fast_rec}"
                        )
            repl_raw = hr.replace("\r\n", "\n")
            inner_mode = mode
            if mode.startswith("line-prefix:"):
                inner_mode = mode.split(":", 1)[1]
                repl_lines = repl_raw.splitlines()
                non_empty_repl = [ln for ln in repl_lines if ln.strip()]
                if non_empty_repl and all(_LINE_NUM_PREFIX_RE.match(ln) for ln in non_empty_repl):
                    repl_raw = "\n".join(_LINE_NUM_PREFIX_RE.sub("", ln) for ln in repl_lines)
                    if hr.endswith("\n"):
                        repl_raw += "\n"
            if inner_mode == "midline-indent":
                repl_shifted = _apply_midline_indent(repl_raw, delta_indent)
                repl_raw = repl_shifted
            elif inner_mode in ("dedent", "blank-tolerant", "ast-func", "anchor-fuzzy") and delta_indent != 0:
                repl_shifted = _shift_indent(repl_raw, delta_indent)
            else:
                repl_shifted = repl_raw
            resolved.append((cs, ce, repl_shifted, repl_raw, mode))

        # Reject overlapping hunks before mutating anything
        resolved.sort(key=lambda item: item[0])
        for a, b in zip(resolved, resolved[1:]):
            if a[1] > b[0]:
                return f"Atomic rollback ({clean_path}): overlapping hunks detected; ZERO changes written."

        # Apply from end to start so earlier offsets remain exact
        proposed_shifted = norm_orig
        proposed_raw = norm_orig
        has_shift_diff = False
        for cs, ce, repl_shifted, repl_raw, _ in reversed(resolved):
            proposed_shifted = proposed_shifted[:cs] + repl_shifted + proposed_shifted[ce:]
            proposed_raw = proposed_raw[:cs] + repl_raw + proposed_raw[ce:]
            if repl_shifted != repl_raw:
                has_shift_diff = True

        # In-memory Python ast.parse() syntax firewall before touching disk.
        # If signed-delta shifting differs from raw replacement and raw parses cleanly,
        # prefer raw replacement directly (handles target line-1 indent omissions).
        proposed = proposed_shifted
        used_raw_variant = False
        if p.suffix.lower() == ".py" and has_shift_diff:
            if _check_python_syntax(p, proposed_raw, allow_existing_invalid=True) is None:
                proposed = proposed_raw
                used_raw_variant = True
        proposed, syn_err = _sanitize_line_prefixes_if_syntax_error(p, proposed, allow_existing_invalid=True)
        if syn_err:
            consecutive_edit_misses[p] = consecutive_edit_misses.get(p, 0) + 1
            orig_lc_syn = len(norm_orig.splitlines())
            if enable_harness_enhancements and (p.resolve() not in initial_seed_test_files) and orig_lc_syn <= 120:
                syn_err = (
                    syn_err
                    + f"\n[Fast Recovery: '{clean_path}' is only {orig_lc_syn} lines—"
                    f"call write_file(path='{clean_path}', content=..., overwrite=True) "
                    f"with the complete updated file to finish cleanly in 1 turn.]"
                )
            return syn_err

        auto_healed_dup = False
        auto_healed_tail = False
        if enable_harness_enhancements and p.suffix.lower() == ".py":
            ep_err = _check_python_entrypoint_typo(p, proposed)
            if ep_err:
                return ep_err
            try:
                orig_tree = ast.parse(norm_orig, filename=p.name)
                prop_tree = ast.parse(proposed, filename=p.name)
            except SyntaxError:
                orig_tree = None
                prop_tree = None
            if orig_tree is not None and prop_tree is not None:
                nested_same = _find_new_nested_same_name_defs(orig_tree, prop_tree)
                if nested_same:
                    consecutive_edit_misses[p] = consecutive_edit_misses.get(p, 0) + 1
                    orig_lc = len(norm_orig.splitlines())
                    is_tpy = p.resolve() in initial_seed_test_files
                    fast_rec = (
                        f"\n[Fast Recovery: '{clean_path}' is only {orig_lc} lines—"
                        f"call write_file(path='{clean_path}', content=..., overwrite=True) "
                        f"with the complete updated file to finish cleanly in 1 turn.]"
                        if (not is_tpy and orig_lc <= 120)
                        else f" Include the entire function in `target` or call `write_file(path='{clean_path}', content=..., overwrite=True)`."
                    )
                    return (
                        f"Error ({clean_path}): edit would nest function(s) ({', '.join(nested_same)}) inside an enclosing "
                        f"function of the exact same name; Disk file was NOT modified.{fast_rec}"
                    )
                orig_dead = _check_unreachable_code(orig_tree)
                prop_dead = _check_unreachable_code(prop_tree)
                if orig_dead is None and prop_dead is not None:
                    if len(resolved) == 1:
                        cs0_d, ce0_d, repl_sh0_d, repl_rw0_d, _ = resolved[0]
                        chosen_repl_d = repl_rw0_d if used_raw_variant else repl_sh0_d
                        orig_lines_ke_d = norm_orig.splitlines(keepends=True)
                        orig_offs_d: list[int] = []
                        acc_d = 0
                        for ln_d in orig_lines_ke_d:
                            orig_offs_d.append(acc_d)
                            acc_d += len(ln_d)
                        orig_offs_d.append(acc_d)
                        enclosing_matches: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
                        for s_d in orig_tree.body:
                            if not isinstance(s_d, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                continue
                            if getattr(s_d, "end_lineno", None) is None:
                                continue
                            s_ln_d = min([s_d.lineno, *(dec.lineno for dec in s_d.decorator_list)])
                            s_ch_d = orig_offs_d[s_ln_d - 1]
                            e_ch_d = orig_offs_d[int(s_d.end_lineno)]  # type: ignore[arg-type]
                            if s_ch_d <= cs0_d < e_ch_d and ce0_d < e_ch_d:
                                enclosing_matches.append(s_d)
                        if len(enclosing_matches) == 1:
                            enc_node = enclosing_matches[0]
                            enc_end_ch = orig_offs_d[int(enc_node.end_lineno)]  # type: ignore[arg-type]
                            has_intervening = False
                            for other_d in orig_tree.body:
                                if other_d is enc_node or not isinstance(
                                    other_d, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                                ):
                                    continue
                                if getattr(other_d, "end_lineno", None) is None:
                                    continue
                                o_s_ln_d = min([other_d.lineno, *(dec.lineno for dec in other_d.decorator_list)])
                                o_s_ch_d = orig_offs_d[o_s_ln_d - 1]
                                o_e_ch_d = orig_offs_d[int(other_d.end_lineno)]  # type: ignore[arg-type]
                                if o_s_ch_d < enc_end_ch and o_e_ch_d > ce0_d:
                                    has_intervening = True
                                    break
                            if not has_intervening:
                                heal_end_d = enc_end_ch
                                if (
                                    not chosen_repl_d.endswith("\n")
                                    and heal_end_d > cs0_d
                                    and norm_orig[heal_end_d - 1] == "\n"
                                ):
                                    heal_end_d -= 1
                                healed_tail = norm_orig[:cs0_d] + chosen_repl_d + norm_orig[heal_end_d:]
                                healed_tail, ht_syn_err = _sanitize_line_prefixes_if_syntax_error(
                                    p, healed_tail, allow_existing_invalid=True
                                )
                                if ht_syn_err is None and _check_python_entrypoint_typo(p, healed_tail) is None:
                                    try:
                                        healed_tail_tree = ast.parse(healed_tail, filename=p.name)
                                    except SyntaxError:
                                        healed_tail_tree = None
                                    if (
                                        healed_tail_tree is not None
                                        and _check_unreachable_code(healed_tail_tree) is None
                                        and not _find_new_duplicate_defs(orig_tree, healed_tail_tree)
                                        and not _find_new_nested_same_name_defs(orig_tree, healed_tail_tree)
                                    ):
                                        proposed = healed_tail
                                        prop_tree = healed_tail_tree
                                        prop_dead = None
                                        auto_healed_tail = True
                    if orig_dead is None and prop_dead is not None:
                        consecutive_edit_misses[p] = consecutive_edit_misses.get(p, 0) + 1
                        orig_lc = len(norm_orig.splitlines())
                        is_tpy = p.resolve() in initial_seed_test_files
                        fast_rec = (
                            f"\n[Fast Recovery: '{clean_path}' is only {orig_lc} lines—"
                            f"call write_file(path='{clean_path}', content=..., overwrite=True) "
                            f"with the complete updated file to finish cleanly in 1 turn.]"
                            if (not is_tpy and orig_lc <= 120)
                            else f" Include the entire function in `target` or call `write_file(path='{clean_path}', content=..., overwrite=True)`."
                        )
                        return (
                            f"Error ({clean_path}): edit introduces unreachable dead code "
                            f"({prop_dead}); Disk file was NOT modified.{fast_rec}"
                        )
                new_dups = _find_new_duplicate_defs(orig_tree, prop_tree)
                if new_dups:
                    if len(resolved) == 1 and len(new_dups) == 1 and "." not in new_dups[0]:
                        dup_name = new_dups[0]
                        cs0, ce0, repl_sh0, repl_rw0, _ = resolved[0]
                        chosen_repl = repl_rw0 if used_raw_variant else repl_sh0
                        orig_matches = [
                            s
                            for s in orig_tree.body
                            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                            and not (
                                isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
                                and _is_overload_or_prop_accessor(s)
                            )
                            and s.name == dup_name
                            and getattr(s, "end_lineno", None) is not None
                        ]
                        if len(orig_matches) == 1:
                            orig_node = orig_matches[0]
                            orig_lines_ke = norm_orig.splitlines(keepends=True)
                            orig_offs: list[int] = []
                            acc_o = 0
                            for ln_o in orig_lines_ke:
                                orig_offs.append(acc_o)
                                acc_o += len(ln_o)
                            orig_offs.append(acc_o)
                            orig_node_end_char = orig_offs[int(orig_node.end_lineno)]  # type: ignore[arg-type]
                            if orig_node_end_char > ce0:
                                has_intervening_other_def = False
                                for other in orig_tree.body:
                                    if other is orig_node or not isinstance(
                                        other, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                                    ):
                                        continue
                                    if other.name == dup_name or getattr(other, "end_lineno", None) is None:
                                        continue
                                    o_start_ln = min(
                                        [other.lineno, *(d.lineno for d in other.decorator_list)]
                                    )
                                    o_start_ch = orig_offs[o_start_ln - 1]
                                    o_end_ch = orig_offs[int(other.end_lineno)]  # type: ignore[arg-type]
                                    if o_start_ch < orig_node_end_char and o_end_ch > ce0:
                                        has_intervening_other_def = True
                                        break
                                if not has_intervening_other_def:
                                    heal_end = orig_node_end_char
                                    if (
                                        not chosen_repl.endswith("\n")
                                        and heal_end > cs0
                                        and norm_orig[heal_end - 1] == "\n"
                                    ):
                                        heal_end -= 1
                                    healed_cand = norm_orig[:cs0] + chosen_repl + norm_orig[heal_end:]
                                    healed_cand, heal_syn_err = _sanitize_line_prefixes_if_syntax_error(
                                        p, healed_cand, allow_existing_invalid=True
                                    )
                                    if heal_syn_err is None and _check_python_entrypoint_typo(p, healed_cand) is None:
                                        try:
                                            healed_tree = ast.parse(healed_cand, filename=p.name)
                                        except SyntaxError:
                                            healed_tree = None
                                        if healed_tree is not None and not _find_new_duplicate_defs(
                                            orig_tree, healed_tree
                                        ):
                                            proposed = healed_cand
                                            new_dups = []
                                            auto_healed_dup = True
                    if new_dups:
                        consecutive_edit_misses[p] = consecutive_edit_misses.get(p, 0) + 1
                        dup_names_str = ", ".join(new_dups)
                        return (
                            f"Atomic rollback ({clean_path}): edit would create duplicate shadowed definition(s) "
                            f"({dup_names_str}) in the same scope; ZERO changes written. "
                            f"Include the entire old function/class in `target` or call `write_file(..., overwrite=True)`."
                        )

        final_text = proposed.replace("\n", "\r\n") if has_crlf else proposed
        active_cp = checkpoints or getattr(registry, "checkpoints", None)
        if active_cp is not None:
            active_cp.snapshot_before_write(p)
        p.write_text(final_text, encoding="utf-8")
        read_files_seen.add(p)
        consecutive_edit_misses[p] = 0
        modes = ", ".join(sorted({m for _, _, _, _, m in resolved}))
        if auto_healed_tail:
            modes = f"{modes}+auto-heal-tail"
        if auto_healed_dup:
            modes = f"{modes}+auto-heal-dup"
        msg = f"Updated {p.relative_to(ws).as_posix()} ({len(resolved)} hunk(s), match={modes})."
        hints = _lint_python_ast(ws, p, proposed, prior_text=original) if enable_harness_enhancements else []
        fix_warn = _check_fixture_mutation_warning(p)
        if fix_warn is not None:
            hints.append(fix_warn)
        return f"{msg}\n" + "\n".join(hints) if hints else msg

    registry.register(
        ToolSpec(
            name="edit_file",
            description="Atomic patch of one existing file (syntax-checked).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Existing file path."},
                    "target": {"type": "string", "description": "Exact text to replace."},
                    "replacement": {"type": "string", "description": "Replacement text."},
                    "edits": {
                        "type": "array",
                        "description": "Atomic hunks in same file.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "target": {"type": "string"},
                                "replacement": {"type": "string"},
                            },
                            "required": ["target", "replacement"],
                        },
                    },
                },
                "required": ["path"],
            },
            handler=edit_file,
            group="core",
            read_only=False,
        )
    )

    # 4. Batched async PowerShell command runner (off-loop, null-stdin, process-tree timeout cleanup)
    def _attach_win_job(proc: subprocess.Popen[str]) -> int | None:
        if os.name != "nt":
            return None
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.windll.kernel32
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.AssignProcessToJobObject.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            h_job = k32.CreateJobObjectW(None, None)
            if not h_job:
                return None
            p_handle = int(getattr(proc, "_handle", 0) or 0)
            if not p_handle or not k32.AssignProcessToJobObject(h_job, wintypes.HANDLE(p_handle)):
                k32.CloseHandle(h_job)
                return None
            return int(h_job)
        except Exception:  # noqa: BLE001
            return None

    def _release_win_job(h_job: int | None, *, terminate: bool) -> None:
        if os.name != "nt" or not h_job:
            return
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.windll.kernel32
            if terminate:
                k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
                k32.TerminateJobObject.restype = wintypes.BOOL
                k32.TerminateJobObject(wintypes.HANDLE(h_job), 1)
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            k32.CloseHandle(wintypes.HANDLE(h_job))
        except Exception:  # noqa: BLE001
            pass

    def _kill_proc_tree(proc: subprocess.Popen[str], h_job: int | None = None) -> None:
        if os.name == "nt":
            _release_win_job(h_job, terminate=True)
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=2,
                )
            except Exception:  # noqa: BLE001
                pass
            try:
                proc.kill()
            except OSError:
                pass
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass

    def _exec_subcommand_sync(
        args: list[str],
        sub_label: str,
        cwd_str: str,
        env_map: dict[str, str],
        eff_timeout: int,
        raw_timeout: int,
    ) -> tuple[str, bool]:
        popen_kw: dict[str, Any] = {
            "cwd": cwd_str,
            "env": env_map,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "shell": False,
        }
        if os.name == "nt":
            popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kw["start_new_session"] = True

        proc: subprocess.Popen[str] | None = None
        h_job: int | None = None
        job_released = False
        try:
            proc = subprocess.Popen(args, **popen_kw)
            h_job = _attach_win_job(proc)
            out_s, err_s = proc.communicate(timeout=eff_timeout)
            combined = (out_s or "") + (f"\n[stderr]\n{err_s}" if err_s else "")
            combined = scrubber.redact_text(combined.strip())
            if len(combined) > _MAX_CMD_OUTPUT_CHARS:
                combined = combined[:_MAX_CMD_OUTPUT_CHARS] + "\n... [truncated]"
            rc = proc.returncode if proc.returncode is not None else 0
            return f"$ {sub_label}\n[exit={rc}]\n{combined}", (rc == 0)
        except subprocess.TimeoutExpired:
            if proc is not None:
                _kill_proc_tree(proc, h_job)
                job_released = True
                try:
                    proc.communicate(timeout=1)
                except Exception:  # noqa: BLE001
                    pass
            return f"$ {sub_label}\n[exit=TIMEOUT after {raw_timeout}s]", False
        except OSError as exc:
            if proc is not None:
                _kill_proc_tree(proc, h_job)
                job_released = True
            return f"$ {sub_label}\n[exit=ERROR] {exc}", False
        finally:
            if not job_released:
                _release_win_job(h_job, terminate=False)
            if proc is not None and proc.poll() is not None:
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass

    async def run_command(commands: list[str], timeout_sec: int = 30) -> str:
        results: list[str] = []
        shell = "powershell" if os.name == "nt" else (shutil.which("bash") or "sh")
        child_env = _build_scrubbed_env(ws, scrubber)
        eff_timeout = max(1, min(int(timeout_sec), 120))
        for cmd in commands:
            if sandbox_mode:
                block_reason = _check_sandbox_command(cmd, ws)
                if block_reason:
                    results.append(f"$ {cmd}\n[exit=BLOCKED]\n{block_reason}")
                    continue
            sub_cmds = _split_ps_and_chains(cmd) if os.name == "nt" else [cmd]
            for sub in sub_cmds:
                exec_cmd = _normalize_win_python(sub)
                direct_argv = _try_direct_python_argv(exec_cmd)
                if direct_argv is not None:
                    args = direct_argv
                else:
                    args = [shell, "-NoProfile", "-Command", exec_cmd] if os.name == "nt" else [shell, "-c", exec_cmd]
                try:
                    formatted, ok = await asyncio.wait_for(
                        asyncio.to_thread(
                            _exec_subcommand_sync,
                            args,
                            sub,
                            str(ws),
                            child_env,
                            eff_timeout,
                            timeout_sec,
                        ),
                        timeout=float(eff_timeout) + 3.0,
                    )
                except asyncio.TimeoutError:
                    formatted, ok = f"$ {sub}\n[exit=TIMEOUT after {timeout_sec}s]", False
                results.append(formatted)
                if not ok:
                    break
        return "\n\n".join(results) if results else "No commands provided."

    registry.register(
        ToolSpec(
            name="run_command",
            description="Run shell commands in batch (PowerShell on Windows, bash/sh on POSIX).",
            parameters={
                "type": "object",
                "properties": {
                    "commands": {"type": "array", "items": {"type": "string"}, "description": "Commands."},
                    "timeout_sec": {"type": "integer", "description": "Timeout s."},
                },
                "required": ["commands"],
            },
            handler=run_command,
            group="core",
            read_only=False,
        )
    )

    # 5. Re-expand folded observations on demand
    def expand_observation(cache_id: str) -> str:
        obs = obs_cache.get(cache_id)
        if obs is None:
            return f"Error: observation '{cache_id}' not found in cache."
        return scrubber.redact_text(obs.raw_content)

    registry.register(
        ToolSpec(
            name="expand_observation",
            description="Retrieve the full raw output of a previously folded observation by its cache ID (e.g., obs_001).",
            parameters={
                "type": "object",
                "properties": {"cache_id": {"type": "string"}},
                "required": ["cache_id"],
            },
            handler=expand_observation,
            group="core",
            read_only=True,
        )
    )

    # 6. Lazy capability group loader
    def load_capability_group(group_name: str) -> str:
        if group_name == "list":
            groups = registry.available_groups()
            lines = [f"- {g}: {', '.join(names)}" for g, names in sorted(groups.items())]
            return "Available capability groups:\n" + "\n".join(lines)
        mounted = registry.mount_group(group_name)
        if not mounted:
            return f"Error: capability group '{group_name}' not found. Available: {sorted(registry.available_groups().keys())}"
        return f"Mounted capability group '{group_name}': {', '.join(mounted)}"

    registry.register(
        ToolSpec(
            name="load_capability_group",
            description="Lazily load an optional tool capability group (pass 'list' to view available groups).",
            parameters={
                "type": "object",
                "properties": {"group_name": {"type": "string"}},
                "required": ["group_name"],
            },
            handler=load_capability_group,
            group="core",
            read_only=True,
        )
    )

    # 7. Guarded web search
    async def web_search(query: str, max_results: int = 5) -> str:
        return scrubber.redact_text(await active_web_client.web_search(query, max_results=max_results))

    registry.register(
        ToolSpec(
            name="web_search",
            description="Safe blacklist-filtered web search.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Query."},
                    "max_results": {"type": "integer", "description": "Max results."},
                },
                "required": ["query"],
            },
            handler=web_search,
            group="web",
            read_only=True,
        )
    )

    # 8. Guarded web fetch (GET-only, redirect-validated, injection-sanitized)
    async def web_fetch(url: str, max_chars: int = 4_000) -> str:
        try:
            text = await active_web_client.web_fetch(url, max_chars=max_chars)
            return scrubber.redact_text(text)
        except WebFirewallError as exc:
            return f"Blocked: {exc}"

    registry.register(
        ToolSpec(
            name="web_fetch",
            description="GET-fetch safe URL as compact clean text.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL."},
                    "max_chars": {"type": "integer", "description": "Max chars."},
                },
                "required": ["url"],
            },
            handler=web_fetch,
            group="web",
            read_only=True,
        )
    )

    # 9. Step completion tool (signals disposable Executor scratchpad teardown)
    def finish_step(
        summary: str,
        facts_learned: list[str] | None = None,
        pitfalls: list[str] | None = None,
        artifacts: list[str] | None = None,
    ) -> str:
        _ = (facts_learned, pitfalls, artifacts)
        return f"STEP_FINISHED: {summary}"

    registry.register(
        ToolSpec(
            name="finish_step",
            description="Complete the current step with a compact structured receipt (<250 tokens).",
            parameters={
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Concise summary of what was accomplished and verified."},
                    "facts_learned": {"type": "array", "items": {"type": "string"}},
                    "pitfalls": {"type": "array", "items": {"type": "string"}},
                    "artifacts": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["summary"],
            },
            handler=finish_step,
            group="core",
            read_only=True,
        )
    )
