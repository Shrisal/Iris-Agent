"""Zero-Turn Workspace X-Ray: file map, CLI value hints, test-cmd, encoding badges & Hot-File Preload."""

from __future__ import annotations

import ast
import csv
import os
import re
from pathlib import Path

_SKIP_DIRS = {".git", ".venv", "__pycache__", ".harness_data", "ENVs", ".sandbox_tmp", "node_modules", ".pytest_cache"}
_SYMBOL_RE = re.compile(r"^(?:class|def|async\s+def)\s+([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)
_CLI_FLAG_VAL_RE = re.compile(r"""['"](--[a-zA-Z][a-zA-Z0-9_-]{1,28}(?:=[A-Za-z0-9_.-]+)?)['"]""")
_SUBCMD_RE = re.compile(r"""add_parser\(\s*['"]([a-zA-Z][a-zA-Z0-9_-]{1,24})['"]""")
_CHOICES_RE = re.compile(r"""choices\s*=\s*\[([^\]]+)\]""")
_LOG_ANOMALY_RE = re.compile(r"\b(?:ERROR|CRITICAL|FAIL|Exception|Traceback)\b")
_DATA_SUFFIXES = {".csv", ".json", ".tsv", ".cfg"}
_HDR_PREVIEW_SUFFIXES = {".csv", ".tsv", ".cfg"}


def decode_text_smart(raw_bytes: bytes) -> tuple[str, bool]:
    """Decode bytes strictly as UTF-8(-SIG), falling back to cp1252/latin-1.

    Returns `(text, is_non_utf8)`.
    """
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        try:
            return raw_bytes.decode("utf-8-sig"), False
        except UnicodeDecodeError:
            pass
    else:
        try:
            return raw_bytes.decode("utf-8"), False
        except UnicodeDecodeError:
            pass
    try:
        return raw_bytes.decode("cp1252"), True
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1", errors="replace"), True


def _is_secret(path: Path) -> bool:
    low = path.name.lower()
    return low == ".env" or low.startswith(".env.") or path.parent.name.lower() == "envs"


def _format_default(node: ast.expr) -> str:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            val = repr(node.value)
            return val if len(val) <= 10 else "'...'"
        return repr(node.value)
    if isinstance(node, ast.Name):
        return node.id[:10]
    if isinstance(node, ast.List) and not node.elts:
        return "[]"
    if isinstance(node, ast.Dict) and not node.keys:
        return "{}"
    if isinstance(node, ast.Tuple) and not node.elts:
        return "()"
    return "..."


def _format_func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = node.args
    pos_args = list(args.posonlyargs) + list(args.args)
    if pos_args and pos_args[0].arg in ("self", "cls"):
        pos_args = pos_args[1:]
    n_pos = len(pos_args)
    defaults = list(args.defaults)
    def_offset = n_pos - len(defaults)
    parts: list[str] = []
    for idx, a in enumerate(pos_args):
        if idx >= def_offset:
            parts.append(f"{a.arg}={_format_default(defaults[idx - def_offset])}")
        else:
            parts.append(a.arg)
    if args.vararg:
        parts.append(f"*{args.vararg.arg}")
    for ka, kd in zip(args.kwonlyargs, args.kw_defaults):
        if kd is not None:
            parts.append(f"{ka.arg}={_format_default(kd)}")
        else:
            parts.append(ka.arg)
    if args.kwarg:
        parts.append(f"**{args.kwarg.arg}")
    sig = f"{node.name}({', '.join(parts)})"
    if len(sig) > 48:
        sig = sig[:45] + "...)"
    return sig


def extract_python_signatures(text: str, limit: int = 6) -> list[str]:
    """Extract compact AST function/class signatures; regex fallback on SyntaxError."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _SYMBOL_RE.findall(text)[:limit]

    sigs: list[str] = []
    for node in tree.body:
        if len(sigs) >= limit:
            break
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sigs.append(_format_func_sig(node))
        elif isinstance(node, ast.ClassDef):
            methods = [
                m.name
                for m in node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("_")
            ][:3]
            if methods:
                sigs.append(f"class {node.name}({', '.join(methods)})")
            else:
                sigs.append(f"class {node.name}")
    return sigs


def _extract_cli_hints(text: str) -> list[str]:
    """Extract CLI flags and literal values/choices; warn to read script if value is non-obvious."""
    hints: list[str] = []
    for fl in _CLI_FLAG_VAL_RE.findall(text):
        if fl not in hints:
            hints.append(fl)
        if len(hints) >= 6:
            break
    subcmds: list[str] = []
    for sc in _SUBCMD_RE.findall(text):
        if sc not in subcmds:
            subcmds.append(sc)
        if len(subcmds) >= 5:
            break
    if not hints and not subcmds:
        return []
    out_parts: list[str] = []
    if subcmds:
        out_parts.append(f"subcmds: {', '.join(subcmds)}")
    if hints:
        choices = _CHOICES_RE.findall(text)
        if choices:
            clean_c = choices[0].replace('"', "'").replace(" ", "")[:50]
            out_parts.append(f"{', '.join(hints)} (choices: {clean_c})")
        elif any("=" not in h for h in hints):
            out_parts.append(f"{', '.join(hints)} (read script for valid values)")
        else:
            out_parts.append(", ".join(hints))
    return out_parts


def _is_finite_number(tok: str) -> bool:
    s = tok.strip()
    if not s:
        return False
    try:
        val = float(s)
        return not (val != val or val in (float("inf"), float("-inf")))
    except ValueError:
        return False


def _build_tabular_preview(lines: list[str], suf: str) -> str:
    """Build `<1ms` `(hdr: ... | edge_rows: ...)` digest for `<=64KB` CSV/TSV files."""
    ne_lines = [ln.strip("\r\n") for ln in lines if ln.strip()]
    if not ne_lines:
        return ""
    hdr = ne_lines[0].strip()
    if suf not in (".csv", ".tsv") or len(ne_lines) <= 1:
        return f" (hdr: {hdr[:80]})"

    delim = "\t" if suf == ".tsv" else ","

    def _split_row(raw_ln: str) -> list[str]:
        try:
            return next(csv.reader([raw_ln], delimiter=delim))
        except csv.Error:
            return raw_ln.split(delim)

    hdr_cells = _split_row(ne_lines[0])
    r2_cells = _split_row(ne_lines[1])
    numeric_cols = {idx for idx, c in enumerate(r2_cells) if _is_finite_number(c)}

    def _col_label(idx: int) -> str:
        if idx < len(hdr_cells) and hdr_cells[idx].strip():
            return hdr_cells[idx].strip()[:16]
        return f"col{idx}"

    b_leading_empty: list[tuple[str, str]] = []
    b_negative: list[tuple[str, str]] = []
    b_other_empty_or_len: list[tuple[str, str]] = []
    b_type_mismatch: list[tuple[str, str]] = []

    for raw_ln in ne_lines[1:]:
        disp = raw_ln.strip()
        cells = _split_row(raw_ln)
        if cells and cells[0].strip() == "":
            b_leading_empty.append((disp, f'"{disp[:26]}" [empty {_col_label(0)}!]'))
            continue

        neg_idx = next(
            (k for k, c in enumerate(cells) if _is_finite_number(c) and float(c.strip()) < 0),
            None,
        )
        if neg_idx is not None:
            b_negative.append((disp, f'"{disp[:26]}" [neg {_col_label(neg_idx)}]'))
            continue

        empty_idx = next((k for k, c in enumerate(cells) if c.strip() == ""), None)
        if empty_idx is not None:
            b_other_empty_or_len.append((disp, f'"{disp[:26]}" [empty {_col_label(empty_idx)}]'))
            continue
        if len(cells) != len(hdr_cells):
            b_other_empty_or_len.append((disp, f'"{disp[:26]}" [col_count={len(cells)}]'))
            continue

        bad_num_idx = next(
            (
                k
                for k in sorted(numeric_cols)
                if k < len(cells) and cells[k].strip() != "" and not _is_finite_number(cells[k])
            ),
            None,
        )
        if bad_num_idx is not None:
            b_type_mismatch.append((disp, f'"{disp[:26]}" [bad {_col_label(bad_num_idx)}]'))

    buckets = (b_leading_empty, b_negative, b_other_empty_or_len, b_type_mismatch)
    picked: list[tuple[str, str]] = []
    seen_disp: set[str] = set()
    for b in buckets:
        for row_disp, row_lbl in b:
            if row_disp not in seen_disp:
                seen_disp.add(row_disp)
                picked.append((row_disp, row_lbl))
                break
        if len(picked) >= 3:
            break
    if len(picked) < 3:
        for b in buckets:
            for row_disp, row_lbl in b:
                if row_disp not in seen_disp:
                    seen_disp.add(row_disp)
                    picked.append((row_disp, row_lbl))
                    if len(picked) >= 3:
                        break
            if len(picked) >= 3:
                break

    if not picked:
        return f" (hdr: {hdr[:80]})"

    inner = f"hdr: {hdr[:50]} | edge_rows: {'; '.join(lbl for _, lbl in picked)}"
    if len(inner) + 2 > 165:
        inner = inner[:160] + "..."
    return f" ({inner})"


def build_workspace_xray_with_preload(
    workspace_dir: Path,
    *,
    hot_files: list[str] | None = None,
    max_files: int = 60,
    max_chars: int = 1_200,
    preload_max_lines: int = 130,
) -> tuple[str, list[Path]]:
    """Return `(xray_text, preloaded_paths)` with optional Zero-Turn Hot-File Preload."""
    ws = Path(workspace_dir).resolve()
    if not ws.is_dir():
        return "", []

    active_entries: list[tuple[str, str]] = []
    test_files: list[str] = []
    legacy_count = 0
    init_count = 0
    short_names: list[str] = []
    log_anomalies: list[str] = []
    has_log = False
    has_unittest = False
    seen_files = 0
    primary_py_files: list[tuple[str, Path, list[str]]] = []

    for dirpath, dirnames, filenames in os.walk(ws):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for fname in sorted(filenames):
            if seen_files >= max_files:
                break
            fp = Path(dirpath) / fname
            if _is_secret(fp) or fname.startswith(".hermes_"):
                continue
            try:
                size = fp.stat().st_size
                if size > 2_000_000:
                    continue
                rel = fp.relative_to(ws).as_posix()
                raw_bytes = fp.read_bytes()
            except OSError:
                continue

            seen_files += 1
            text, is_non_utf8 = decode_text_smart(raw_bytes)
            lines = text.splitlines()
            line_count = len(lines)
            suf = fp.suffix.lower()

            badges: list[str] = []
            if is_non_utf8:
                badges.append("NON-UTF8: CP1252/LATIN-1 -> read fallback, write UTF-8")
            if suf in _DATA_SUFFIXES:
                if raw_bytes.startswith(b"\xef\xbb\xbf"):
                    badges.append("UTF-8-BOM")
                if b"\r\n" in raw_bytes:
                    badges.append("CRLF")
            badge_str = f" [{', '.join(badges)}]" if badges else ""
            hdr_str = ""
            if suf in _HDR_PREVIEW_SUFFIXES and size <= 65_536:
                hdr_str = _build_tabular_preview(lines, suf)

            if suf == ".py":
                if rel.startswith("tests/") and "unittest.TestCase" in text:
                    has_unittest = True
                syms = extract_python_signatures(text, limit=6)
                cli_hints = _extract_cli_hints(text)
                meta_parts: list[str] = []
                if syms:
                    meta_parts.append(", ".join(syms))
                if cli_hints:
                    meta_parts.append("flags: " + ", ".join(cli_hints))
                meta_str = f" [{' | '.join(meta_parts)}]" if meta_parts else ""
                entry = f"  {rel} ({line_count}L){meta_str}"
                if rel.startswith("tests/"):
                    test_files.append(rel)
                elif rel.startswith("legacy/"):
                    legacy_count += 1
                elif fname == "__init__.py":
                    init_count += 1
                else:
                    active_entries.append((rel, entry))
                    primary_py_files.append((rel, fp, lines))
                short_names.append(f"{rel} (flags: {', '.join(cli_hints)})" if cli_hints else rel)
            else:
                entry = f"  {rel} ({line_count}L){badge_str}{hdr_str}"
                if rel.startswith("tests/"):
                    test_files.append(rel)
                elif rel.startswith("legacy/"):
                    legacy_count += 1
                else:
                    active_entries.append((rel, entry))
                short_names.append(f"{rel}{badge_str}{hdr_str}")

            if suf in (".log", ".err"):
                has_log = True
                if len(log_anomalies) < 8:
                    seen_sigs: set[str] = set()
                    for idx, ln in enumerate(lines, 1):
                        if _LOG_ANOMALY_RE.search(ln):
                            sig = ln.strip()[:110]
                            if sig not in seen_sigs:
                                seen_sigs.add(sig)
                                log_anomalies.append(f"  {rel}:{idx}: {sig}")
                                if len(log_anomalies) >= 8:
                                    break
        if seen_files >= max_files:
            break

    if not active_entries and not test_files and not legacy_count and not init_count:
        return "", []

    # Determine hot-file preload candidates using Python source count (ignoring data/fixture files)
    hot_set = {hf.replace("\\", "/").lstrip("./") for hf in (hot_files or [])}
    preload_candidates: list[tuple[str, Path, list[str]]] = []
    if not has_log and 1 <= len(primary_py_files) <= 3:
        if sum(len(it[2]) for it in primary_py_files) <= 220:
            preload_candidates = primary_py_files
    elif len(primary_py_files) > 3 and hot_set:
        matched = [item for item in primary_py_files if item[0] in hot_set]
        if 1 <= len(matched) <= 2 and sum(len(it[2]) for it in matched) <= 140:
            preload_candidates = matched

    effective_max_chars = max(max_chars, 1_800) if seen_files > 18 else max_chars

    if seen_files <= 3 and not has_log:
        parts = [f"[Files: {', '.join(short_names)}]"]
        if has_unittest:
            parts.append('[Test cmd: python -m unittest discover -s tests -p "test_*.py"]')
    else:
        parts = [f"[Workspace X-Ray: {ws.name} ({seen_files} files)]"]
        if has_unittest:
            parts.append('[Test cmd: python -m unittest discover -s tests -p "test_*.py"]')
        if log_anomalies:
            parts.append("[Log Anomaly Index]")
            parts.extend(log_anomalies)

        anomaly_blob = "\n".join(log_anomalies).lower()

        def _entry_priority(item: tuple[str, str]) -> int:
            rel_path = item[0]
            p_obj = Path(rel_path)
            if rel_path in hot_set:
                return 0
            if anomaly_blob and (
                rel_path.lower() in anomaly_blob
                or p_obj.name.lower() in anomaly_blob
                or (len(p_obj.stem) >= 4 and p_obj.stem.lower() in anomaly_blob)
            ):
                return 0
            return 1

        prioritized_entries = [entry for _, entry in sorted(active_entries, key=_entry_priority)]
        parts.extend(prioritized_entries)

        if test_files:
            preview = ", ".join(test_files[:4]) + (", ..." if len(test_files) > 4 else "")
            parts.append(f"  tests/ ({len(test_files)} test file(s): {preview})")
        if legacy_count:
            parts.append(f"  legacy/ ({legacy_count} decoy files omitted)")
        if init_count:
            parts.append(f"  ({init_count} __init__.py files omitted)")

    out = "\n".join(parts)
    if len(out) > effective_max_chars:
        out = out[:effective_max_chars] + "\n  ... [xray truncated]"

    preloaded_paths: list[Path] = []
    if preload_candidates:
        inline_blocks = ["[Hot-File Preload]"]
        for rel, fp, lines in preload_candidates:
            raw_code = "\n".join(lines)
            inline_blocks.append(f"=== {rel} ({len(lines)} lines) ===\n{raw_code}")
            preloaded_paths.append(fp)
        # On small workspaces (<=10 files, no logs), also inline tiny .cfg/.ini/.json configs (<=25L, <=1200 chars)
        if seen_files <= 10 and not has_log:
            cfg_chars = 0
            for rel_c, _ in active_entries:
                p_c = ws / rel_c
                if p_c.suffix.lower() not in (".cfg", ".ini", ".json") or not p_c.is_file():
                    continue
                try:
                    raw_c, _ = decode_text_smart(p_c.read_bytes())
                    lines_c = raw_c.splitlines()
                    if 1 <= len(lines_c) <= 25 and cfg_chars + len(raw_c) <= 1_200:
                        inline_blocks.append(f"=== {rel_c} ({len(lines_c)} lines) ===\n{raw_c.strip()}")
                        cfg_chars += len(raw_c)
                        preloaded_paths.append(p_c.resolve())
                except OSError:
                    continue
        out = out + "\n\n" + "\n".join(inline_blocks)

    return out, preloaded_paths


def build_workspace_xray(workspace_dir: Path, max_files: int = 60, max_chars: int = 1_200) -> str:
    """Backward-compatible wrapper returning X-Ray text only."""
    text, _ = build_workspace_xray_with_preload(workspace_dir, max_files=max_files, max_chars=max_chars)
    return text
