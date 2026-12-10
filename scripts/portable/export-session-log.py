#!/usr/bin/env python3
"""export-session-log.py - Convert a Strata --session-log JSONL file into a Markdown or JSON report.

Usage:
    python export-session-log.py logs/session-20261210.jsonl
    python export-session-log.py --session-log logs/session.jsonl -o report.md
    python export-session-log.py logs/session.jsonl --json -o summary.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from typing import Any


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _md_cell(text: Any) -> str:
    s = str(text if text is not None else "-")
    return s.replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip() or "-"


def _fmt_float(val: float | None, digits: int = 1, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}{suffix}"


def load_session_log(path: str | Path) -> tuple[list[dict[str, Any]], int]:
    """Read a JSONL session log, ignoring blank lines and counting malformed lines gracefully."""
    records: list[dict[str, Any]] = []
    malformed = 0
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if not isinstance(obj, dict):
                malformed += 1
                continue
            records.append(obj)
    return records, malformed


def summarize_records(records: list[dict[str, Any]], malformed_lines: int = 0) -> dict[str, Any]:
    """Compute session totals, weighted/mean throughput, tool breakdown, and error summary."""
    turns = len(records)
    ok_turns = 0
    error_turns = 0
    errors: list[dict[str, Any]] = []

    models: list[str] = []
    seen_models: set[str] = set()
    endpoints: Counter[str] = Counter()

    prompt_total = 0
    cached_total = 0
    output_total = 0
    reasoning_total = 0
    wallclock_total = 0.0
    wallclock_vals: list[float] = []

    pp_vals: list[float] = []
    pp_weighted_num = 0.0
    pp_weighted_den = 0

    decode_vals: list[float] = []
    decode_weighted_num = 0.0
    decode_weighted_den = 0

    ttft_vals: list[float] = []

    draft_accepted_total = 0
    draft_total_sum = 0
    draft_any = False
    draft_pct_vals: list[float] = []

    expert_hit_vals: list[float] = []

    loop_vals: list[float] = []
    loop_weighted_num = 0.0
    loop_weighted_den = 0

    tool_calls_total = 0
    tool_repaired_total = 0
    tool_rejected_total = 0
    tool_rescued_total = 0
    markup_retries_total = 0
    tool_call_counts: Counter[str] = Counter()
    tool_turn_counts: Counter[str] = Counter()

    timestamps: list[str] = []

    for idx, rec in enumerate(records, start=1):
        turn_no = _opt_int(rec.get("turn"))
        if turn_no is None:
            turn_no = idx
        ts = rec.get("ts")
        if isinstance(ts, str) and ts.strip():
            timestamps.append(ts.strip())

        model = rec.get("model")
        if isinstance(model, str) and model.strip() and model.strip() not in seen_models:
            seen_models.add(model.strip())
            models.append(model.strip())

        ep = str(rec.get("endpoint") or "unknown")
        endpoints[ep] += 1

        status = _opt_int(rec.get("http_status"))
        err = rec.get("error")
        err_text = str(err).strip() if err is not None and str(err).strip() else None
        is_err = (status is not None and status != 200) or (err_text is not None)
        if is_err:
            error_turns += 1
            errors.append({
                "turn": turn_no,
                "ts": ts,
                "endpoint": ep,
                "http_status": status,
                "finish_reason": rec.get("finish_reason"),
                "error": err_text or (f"HTTP {status}" if status is not None else "unknown error"),
            })
        else:
            ok_turns += 1

        pt = max(0, _opt_int(rec.get("prompt_tokens")) or 0)
        ct = max(0, _opt_int(rec.get("cached_tokens")) or 0)
        ot = max(0, _opt_int(rec.get("output_tokens")) or 0)
        rt = max(0, _opt_int(rec.get("reasoning_tokens")) or 0)
        prompt_total += pt
        cached_total += ct
        output_total += ot
        reasoning_total += rt

        wc = _opt_float(rec.get("wallclock_s"))
        if wc is not None and wc >= 0:
            wallclock_total += wc
            wallclock_vals.append(wc)

        pp = _opt_float(rec.get("pp_tok_s"))
        if pp is not None and pp > 0:
            pp_vals.append(pp)
            fresh = max(0, pt - ct)
            if fresh > 0:
                pp_weighted_num += pp * fresh
                pp_weighted_den += fresh

        dec = _opt_float(rec.get("decode_tok_s"))
        if dec is not None and dec > 0:
            decode_vals.append(dec)
            if ot > 0:
                decode_weighted_num += dec * ot
                decode_weighted_den += ot

        ttft = _opt_float(rec.get("ttft_s"))
        if ttft is not None and ttft >= 0:
            ttft_vals.append(ttft)

        da = _opt_int(rec.get("draft_accepted"))
        dt = _opt_int(rec.get("draft_total"))
        if da is not None and dt is not None:
            draft_any = True
            draft_accepted_total += max(0, da)
            draft_total_sum += max(0, dt)
        dp = _opt_float(rec.get("draft_acc_pct"))
        if dp is not None:
            draft_pct_vals.append(dp)

        eh = _opt_float(rec.get("expert_hit_pct"))
        if eh is not None:
            expert_hit_vals.append(eh)

        lap = _opt_float(rec.get("loop_avg_passes"))
        if lap is not None and lap > 0:
            loop_vals.append(lap)
            w = ot if ot > 0 else 1
            loop_weighted_num += lap * w
            loop_weighted_den += w

        names_raw = rec.get("tool_names")
        names = [str(n) for n in names_raw if isinstance(n, str) and n] if isinstance(names_raw, list) else []
        tc_count = _opt_int(rec.get("tool_calls_count"))
        if tc_count is None:
            tc_count = len(names)
        tool_calls_total += max(0, tc_count)
        for nm in names:
            tool_call_counts[nm] += 1
        for nm in set(names):
            tool_turn_counts[nm] += 1

        tool_repaired_total += max(0, _opt_int(rec.get("tool_repaired")) or 0)
        tool_rejected_total += max(0, _opt_int(rec.get("tool_rejected")) or 0)
        tool_rescued_total += max(0, _opt_int(rec.get("tool_rescued")) or 0)
        markup_retries_total += max(0, _opt_int(rec.get("markup_retries")) or 0)

    mean_pp = round(sum(pp_vals) / len(pp_vals), 1) if pp_vals else None
    weighted_pp = round(pp_weighted_num / pp_weighted_den, 1) if pp_weighted_den > 0 else mean_pp
    mean_decode = round(sum(decode_vals) / len(decode_vals), 1) if decode_vals else None
    weighted_decode = round(decode_weighted_num / decode_weighted_den, 1) if decode_weighted_den > 0 else mean_decode
    mean_ttft = round(sum(ttft_vals) / len(ttft_vals), 3) if ttft_vals else None
    p50_ttft = round(_percentile(ttft_vals, 50.0), 3) if ttft_vals else None
    p95_ttft = round(_percentile(ttft_vals, 95.0), 3) if ttft_vals else None

    if draft_any and draft_total_sum > 0:
        draft_acc_pct: float | None = round(100.0 * draft_accepted_total / draft_total_sum, 2)
    elif draft_pct_vals:
        draft_acc_pct = round(sum(draft_pct_vals) / len(draft_pct_vals), 2)
    else:
        draft_acc_pct = None

    expert_hit_pct = round(sum(expert_hit_vals) / len(expert_hit_vals), 2) if expert_hit_vals else None
    mean_loop = round(sum(loop_vals) / len(loop_vals), 3) if loop_vals else None
    weighted_loop = round(loop_weighted_num / loop_weighted_den, 3) if loop_weighted_den > 0 else mean_loop
    cache_hit_pct = round(100.0 * cached_total / prompt_total, 2) if prompt_total > 0 else None

    tool_breakdown = [
        {"tool": name, "calls": tool_call_counts[name], "turns": tool_turn_counts[name]}
        for name in sorted(tool_call_counts, key=lambda k: (-tool_call_counts[k], k))
    ]

    return {
        "turns": turns,
        "ok_turns": ok_turns,
        "error_turns": error_turns,
        "malformed_lines": int(malformed_lines),
        "start_ts": timestamps[0] if timestamps else None,
        "end_ts": timestamps[-1] if timestamps else None,
        "models": models,
        "endpoints": dict(sorted(endpoints.items())),
        "prompt_tokens": prompt_total,
        "cached_tokens": cached_total,
        "cache_hit_pct": cache_hit_pct,
        "output_tokens": output_total,
        "reasoning_tokens": reasoning_total,
        "pp_tok_s_weighted": weighted_pp,
        "pp_tok_s_mean": mean_pp,
        "decode_tok_s_weighted": weighted_decode,
        "decode_tok_s_mean": mean_decode,
        "ttft_s_mean": mean_ttft,
        "ttft_s_p50": p50_ttft,
        "ttft_s_p95": p95_ttft,
        "wallclock_s_total": round(wallclock_total, 3),
        "wallclock_s_mean": round(wallclock_total / len(wallclock_vals), 3) if wallclock_vals else None,
        "draft_accepted": draft_accepted_total if draft_any else None,
        "draft_total": draft_total_sum if draft_any else None,
        "draft_acc_pct": draft_acc_pct,
        "expert_hit_pct_mean": expert_hit_pct,
        "loop_avg_passes_weighted": weighted_loop,
        "loop_avg_passes_mean": mean_loop,
        "tool_calls_count": tool_calls_total,
        "tool_repaired": tool_repaired_total,
        "tool_rejected": tool_rejected_total,
        "tool_rescued": tool_rescued_total,
        "markup_retries": markup_retries_total,
        "tool_breakdown": tool_breakdown,
        "errors": errors,
    }


def render_markdown(
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    source: str | None = None,
    title: str | None = None,
) -> str:
    """Render a clean Markdown report from summary + per-turn records."""
    lines: list[str] = []
    lines.append(f"# {title or 'Strata Session Report'}")
    lines.append("")

    meta: list[str] = []
    if source:
        meta.append(f"**Source:** `{source}`")
    if summary.get("models"):
        meta.append("**Models:** " + ", ".join(f"`{m}`" for m in summary["models"]))
    if summary.get("start_ts") and summary.get("end_ts"):
        meta.append(f"**Window (UTC):** `{summary['start_ts']}` -> `{summary['end_ts']}`")
    if meta:
        lines.append(" | ".join(meta))
        lines.append("")

    # 1. Session summary / totals
    lines.append("## Session Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Turns (OK / Error) | {summary['turns']} ({summary['ok_turns']} OK, {summary['error_turns']} error) |")
    if summary["malformed_lines"]:
        lines.append(f"| Malformed JSONL Lines Skipped | {summary['malformed_lines']} |")
    cache_note = f" ({summary['cache_hit_pct']:.1f}% cached)" if summary["cache_hit_pct"] is not None else ""
    lines.append(f"| Prompt / Cached Tokens | {summary['prompt_tokens']:,} / {summary['cached_tokens']:,}{cache_note} |")
    lines.append(f"| Output / Reasoning Tokens | {summary['output_tokens']:,} / {summary['reasoning_tokens']:,} |")
    if summary["pp_tok_s_weighted"] is not None:
        lines.append(
            f"| Prompt Prefill Speed (PP tok/s) | {summary['pp_tok_s_weighted']:.1f} weighted / "
            f"{summary['pp_tok_s_mean']:.1f} mean |"
        )
    else:
        lines.append("| Prompt Prefill Speed (PP tok/s) | - |")
    if summary["decode_tok_s_weighted"] is not None:
        lines.append(
            f"| Decode Speed (tok/s) | {summary['decode_tok_s_weighted']:.1f} weighted / "
            f"{summary['decode_tok_s_mean']:.1f} mean |"
        )
    else:
        lines.append("| Decode Speed (tok/s) | - |")
    if summary["ttft_s_mean"] is not None:
        lines.append(
            f"| TTFT (mean / p50 / p95) | {summary['ttft_s_mean']:.3f}s / "
            f"{summary['ttft_s_p50']:.3f}s / {summary['ttft_s_p95']:.3f}s |"
        )
    else:
        lines.append("| TTFT | - |")
    wc_mean = f" (mean {summary['wallclock_s_mean']:.3f}s/turn)" if summary["wallclock_s_mean"] is not None else ""
    lines.append(f"| Total Wallclock | {summary['wallclock_s_total']:.3f}s{wc_mean} |")
    if summary["draft_acc_pct"] is not None:
        detail = (
            f" ({summary['draft_accepted']:,}/{summary['draft_total']:,})"
            if summary["draft_accepted"] is not None and summary["draft_total"] is not None
            else ""
        )
        lines.append(f"| Draft Acceptance | {summary['draft_acc_pct']:.2f}%{detail} |")
    else:
        lines.append("| Draft Acceptance | - |")
    lines.append(
        f"| Expert Cache Hit | {_fmt_float(summary['expert_hit_pct_mean'], 2, '%')} |"
    )
    if summary["loop_avg_passes_weighted"] is not None:
        lines.append(
            f"| Avg Loop Passes | {summary['loop_avg_passes_weighted']:.3f} weighted / "
            f"{summary['loop_avg_passes_mean']:.3f} mean |"
        )
    else:
        lines.append("| Avg Loop Passes | - |")
    lines.append(
        f"| Tool Calls | {summary['tool_calls_count']:,} "
        f"(repaired={summary['tool_repaired']}, rejected={summary['tool_rejected']}, "
        f"rescued={summary['tool_rescued']}, markup_retries={summary['markup_retries']}) |"
    )
    lines.append("")

    # 2. Per-turn Markdown table
    lines.append("## Per-Turn Breakdown")
    lines.append("")
    if not records:
        lines.append("_No turns recorded._")
        lines.append("")
    else:
        lines.append(
            "| Turn | Endpoint | Status | Prompt/Cached | Out/Think | PP tok/s | Decode tok/s | TTFT | "
            "Draft Acc% | Loop Passes | Tools | Finish/Error |"
        )
        lines.append(
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |"
        )
        for idx, rec in enumerate(records, start=1):
            turn_no = _opt_int(rec.get("turn"))
            if turn_no is None:
                turn_no = idx
            ep = _md_cell(rec.get("endpoint") or "-")
            status = _opt_int(rec.get("http_status"))
            status_str = str(status) if status is not None else "-"
            pt = _opt_int(rec.get("prompt_tokens")) or 0
            ct = _opt_int(rec.get("cached_tokens")) or 0
            ot = _opt_int(rec.get("output_tokens")) or 0
            rt = _opt_int(rec.get("reasoning_tokens")) or 0
            pp = _fmt_float(_opt_float(rec.get("pp_tok_s")), 1)
            dec = _fmt_float(_opt_float(rec.get("decode_tok_s")), 1)
            ttft = _fmt_float(_opt_float(rec.get("ttft_s")), 3, "s")
            draft = _fmt_float(_opt_float(rec.get("draft_acc_pct")), 1, "%")
            lap = _fmt_float(_opt_float(rec.get("loop_avg_passes")), 2)
            tnames = rec.get("tool_names")
            if isinstance(tnames, list) and tnames:
                tools_str = _md_cell(", ".join(str(t) for t in tnames))
            else:
                tc_n = _opt_int(rec.get("tool_calls_count")) or 0
                tools_str = f"({tc_n})" if tc_n > 0 else "-"
            err = rec.get("error")
            fin = rec.get("finish_reason")
            if err:
                fin_err = _md_cell(f"ERROR: {err}")
            elif fin:
                fin_err = _md_cell(fin)
            else:
                fin_err = "-"
            lines.append(
                f"| {turn_no} | `{ep}` | {status_str} | {pt}/{ct} | {ot}/{rt} | {pp} | {dec} | {ttft} | "
                f"{draft} | {lap} | {tools_str} | {fin_err} |"
            )
        lines.append("")

    # 3. Tool breakdown table
    lines.append("## Tool Breakdown")
    lines.append("")
    if summary["tool_breakdown"]:
        lines.append("| Tool | Total Calls | Turns Used |")
        lines.append("| :--- | ---: | ---: |")
        for row in summary["tool_breakdown"]:
            lines.append(f"| `{_md_cell(row['tool'])}` | {row['calls']} | {row['turns']} |")
        lines.append("")
    else:
        lines.append("_No tool calls recorded._")
        lines.append("")
    lines.append(
        "| Tool Repaired | Tool Rejected | Tool Rescued | Markup Retries |"
    )
    lines.append("| ---: | ---: | ---: | ---: |")
    lines.append(
        f"| {summary['tool_repaired']} | {summary['tool_rejected']} | "
        f"{summary['tool_rescued']} | {summary['markup_retries']} |"
    )
    lines.append("")

    # 4. Error summary section (if any errors or non-200 turns)
    if summary["errors"]:
        lines.append("## Error Summary")
        lines.append("")
        lines.append("| Turn | Timestamp (UTC) | Endpoint | HTTP Status | Finish | Error |")
        lines.append("| ---: | :--- | :--- | ---: | :--- | :--- |")
        for e in summary["errors"]:
            lines.append(
                f"| {e['turn']} | `{_md_cell(e.get('ts') or '-')}` | `{_md_cell(e.get('endpoint') or '-')}` | "
                f"{e['http_status'] if e['http_status'] is not None else '-'} | "
                f"{_md_cell(e.get('finish_reason') or '-')} | {_md_cell(e.get('error'))} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export a Strata --session-log JSONL file to Markdown or structured JSON."
    )
    ap.add_argument("path", nargs="?", default=None, help="Path to the session JSONL file")
    ap.add_argument("--session-log", dest="session_log", default=None,
                    help="Path to the session JSONL file (alternative to positional path)")
    ap.add_argument("-o", "--output", default=None, help="Output file path (default: stdout)")
    ap.add_argument("--json", dest="as_json", action="store_true",
                    help="Emit structured JSON summary instead of Markdown")
    ap.add_argument("--title", default=None, help="Optional Markdown report title")
    args = ap.parse_args(argv)

    src = args.session_log or args.path
    if not src:
        ap.error("provide a session JSONL file path (positional or --session-log PATH)")
    src_path = Path(src)
    if not src_path.is_file():
        print(f"error: session log not found: {src_path}", file=sys.stderr)
        return 2

    records, malformed = load_session_log(src_path)
    if malformed:
        print(f"warning: skipped {malformed} malformed JSONL line(s) in {src_path}", file=sys.stderr)
    summary = summarize_records(records, malformed_lines=malformed)

    if args.as_json:
        output_text = json.dumps({"source": str(src_path), "summary": summary, "turns": records},
                                 indent=2, ensure_ascii=False) + "\n"
    else:
        output_text = render_markdown(summary, records, source=src_path.name, title=args.title)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8", newline="\n")
    else:
        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass
        sys.stdout.write(output_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
