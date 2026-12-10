"""serve/session_log.py - Persistent per-turn JSONL session telemetry logger.

Enabled via ``--session-log <path.jsonl>`` or ``STRATA_SESSION_LOG=<path.jsonl>`` (or ``"session_log"`` in
the run config).  Writes one JSONL record per completed or errored turn across both streaming
(``stream: true``) and non-streaming requests on OpenAI (``/v1/chat/completions``, ``/v1/responses``) and
Anthropic (``/v1/messages``) endpoints.

Each record is flushed and fsynced atomically under a lock.  I/O failures emit a warning to stderr and
never fail or crash an inference request.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any


SESSION_ENDPOINTS = frozenset({"/v1/chat/completions", "/v1/messages", "/v1/responses"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _opt_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _format_error(err: Any) -> str | None:
    if err is None:
        return None
    if isinstance(err, str):
        text = err.strip()
        return text or None
    if isinstance(err, dict):
        if isinstance(err.get("error"), dict):
            err = err["error"]
        msg = err.get("message")
        if isinstance(msg, str) and msg.strip():
            return msg.strip()
        try:
            return json.dumps(err, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(err)
    return str(err)


class SessionTurn:
    """Mutable per-HTTP-request telemetry accumulator finalized into one JSONL record."""

    def __init__(self, endpoint: str, model: str = "") -> None:
        self.endpoint = str(endpoint)
        self.model = str(model or "")
        self.clock_start = time.perf_counter()
        self.http_status: int | None = None
        self.error: str | None = None
        self.finish_reason: str | None = None

        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.output_tokens = 0
        self._usage_reasoning_tokens = 0
        self._run_reasoning_tokens = 0

        self.pp_tok_s: float | None = None
        self.decode_tok_s: float | None = None
        self.ttft_s: float | None = None

        self._engine_draft_accepted: int | None = None
        self._engine_draft_total: int | None = None
        self._timings_draft_accepted: int | None = None
        self._timings_draft_total: int | None = None
        self._expert_hits: int | None = None
        self._expert_lookups: int | None = None
        self._loop_pass_sum = 0.0
        self._loop_pass_weight = 0
        self._timings_loop_avg_passes: float | None = None

        # Accumulated tool calls across streaming deltas & events.
        self._openai_tools: list[dict[str, Any]] = []
        self._openai_by_index: dict[int, int] = {}
        self._anthropic_tools: list[str] = []
        self._responses_tools: list[str] = []
        self._final_tool_names: list[str] | None = None

        self.tool_repaired = 0
        self.tool_rejected = 0
        self.tool_rescued = 0
        self.markup_retries = 0
        self._lock = threading.Lock()

    def mark_first_token(self) -> None:
        with self._lock:
            if self.ttft_s is None:
                self.ttft_s = round(max(0.0, time.perf_counter() - self.clock_start), 3)

    def note_error(self, err: Any, http_status: int | None = None) -> None:
        text = _format_error(err)
        with self._lock:
            if http_status is not None:
                self.http_status = int(http_status)
            if text and not self.error:
                self.error = text

    def note_disconnect(self) -> None:
        with self._lock:
            if self.finish_reason is None:
                self.finish_reason = "disconnect"
            if not self.error:
                self.error = "client disconnected"

    def _apply_timings_locked(self, timings: dict | None) -> None:
        if not isinstance(timings, dict):
            return
        pp = _finite_float(timings.get("prompt_per_second"))
        if pp is not None:
            self.pp_tok_s = round(pp, 1)
        dec = _finite_float(timings.get("predicted_per_second"))
        if dec is not None:
            self.decode_tok_s = round(dec, 1)
        if timings.get("cache_n") is not None and self.cached_tokens == 0:
            cn = _opt_int(timings.get("cache_n"))
            if cn is not None:
                self.cached_tokens = max(0, cn)
        dn = _opt_int(timings.get("draft_n"))
        da = _opt_int(timings.get("draft_n_accepted"))
        if dn is not None:
            self._timings_draft_total = dn
        if da is not None:
            self._timings_draft_accepted = da
        lap = _finite_float(timings.get("loop_avg_passes"))
        if lap is not None:
            self._timings_loop_avg_passes = lap

    def _apply_openai_usage_locked(self, usage: dict | None) -> None:
        if not isinstance(usage, dict):
            return
        pt = _opt_int(usage.get("prompt_tokens"))
        if pt is not None:
            self.prompt_tokens = max(0, pt)
        ct = _opt_int(usage.get("completion_tokens"))
        if ct is not None:
            self.output_tokens = max(0, ct)
        pdet = usage.get("prompt_tokens_details")
        if isinstance(pdet, dict) and pdet.get("cached_tokens") is not None:
            cached = _opt_int(pdet.get("cached_tokens"))
            if cached is not None:
                self.cached_tokens = max(0, cached)
        cdet = usage.get("completion_tokens_details")
        if isinstance(cdet, dict) and cdet.get("reasoning_tokens") is not None:
            rt = _opt_int(cdet.get("reasoning_tokens"))
            if rt is not None:
                self._usage_reasoning_tokens = max(self._usage_reasoning_tokens, max(0, rt))

    def _apply_anthropic_usage_locked(self, usage: dict | None) -> None:
        if not isinstance(usage, dict):
            return
        inp = _opt_int(usage.get("input_tokens")) or 0
        cc = _opt_int(usage.get("cache_creation_input_tokens")) or 0
        cr = _opt_int(usage.get("cache_read_input_tokens")) or 0
        total_prompt = max(0, inp + cc + cr)
        if total_prompt > 0:
            self.prompt_tokens = total_prompt
        if "cache_read_input_tokens" in usage:
            self.cached_tokens = max(0, cr)
        out = _opt_int(usage.get("output_tokens"))
        if out is not None:
            self.output_tokens = max(0, out)

    def _apply_responses_usage_locked(self, usage: dict | None) -> None:
        if not isinstance(usage, dict):
            return
        pt = _opt_int(usage.get("input_tokens"))
        if pt is not None:
            self.prompt_tokens = max(0, pt)
        ct = _opt_int(usage.get("output_tokens"))
        if ct is not None:
            self.output_tokens = max(0, ct)
        idet = usage.get("input_tokens_details")
        if isinstance(idet, dict) and idet.get("cached_tokens") is not None:
            cached = _opt_int(idet.get("cached_tokens"))
            if cached is not None:
                self.cached_tokens = max(0, cached)
        odet = usage.get("output_tokens_details")
        if isinstance(odet, dict) and odet.get("reasoning_tokens") is not None:
            rt = _opt_int(odet.get("reasoning_tokens"))
            if rt is not None:
                self._usage_reasoning_tokens = max(self._usage_reasoning_tokens, max(0, rt))

    def note_engine_stats(
        self,
        *,
        prompt_tokens: int,
        output_tokens: int,
        reasoning_tokens: int,
        last: dict | None,
        timings: dict | None,
        decode_rate: float | None,
        finish: str | None,
    ) -> None:
        """Record engine-side DONE/timings metrics directly from Service._run()."""
        last = last if isinstance(last, dict) else {}
        with self._lock:
            if prompt_tokens > 0:
                self.prompt_tokens = int(prompt_tokens)
            if output_tokens > 0:
                self.output_tokens = max(self.output_tokens, int(output_tokens))
            if reasoning_tokens > 0:
                self._run_reasoning_tokens += int(reasoning_tokens)
            if finish:
                self.finish_reason = str(finish)
            if last.get("reused") is not None:
                reused = _opt_int(last.get("reused"))
                if reused is not None:
                    self.cached_tokens = max(0, reused)
            self._apply_timings_locked(timings)
            if self.decode_tok_s is None and decode_rate is not None:
                dr = _finite_float(decode_rate)
                if dr is not None:
                    self.decode_tok_s = round(dr, 1)

            da = _opt_int(last.get("drafts_accepted"))
            dt = _opt_int(last.get("drafts_offered"))
            if da is not None:
                self._engine_draft_accepted = (self._engine_draft_accepted or 0) + da
            if dt is not None:
                self._engine_draft_total = (self._engine_draft_total or 0) + dt

            hits = _opt_int(last.get("hits"))
            lookups = _opt_int(last.get("lookups"))
            if hits is not None and lookups is not None:
                self._expert_hits = (self._expert_hits or 0) + hits
                self._expert_lookups = (self._expert_lookups or 0) + lookups

            lap = _finite_float(last.get("loop_avg_passes"))
            if lap is not None:
                weight = max(1, _opt_int(last.get("generated")) or int(output_tokens) or 1)
                self._loop_pass_sum += lap * weight
                self._loop_pass_weight += weight

    def note_parser_stats(
        self,
        *,
        tool_repaired: int = 0,
        tool_rejected: int = 0,
        tool_rescued: int = 0,
        markup_retries: int = 0,
        reasoning_tokens: int | None = None,
        prompt_tokens: int | None = None,
        finish: str | None = None,
    ) -> None:
        """Record parser hygiene counters finalized at the end of Service._run()."""
        with self._lock:
            self.tool_repaired += max(0, int(tool_repaired))
            self.tool_rejected += max(0, int(tool_rejected))
            self.tool_rescued += max(0, int(tool_rescued))
            self.markup_retries += max(0, int(markup_retries))
            if reasoning_tokens is not None:
                self._run_reasoning_tokens = max(self._run_reasoning_tokens, max(0, int(reasoning_tokens)))
            if prompt_tokens is not None and prompt_tokens > 0:
                self.prompt_tokens = int(prompt_tokens)
            if finish:
                self.finish_reason = str(finish)

    def note_http(self, status: int, obj: Any = None) -> None:
        """Record HTTP status and extract response metadata for non-streaming / error JSON replies."""
        with self._lock:
            self.http_status = int(status)
            if not isinstance(obj, dict):
                if status >= 400 and not self.error:
                    self.error = f"HTTP {status}"
                return
            if status >= 400 or "error" in obj:
                err = _format_error(obj.get("error"))
                if err:
                    self.error = err
                elif status >= 400 and not self.error:
                    self.error = f"HTTP {status}"
                return
            if obj.get("model"):
                self.model = str(obj["model"])
            if obj.get("timings"):
                self._apply_timings_locked(obj.get("timings"))

            # OpenAI chat.completion
            choices = obj.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    self.finish_reason = str(c0["finish_reason"])
                msg = c0.get("message")
                if isinstance(msg, dict):
                    tcs = msg.get("tool_calls")
                    if isinstance(tcs, list):
                        self._final_tool_names = [
                            str((tc.get("function") or {}).get("name") or "")
                            for tc in tcs
                            if isinstance(tc, dict)
                        ]
                    else:
                        self._final_tool_names = []
                if obj.get("usage"):
                    self._apply_openai_usage_locked(obj.get("usage"))
                return

            # Anthropic message
            if obj.get("type") == "message":
                if obj.get("stop_reason") is not None:
                    self.finish_reason = str(obj["stop_reason"])
                content = obj.get("content")
                if isinstance(content, list):
                    self._final_tool_names = [
                        str(b.get("name") or "")
                        for b in content
                        if isinstance(b, dict) and b.get("type") == "tool_use"
                    ]
                if obj.get("usage"):
                    self._apply_anthropic_usage_locked(obj.get("usage"))
                return

            # OpenAI Responses object
            if obj.get("object") == "response":
                if obj.get("status") is not None:
                    self.finish_reason = str(obj["status"])
                output = obj.get("output")
                if isinstance(output, list):
                    self._final_tool_names = [
                        str(it.get("name") or "")
                        for it in output
                        if isinstance(it, dict) and it.get("type") in ("function_call", "custom_tool_call")
                    ]
                if obj.get("usage"):
                    self._apply_responses_usage_locked(obj.get("usage"))

    def observe_stream_item(self, item: Any, api: str) -> None:
        """Observe one streamed chunk/event without mutating it."""
        if item is None:
            return
        with self._lock:
            if api == "openai":
                if not isinstance(item, dict):
                    return
                if item.get("model"):
                    self.model = str(item["model"])
                choices = item.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    c0 = choices[0]
                    delta = c0.get("delta") or {}
                    if isinstance(delta, dict):
                        for tc in delta.get("tool_calls") or []:
                            if not isinstance(tc, dict):
                                continue
                            idx = _opt_int(tc.get("index"))
                            tc_id = tc.get("id")
                            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                            name_part = fn.get("name") or ""
                            if idx is None:
                                slot = {"id": tc_id, "name": str(name_part)}
                                self._openai_tools.append(slot)
                            else:
                                pos = self._openai_by_index.get(idx)
                                if pos is not None:
                                    slot = self._openai_tools[pos]
                                    if tc_id and slot.get("id") and tc_id != slot["id"]:
                                        slot = {"id": tc_id, "name": str(name_part)}
                                        self._openai_by_index[idx] = len(self._openai_tools)
                                        self._openai_tools.append(slot)
                                    else:
                                        if tc_id and not slot.get("id"):
                                            slot["id"] = tc_id
                                        if name_part:
                                            slot["name"] += str(name_part)
                                else:
                                    slot = {"id": tc_id, "name": str(name_part)}
                                    self._openai_by_index[idx] = len(self._openai_tools)
                                    self._openai_tools.append(slot)
                    if c0.get("finish_reason") is not None:
                        self.finish_reason = str(c0["finish_reason"])
                if item.get("usage"):
                    self._apply_openai_usage_locked(item.get("usage"))
                if item.get("timings"):
                    self._apply_timings_locked(item.get("timings"))
            elif api == "anthropic":
                if not isinstance(item, tuple) or len(item) != 2:
                    return
                ev_name, ev = item
                if not isinstance(ev, dict):
                    return
                if ev_name == "message_start":
                    msg = ev.get("message") or {}
                    if isinstance(msg, dict):
                        if msg.get("model"):
                            self.model = str(msg["model"])
                        u = msg.get("usage")
                        if isinstance(u, dict) and u.get("input_tokens") and self.prompt_tokens == 0:
                            inp = _opt_int(u.get("input_tokens"))
                            if inp is not None:
                                self.prompt_tokens = max(0, inp)
                elif ev_name == "content_block_start":
                    cb = ev.get("content_block") or {}
                    if isinstance(cb, dict) and cb.get("type") == "tool_use":
                        self._anthropic_tools.append(str(cb.get("name") or ""))
                elif ev_name == "message_delta":
                    delta = ev.get("delta") or {}
                    if isinstance(delta, dict) and delta.get("stop_reason") is not None:
                        self.finish_reason = str(delta["stop_reason"])
                    if ev.get("usage"):
                        self._apply_anthropic_usage_locked(ev.get("usage"))
            elif api == "responses":
                if not isinstance(item, dict):
                    return
                kind = item.get("type")
                if kind == "response.output_item.added":
                    it = item.get("item") or {}
                    if isinstance(it, dict) and it.get("type") in ("function_call", "custom_tool_call"):
                        self._responses_tools.append(str(it.get("name") or ""))
                elif kind in ("response.completed", "response.incomplete", "response.failed"):
                    resp = item.get("response") or {}
                    if isinstance(resp, dict):
                        if resp.get("model"):
                            self.model = str(resp["model"])
                        if resp.get("status") is not None:
                            self.finish_reason = str(resp["status"])
                        if resp.get("error") and not self.error:
                            self.error = _format_error(resp.get("error"))
                        if resp.get("usage"):
                            self._apply_responses_usage_locked(resp.get("usage"))
                    if item.get("timings"):
                        self._apply_timings_locked(item.get("timings"))

    def _resolved_tools_locked(self) -> tuple[int, list[str]]:
        if self._final_tool_names is not None:
            names = [n for n in self._final_tool_names if n]
            return len(self._final_tool_names), names
        if self._openai_tools:
            names = [slot["name"] for slot in self._openai_tools if slot.get("name")]
            return len(self._openai_tools), names
        if self._anthropic_tools:
            names = [n for n in self._anthropic_tools if n]
            return len(self._anthropic_tools), names
        if self._responses_tools:
            names = [n for n in self._responses_tools if n]
            return len(self._responses_tools), names
        return 0, []

    def to_record(self, turn_number: int) -> dict[str, Any]:
        with self._lock:
            tool_calls_count, tool_names = self._resolved_tools_locked()
            draft_accepted = (
                self._engine_draft_accepted
                if self._engine_draft_accepted is not None
                else self._timings_draft_accepted
            )
            draft_total = (
                self._engine_draft_total
                if self._engine_draft_total is not None
                else self._timings_draft_total
            )
            draft_acc_pct = (
                round(100.0 * draft_accepted / draft_total, 2)
                if (draft_accepted is not None and draft_total is not None and draft_total > 0)
                else None
            )
            expert_hit_pct = (
                round(100.0 * self._expert_hits / self._expert_lookups, 2)
                if (self._expert_hits is not None and self._expert_lookups is not None and self._expert_lookups > 0)
                else None
            )
            if self._loop_pass_weight > 0:
                loop_avg_passes: float | None = round(self._loop_pass_sum / self._loop_pass_weight, 3)
            elif self._timings_loop_avg_passes is not None:
                loop_avg_passes = round(self._timings_loop_avg_passes, 3)
            else:
                loop_avg_passes = None
            reasoning_tokens = max(self._run_reasoning_tokens, self._usage_reasoning_tokens)
            status = int(self.http_status) if self.http_status is not None else (500 if self.error else 0)
            return {
                "ts": _utc_now_iso(),
                "turn": int(turn_number),
                "endpoint": self.endpoint,
                "model": self.model,
                "http_status": status,
                "error": self.error,
                "finish_reason": self.finish_reason,
                "prompt_tokens": int(self.prompt_tokens),
                "cached_tokens": int(self.cached_tokens),
                "output_tokens": int(self.output_tokens),
                "reasoning_tokens": int(reasoning_tokens),
                "pp_tok_s": self.pp_tok_s,
                "decode_tok_s": self.decode_tok_s,
                "ttft_s": self.ttft_s,
                "wallclock_s": round(max(0.0, time.perf_counter() - self.clock_start), 3),
                "draft_accepted": draft_accepted,
                "draft_total": draft_total,
                "draft_acc_pct": draft_acc_pct,
                "expert_hit_pct": expert_hit_pct,
                "loop_avg_passes": loop_avg_passes,
                "tool_calls_count": int(tool_calls_count),
                "tool_names": list(tool_names),
                "tool_repaired": int(self.tool_repaired),
                "tool_rejected": int(self.tool_rejected),
                "tool_rescued": int(self.tool_rescued),
                "markup_retries": int(self.markup_retries),
            }


class SessionLogger:
    """Thread-safe JSONL writer that atomically appends and fsyncs one record per turn."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path).expanduser()
        self._lock = threading.Lock()
        self._turn = 0
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"[strata] session-log directory warning ({self.path.parent}): {exc}",
                  file=sys.stderr, flush=True)

    def write_turn(self, turn: SessionTurn) -> dict[str, Any] | None:
        with self._lock:
            self._turn += 1
            record = turn.to_record(self._turn)
            payload = json.dumps(record, ensure_ascii=False) + "\n"
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(payload)
                    fh.flush()
                    os.fsync(fh.fileno())
                return record
            except Exception as exc:  # noqa: BLE001 - logging must never break a request
                print(f"[strata] session-log write warning ({self.path}): {exc}",
                      file=sys.stderr, flush=True)
                return None

    def close(self) -> None:
        """No persistent file handle is kept open across turns (Windows-friendly for live readers)."""
        return None
