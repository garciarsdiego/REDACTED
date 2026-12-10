"""Unit and HTTP integration tests for v5 Adaptive-Looped protocol, --session-log JSONL logger,
and scripts/portable/export-session-log.py.

    python -m unittest serve.test_session_log -v
"""
from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer,
    MockEngine,
    Service,
    StrataEngine,
    check_request_sampling,
    loop_cli_engine_args,
    loop_think_id_args,
    merge_loop_engine_args,
    request_stats,
    request_timings,
    sampling_defaults_from_config,
    serve,
)
from serve.session_log import SessionLogger, SessionTurn  # noqa: E402


EXPECTED_JSONL_FIELDS = {
    "ts",
    "turn",
    "endpoint",
    "model",
    "http_status",
    "error",
    "finish_reason",
    "prompt_tokens",
    "cached_tokens",
    "output_tokens",
    "reasoning_tokens",
    "pp_tok_s",
    "decode_tok_s",
    "ttft_s",
    "wallclock_s",
    "draft_accepted",
    "draft_total",
    "draft_acc_pct",
    "expert_hit_pct",
    "loop_avg_passes",
    "tool_calls_count",
    "tool_names",
    "tool_repaired",
    "tool_rejected",
    "tool_rescued",
    "markup_retries",
}


def _load_exporter_module():
    exp_path = REPO_ROOT / "scripts" / "portable" / "export-session-log.py"
    spec = importlib.util.spec_from_file_location("export_session_log", exp_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _tool_xml(name: str, **params) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


class TelemetryMockEngine(MockEngine):
    """Scripted mock engine that populates engine.last with realistic DONE telemetry."""

    def __init__(
        self,
        tok,
        scripts: list[str],
        *,
        loaded_loop_passes: int = 3,
        loop_adaptive: int = 1,
        loop_kv_mode: str = "commit_p1",
        loop_mode: str = "adaptive",
        loop_tau1: float = 2.536153,
        loop_tau2: float = 2.607781,
        reused: int = 12,
        prompt_ms: float = 50.0,
        decode_ms: float = 400.0,
        drafts_accepted: int = 36,
        drafts_offered: int = 48,
        hits: int = 920,
        lookups: int = 1000,
        loop_avg_passes: float | None = 1.75,
        fail_after_tokens: int | None = None,
    ):
        super().__init__(tok, scripts, max_context=8192)
        self.info = {
            "loop_passes": loaded_loop_passes,
            "loop_adaptive": loop_adaptive,
            "loop_kv_mode": loop_kv_mode,
            "loop_mode": loop_mode,
            "loop_tau1": loop_tau1,
            "loop_tau2": loop_tau2,
        }
        self.reused = reused
        self.prompt_ms = prompt_ms
        self.decode_ms = decode_ms
        self.drafts_accepted = drafts_accepted
        self.drafts_offered = drafts_offered
        self.hits = hits
        self.lookups = lookups
        self.loop_avg_passes = loop_avg_passes
        self.fail_after_tokens = fail_after_tokens
        self.seen_sampling: list[dict] = []

    def generate(self, prompt_ids, max_new, sampling=None, cancel=None, embeddings=None):
        self.seen_sampling.append(dict(sampling or {}))
        emitted = 0
        failed = False
        try:
            for tok in super().generate(prompt_ids, max_new, sampling=sampling, cancel=cancel, embeddings=embeddings):
                yield tok
                emitted += 1
                if self.fail_after_tokens is not None and emitted >= self.fail_after_tokens:
                    failed = True
                    raise ValueError("simulated mid-stream engine ERR")
        finally:
            if not failed:
                reused = min(self.reused, max(0, len(prompt_ids) - 1))
                done = {
                    "generated": emitted,
                    "prompt_tokens": len(prompt_ids),
                    "prompt_read": max(0, len(prompt_ids) - reused),
                    "prompt_ms": self.prompt_ms,
                    "decode_ms": self.decode_ms,
                    "finish": "stop",
                    "reused": reused,
                    "drafts_accepted": self.drafts_accepted,
                    "drafts_offered": self.drafts_offered,
                    "hits": self.hits,
                    "lookups": self.lookups,
                }
                if self.loop_avg_passes is not None:
                    done["loop_avg_passes"] = self.loop_avg_passes
                self.last = done


class LoopV3ProtocolTests(unittest.TestCase):
    def test_update_info_and_parse_done_loop_fields(self):
        eng = StrataEngine.__new__(StrataEngine)
        eng.info = {}
        eng._update_info(
            "INFO engine=0.5.0 loop_passes=3 loop_adaptive=1 loop_tau1=2.536153 "
            "loop_tau2=2.607781 loop_kv_mode=commit_p1 loop_mode=adaptive"
        )
        self.assertEqual(eng.info["loop_passes"], 3)
        self.assertEqual(eng.info["loop_adaptive"], 1)
        self.assertAlmostEqual(eng.info["loop_tau1"], 2.536153, places=6)
        self.assertAlmostEqual(eng.info["loop_tau2"], 2.607781, places=6)
        self.assertEqual(eng.info["loop_kv_mode"], "commit_p1")
        self.assertEqual(eng.info["loop_mode"], "adaptive")

        eng._parse_done(
            "DONE 64 128 40.5 320.0 stop 40 50 32 950 1000 10 0 0.0 96 5 chunk=1 experts_streamed=2 loop_avg_passes=1.875"
        )
        self.assertEqual(eng.last["generated"], 64)
        self.assertEqual(eng.last["hits"], 950)
        self.assertEqual(eng.last["lookups"], 1000)
        self.assertEqual(eng.last["chunk"], 1)
        self.assertEqual(eng.last["experts_streamed"], 2)
        self.assertAlmostEqual(eng.last["loop_avg_passes"], 1.875, places=6)

        timings = request_timings(128, 64, eng.last)
        self.assertIsNotNone(timings)
        self.assertEqual(timings["loop_avg_passes"], 1.875)
        self.assertEqual(timings["draft_n"], 50)
        self.assertEqual(timings["draft_n_accepted"], 40)

        # Compact DONE line with early key=value and non-finite guard.
        eng._parse_done("DONE 10 20 10.0 50.0 stop loop_avg_passes=2.25")
        self.assertAlmostEqual(eng.last["loop_avg_passes"], 2.25)
        eng._parse_done("DONE 10 20 10.0 50.0 stop loop_avg_passes=nan")
        self.assertNotIn("loop_avg_passes", eng.last)

        # Weighted aggregation across continuation segments.
        agg = request_stats([
            {"generated": 20, "prompt_ms": 10.0, "decode_ms": 100.0, "loop_avg_passes": 1.0},
            {"generated": 60, "prompt_ms": 2.0, "decode_ms": 300.0, "loop_avg_passes": 3.0},
        ])
        self.assertAlmostEqual(agg["loop_avg_passes"], 2.5, places=3)

    def test_loop_mode_validation_and_sampling_keys(self):
        # check_request_sampling valid / case-insensitive / invalid
        req = {"loop_mode": "Adaptive", "loop_adaptive": True}
        check_request_sampling(req)
        self.assertEqual(req["loop_mode"], "adaptive")
        self.assertIs(req["loop_adaptive"], True)

        for bad, prefix in (
            ({"loop_mode": "turbo"}, "loop_mode:"),
            ({"loop_mode": 3}, "loop_mode:"),
            ({"loop_mode": True}, "loop_mode:"),
            ({"loop_adaptive": "yes"}, "loop_adaptive:"),
            ({"loop_adaptive": 1}, "loop_adaptive:"),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    check_request_sampling(dict(bad))
                self.assertTrue(str(ctx.exception).startswith(prefix), str(ctx.exception))

        # sampling_defaults_from_config
        cleaned = sampling_defaults_from_config(
            {"sampling": {"loop_mode": "max_depth", "loop_adaptive": False}}
        )
        self.assertEqual(cleaned, {"loop_mode": "max_depth", "loop_adaptive": False})
        with self.assertRaises(SystemExit):
            sampling_defaults_from_config({"sampling": {"loop_mode": "bad"}})
        with self.assertRaises(SystemExit):
            sampling_defaults_from_config({"sampling": {"loop_adaptive": "true"}})

        # sampling_keys serialization & family stripping
        s = {"loop_passes": 3, "loop_mode": "adaptive", "loop_adaptive": True}
        toks = StrataEngine.sampling_keys(s).split()
        self.assertIn("loop_passes=3", toks)
        self.assertIn("loop_mode=adaptive", toks)
        self.assertIn("loop_adaptive=1", toks)

        toks_q4s = StrataEngine.sampling_keys({"loop_mode": "max_depth", "loop_adaptive": False}, q4s=True).split()
        self.assertIn("loop_mode=max_depth", toks_q4s)
        self.assertIn("loop_adaptive=0", toks_q4s)

        for kw in ({"hy4": True}, {"inkling": True}, {"ling32": True}, {"split": True}):
            out = StrataEngine.sampling_keys(s, **kw)
            self.assertNotIn("loop_mode", out)
            self.assertNotIn("loop_adaptive", out)

    def test_loop_sidecar_cli_forwarding_and_think_ids(self):
        ns = argparse.Namespace(
            loop_sidecar="C:/models/loop_sidecar.safetensors",
            loop_passes=3,
            loop_adaptive=True,
            loop_tau1=2.536153,
            loop_tau2=2.607781,
            loop_kv_mode="commit_p1",
        )
        extra = loop_cli_engine_args(ns, {})
        self.assertEqual(
            extra,
            [
                "--loop-adapter", "C:/models/loop_sidecar.safetensors",
                "--loop-passes", "3",
                "--loop-adaptive",
                "--loop-tau1", "2.536153",
                "--loop-tau2", "2.607781",
                "--loop-kv-mode", "commit_p1",
            ],
        )

        # Normalizes --loop-sidecar in base args and overrides cleanly without duplicate flags.
        base = ["--native", "trunk.gguf", "--loop-sidecar", "old.safetensors", "--loop-passes", "2", "--kv", "k8v4"]
        merged = merge_loop_engine_args(base, extra)
        self.assertEqual(merged.count("--loop-adapter"), 1)
        self.assertEqual(merged[merged.index("--loop-adapter") + 1], "C:/models/loop_sidecar.safetensors")
        self.assertEqual(merged.count("--loop-passes"), 1)
        self.assertEqual(merged[merged.index("--loop-passes") + 1], "3")
        self.assertNotIn("--loop-sidecar", merged)
        self.assertIn("--kv", merged)

        # loop_think_id_args treats --loop-sidecar identically to --loop-adapter (in args or extra_args).
        class FakeTok:
            def encode(self, text, parse_special=False):
                if parse_special and text == "<think>":
                    return [248068]
                if parse_special and text == "</think>":
                    return [248069]
                return [1, 2]

        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "strata.exe"
            exe.write_bytes(b"PE --loop-adapter --loop-cd-thinking --loop-cd-think-ids")
            self.assertEqual(
                loop_think_id_args({"args": ["--loop-sidecar", "loop.safetensors"]}, str(exe), FakeTok()),
                ["--loop-cd-think-ids", "248068", "248069"],
            )
            self.assertEqual(
                loop_think_id_args({"args": ["--serve"]}, str(exe), FakeTok(), extra_args=extra),
                ["--loop-cd-think-ids", "248068", "248069"],
            )


class SessionLogAndHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.tmpdir.name) / "nested" / "session.jsonl"
        self.tok = ByteTokenizer()
        self.tools_openai = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "lines": {"type": "array", "items": {"type": "integer"}},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Run shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                },
            },
        ]
        self.tools_anthropic = [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
            {
                "name": "run_command",
                "description": "Run shell command",
                "input_schema": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"],
                },
            },
        ]
        self.tools_responses = [
            {
                "type": "function",
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ]

    def tearDown(self):
        self.tmpdir.cleanup()

    def _start_server(self, engine: TelemetryMockEngine, **svc_kwargs):
        svc = Service(engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="qwen4-test")
        for k, v in svc_kwargs.items():
            setattr(svc, k, v)
        svc.session_logger = SessionLogger(self.log_path)
        self.assertFalse(svc.api_monitor)  # session logging works even with api_monitor OFF
        httpd = serve(svc, port=0)
        return svc, httpd, httpd.server_address[1]

    def _post_raw(self, port: int, path: str, body: dict | bytes):
        raw = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        try:
            conn.request("POST", path, body=raw, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, data
        finally:
            conn.close()

    def _get_json(self, port: int, path: str):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read() or b"{}")
        finally:
            conn.close()

    def _read_jsonl(self) -> list[dict]:
        return [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_v1_status_and_loop_mode_route_validation(self):
        engine = TelemetryMockEngine(self.tok, ["</think>\n\nDone."], loaded_loop_passes=3)
        svc, httpd, port = self._start_server(engine)
        try:
            code, st = self._get_json(port, "/v1/status")
            self.assertEqual(code, 200)
            self.assertEqual(st["loop_mode"], "adaptive")
            self.assertIs(st["loop_adaptive"], True)
            self.assertEqual(st["loop_kv_mode"], "commit_p1")
            self.assertAlmostEqual(st["loop_tau1"], 2.536153, places=6)
            self.assertAlmostEqual(st["loop_tau2"], 2.607781, places=6)

            # All 3 routes accept loop_mode="adaptive" and "max_depth" when loaded=3.
            for path, body in (
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32, "loop_mode": "adaptive"}),
                ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32, "loop_mode": "max_depth"}),
                ("/v1/responses", {"model": "qwen4-test", "input": "hi", "store": False, "max_output_tokens": 32, "loop_mode": "adaptive"}),
            ):
                c, raw = self._post_raw(port, path, body)
                self.assertEqual(c, 200, raw)
                self.assertEqual(engine.seen_sampling[-1]["loop_mode"], body["loop_mode"])

            # loaded=2 rejects "adaptive" with 400, allows "max_depth" and "off".
            engine.info["loop_passes"] = 2
            with mock.patch("builtins.print"):
                c, raw = self._post_raw(
                    port,
                    "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32, "loop_mode": "adaptive"},
                )
            self.assertEqual(c, 400, raw)
            self.assertIn("loop_mode", raw.decode("utf-8"))

            c_ok, _ = self._post_raw(
                port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32, "loop_mode": "max_depth"},
            )
            self.assertEqual(c_ok, 200)

            # loaded=0 rejects "max_depth" with 400, allows "off", and strips loop_mode before engine.generate.
            engine.info["loop_passes"] = 0
            with mock.patch("builtins.print"):
                c_bad, raw_bad = self._post_raw(
                    port,
                    "/v1/messages",
                    {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32, "loop_mode": "max_depth"},
                )
            self.assertEqual(c_bad, 400, raw_bad)
            c_off, _ = self._post_raw(
                port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32, "loop_mode": "off"},
            )
            self.assertEqual(c_off, 200)
            self.assertNotIn("loop_mode", engine.seen_sampling[-1])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_end_to_end_session_logging_and_exporter(self):
        # Turn 1: OpenAI non-streaming with thinking + tool call with damaged JSON array (tool_repaired=1)
        script_openai_nonstream = (
            "Checking lines carefully.</think>\n\n"
            + _tool_xml("read_file", path="app.py", lines="[1, 2,]")
        )
        # Turn 2: OpenAI streaming (stream: true) with TWO multi-delta tool calls
        script_openai_stream = (
            "Planning two tool calls now.</think>\n\n"
            + _tool_xml("read_file", path="config.json")
            + "\n"
            + _tool_xml("run_command", cmd="pytest -q")
        )
        # Turn 3: Anthropic non-streaming with thinking + tool_use
        script_anthropic_nonstream = (
            "Inspecting workspace.</think>\n\n"
            + _tool_xml("read_file", path="README.md")
        )
        # Turn 4: Anthropic streaming (stream: true) with thinking + 2 tool_use blocks
        script_anthropic_stream = (
            "Running two anthropic tools.</think>\n\n"
            + _tool_xml("read_file", path="main.py")
            + "\n"
            + _tool_xml("run_command", cmd="echo ok")
        )
        # Turn 5: OpenAI streaming with rescued tool call inside reasoning (no </think> before stop)
        script_rescued = (
            "Let me call read_file directly inside reasoning.\n"
            + _tool_xml("read_file", path="rescued.txt")
        )
        # Turn 6: OpenAI streaming with markup retry (attempt 1 undeclared tool -> retry -> valid tool)
        script_retry_bad = "</think>\n\n" + _tool_xml("undeclared_tool", cmd="ls")
        script_retry_good = _tool_xml("run_command", cmd="ls")
        # Turn 7: OpenAI /v1/responses streaming with tool call
        script_responses_stream = (
            "Thinking for responses API.</think>\n\n"
            + _tool_xml("read_file", path="resp.txt")
        )

        engine = TelemetryMockEngine(
            self.tok,
            [
                script_openai_nonstream,
                script_openai_stream,
                script_anthropic_nonstream,
                script_anthropic_stream,
                script_rescued,
                script_retry_bad,
                script_retry_good,
                script_responses_stream,
            ],
            loaded_loop_passes=3,
            loop_avg_passes=1.85,
            drafts_accepted=36,
            drafts_offered=48,
            hits=920,
            lookups=1000,
        )
        svc, httpd, port = self._start_server(engine, strict_model=True, tool_markup_retry=True)
        try:
            # Turn 1: OpenAI non-streaming
            c1, raw1 = self._post_raw(
                port,
                "/v1/chat/completions",
                {
                    "model": "qwen4-test",
                    "messages": [{"role": "user", "content": "read app.py"}],
                    "tools": self.tools_openai,
                    "max_tokens": 512,
                    "stream": False,
                },
            )
            self.assertEqual(c1, 200, raw1)
            body1 = json.loads(raw1)
            self.assertEqual(body1["timings"]["loop_avg_passes"], 1.85)
            self.assertEqual(body1["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "read_file")

            # Turn 2: OpenAI streaming with multi-delta tool_calls + include_usage
            c2, raw2 = self._post_raw(
                port,
                "/v1/chat/completions",
                {
                    "model": "qwen4-test",
                    "messages": [{"role": "user", "content": "inspect and test"}],
                    "tools": self.tools_openai,
                    "max_tokens": 512,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            self.assertEqual(c2, 200)
            sse_lines = [ln for ln in raw2.decode("utf-8").splitlines() if ln.startswith("data: {")]
            self.assertGreater(len(sse_lines), 3)

            # Turn 3: Anthropic non-streaming
            c3, raw3 = self._post_raw(
                port,
                "/v1/messages",
                {
                    "model": "qwen4-test",
                    "messages": [{"role": "user", "content": "read readme"}],
                    "tools": self.tools_anthropic,
                    "max_tokens": 512,
                    "stream": False,
                },
            )
            self.assertEqual(c3, 200, raw3)

            # Turn 4: Anthropic streaming
            c4, raw4 = self._post_raw(
                port,
                "/v1/messages",
                {
                    "model": "qwen4-test",
                    "messages": [{"role": "user", "content": "read main and run"}],
                    "tools": self.tools_anthropic,
                    "max_tokens": 512,
                    "stream": True,
                },
            )
            self.assertEqual(c4, 200)
            self.assertIn(b"event: content_block_start", raw4)

            # Turn 5: Rescued tool call from reasoning
            c5, raw5 = self._post_raw(
                port,
                "/v1/chat/completions",
                {
                    "model": "qwen4-test",
                    "messages": [{"role": "user", "content": "rescue"}],
                    "tools": self.tools_openai,
                    "max_tokens": 512,
                    "stream": True,
                },
            )
            self.assertEqual(c5, 200, raw5)

            # Turn 6: Markup retry + rejected undeclared tool call
            c6, raw6 = self._post_raw(
                port,
                "/v1/chat/completions",
                {
                    "model": "qwen4-test",
                    "messages": [{"role": "user", "content": "list files"}],
                    "tools": self.tools_openai,
                    "max_tokens": 1024,
                    "stream": True,
                },
            )
            self.assertEqual(c6, 200, raw6)

            # Turn 7: /v1/responses streaming
            c7, raw7 = self._post_raw(
                port,
                "/v1/responses",
                {
                    "model": "qwen4-test",
                    "input": "read resp.txt",
                    "tools": self.tools_responses,
                    "store": False,
                    "max_output_tokens": 512,
                    "stream": True,
                },
            )
            self.assertEqual(c7, 200, raw7)
            self.assertIn(b"response.completed", raw7)

            # Turn 8: Error turn (400 invalid loop_mode)
            with mock.patch("builtins.print"):
                c8, raw8 = self._post_raw(
                    port,
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-test",
                        "messages": [{"role": "user", "content": "bad loop"}],
                        "loop_mode": "invalid_mode",
                    },
                )
            self.assertEqual(c8, 400, raw8)

            # Turn 9: Error turn (404 unknown model)
            c9, raw9 = self._post_raw(
                port,
                "/v1/messages",
                {
                    "model": "nonexistent-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 32,
                },
            )
            self.assertEqual(c9, 404, raw9)

            records = self._read_jsonl()
            self.assertEqual(len(records), 9)
            for idx, rec in enumerate(records, start=1):
                self.assertEqual(set(rec.keys()), EXPECTED_JSONL_FIELDS)
                self.assertEqual(rec["turn"], idx)
                self.assertTrue(rec["ts"].endswith("Z"))
                self.assertIsInstance(rec["wallclock_s"], float)

            # Verify Turn 1 (OpenAI non-stream + tool_repaired)
            r1 = records[0]
            self.assertEqual(r1["endpoint"], "/v1/chat/completions")
            self.assertEqual(r1["http_status"], 200)
            self.assertIsNone(r1["error"])
            self.assertEqual(r1["finish_reason"], "tool_calls")
            self.assertEqual(r1["tool_calls_count"], 1)
            self.assertEqual(r1["tool_names"], ["read_file"])
            self.assertEqual(r1["tool_repaired"], 1)
            self.assertGreater(r1["reasoning_tokens"], 0)
            self.assertGreater(r1["output_tokens"], 0)
            self.assertGreater(r1["prompt_tokens"], 12)
            self.assertEqual(r1["cached_tokens"], 12)
            self.assertIsNotNone(r1["pp_tok_s"])
            self.assertIsNotNone(r1["decode_tok_s"])
            self.assertIsNotNone(r1["ttft_s"])
            self.assertEqual(r1["draft_accepted"], 36)
            self.assertEqual(r1["draft_total"], 48)
            self.assertEqual(r1["draft_acc_pct"], 75.0)
            self.assertEqual(r1["expert_hit_pct"], 92.0)
            self.assertEqual(r1["loop_avg_passes"], 1.85)

            # Verify Turn 2 (OpenAI stream multi-delta tool_calls)
            r2 = records[1]
            self.assertEqual(r2["endpoint"], "/v1/chat/completions")
            self.assertEqual(r2["http_status"], 200)
            self.assertEqual(r2["finish_reason"], "tool_calls")
            self.assertEqual(r2["tool_calls_count"], 2)
            self.assertEqual(r2["tool_names"], ["read_file", "run_command"])
            self.assertGreater(r2["reasoning_tokens"], 0)
            self.assertIsNotNone(r2["decode_tok_s"])
            self.assertEqual(r2["draft_acc_pct"], 75.0)
            self.assertEqual(r2["expert_hit_pct"], 92.0)
            self.assertEqual(r2["loop_avg_passes"], 1.85)

            # Verify Turn 3 (Anthropic non-stream)
            r3 = records[2]
            self.assertEqual(r3["endpoint"], "/v1/messages")
            self.assertEqual(r3["http_status"], 200)
            self.assertEqual(r3["finish_reason"], "tool_use")
            self.assertEqual(r3["tool_calls_count"], 1)
            self.assertEqual(r3["tool_names"], ["read_file"])
            self.assertGreater(r3["prompt_tokens"], 12)  # true prompt total, not Anthropic's input_tokens=1
            self.assertEqual(r3["cached_tokens"], 12)
            self.assertGreater(r3["reasoning_tokens"], 0)
            self.assertEqual(r3["loop_avg_passes"], 1.85)

            # Verify Turn 4 (Anthropic stream with 2 tool_use blocks)
            r4 = records[3]
            self.assertEqual(r4["endpoint"], "/v1/messages")
            self.assertEqual(r4["http_status"], 200)
            self.assertEqual(r4["finish_reason"], "tool_use")
            self.assertEqual(r4["tool_calls_count"], 2)
            self.assertEqual(r4["tool_names"], ["read_file", "run_command"])
            self.assertGreater(r4["prompt_tokens"], 12)
            self.assertGreater(r4["reasoning_tokens"], 0)

            # Verify Turn 5 (Rescued tool call)
            r5 = records[4]
            self.assertEqual(r5["tool_rescued"], 1)
            self.assertEqual(r5["tool_names"], ["read_file"])

            # Verify Turn 6 (Markup retry + rejected undeclared call)
            r6 = records[5]
            self.assertEqual(r6["markup_retries"], 1)
            self.assertEqual(r6["tool_rejected"], 1)
            self.assertEqual(r6["tool_names"], ["run_command"])

            # Verify Turn 7 (/v1/responses streaming)
            r7 = records[6]
            self.assertEqual(r7["endpoint"], "/v1/responses")
            self.assertEqual(r7["http_status"], 200)
            self.assertEqual(r7["finish_reason"], "completed")
            self.assertEqual(r7["tool_calls_count"], 1)
            self.assertEqual(r7["tool_names"], ["read_file"])
            self.assertEqual(r7["loop_avg_passes"], 1.85)

            # Verify Turn 8 & 9 (Errors)
            r8 = records[7]
            self.assertEqual(r8["http_status"], 400)
            self.assertIsNotNone(r8["error"])
            self.assertIn("loop_mode", r8["error"])

            r9 = records[8]
            self.assertEqual(r9["endpoint"], "/v1/messages")
            self.assertEqual(r9["http_status"], 404)
            self.assertIsNotNone(r9["error"])

            # Append a blank line and a malformed line to verify export-session-log.py handles them gracefully.
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write("\n{not valid json\n[1, 2, 3]\n")

            exp_script = REPO_ROOT / "scripts" / "portable" / "export-session-log.py"
            md_out = Path(self.tmpdir.name) / "report.md"
            proc_md = subprocess.run(
                [sys.executable, str(exp_script), "--session-log", str(self.log_path), "-o", str(md_out)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_md.returncode, 0, proc_md.stderr)
            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("## Session Summary", md_text)
            self.assertIn("## Per-Turn Breakdown", md_text)
            self.assertIn("## Tool Breakdown", md_text)
            self.assertIn("## Error Summary", md_text)
            self.assertIn("`read_file`", md_text)
            self.assertIn("`run_command`", md_text)
            self.assertIn("loop_mode", md_text)

            proc_json = subprocess.run(
                [sys.executable, str(exp_script), str(self.log_path), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_json.returncode, 0, proc_json.stderr)
            js = json.loads(proc_json.stdout)
            summ = js["summary"]
            self.assertEqual(summ["turns"], 9)
            self.assertEqual(summ["ok_turns"], 7)
            self.assertEqual(summ["error_turns"], 2)
            self.assertEqual(summ["malformed_lines"], 2)
            self.assertEqual(summ["tool_repaired"], 1)
            self.assertEqual(summ["tool_rejected"], 1)
            self.assertEqual(summ["tool_rescued"], 1)
            self.assertEqual(summ["markup_retries"], 1)
            self.assertEqual(summ["draft_acc_pct"], 75.0)
            self.assertEqual(summ["expert_hit_pct_mean"], 92.0)
            self.assertAlmostEqual(summ["loop_avg_passes_mean"], 1.85, places=3)
            by_tool = {row["tool"]: row for row in summ["tool_breakdown"]}
            self.assertEqual(by_tool["read_file"]["calls"], 6)
            self.assertEqual(by_tool["run_command"]["calls"], 3)
            self.assertEqual(len(summ["errors"]), 2)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_split_delta_tool_name_and_io_failure_resilience(self):
        # Unit test: OpenAI streaming tool_calls where a tool name itself arrives split across deltas.
        turn = SessionTurn("/v1/chat/completions", "qwen4-test")
        turn.http_status = 200
        turn.observe_stream_item(
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "read_", "arguments": ""}}]}, "finish_reason": None}]},
            "openai",
        )
        turn.observe_stream_item(
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "file", "arguments": "{\"p\":"}}]}, "finish_reason": None}]},
            "openai",
        )
        turn.observe_stream_item(
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"a\"}"}}]}, "finish_reason": None}]},
            "openai",
        )
        turn.observe_stream_item(
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            "openai",
        )
        rec = turn.to_record(1)
        self.assertEqual(rec["tool_calls_count"], 1)
        self.assertEqual(rec["tool_names"], ["read_file"])
        self.assertEqual(rec["finish_reason"], "tool_calls")

        # Logging I/O error must warn to stderr and NEVER crash the HTTP request.
        engine = TelemetryMockEngine(self.tok, ["</think>\n\nStill succeeds."])
        svc, httpd, port = self._start_server(engine)
        try:
            with mock.patch("serve.session_log.open", side_effect=OSError("disk full")), \
                    mock.patch("sys.stderr"):
                code, raw = self._post_raw(
                    port,
                    "/v1/chat/completions",
                    {"model": "qwen4-test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32},
                )
            self.assertEqual(code, 200, raw)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_mid_stream_error_and_empty_exporter(self):
        # Mid-stream error populates error field even after HTTP 200 SSE headers were sent.
        engine = TelemetryMockEngine(
            self.tok,
            ["</think>\n\nHello world from a stream that fails mid-flight."],
            fail_after_tokens=5,
        )
        svc, httpd, port = self._start_server(engine)
        try:
            with mock.patch("builtins.print"):
                code, raw = self._post_raw(
                    port,
                    "/v1/chat/completions",
                    {"model": "qwen4-test", "messages": [{"role": "user", "content": "go"}], "max_tokens": 64, "stream": True},
                )
            self.assertEqual(code, 200)
            self.assertIn(b"simulated mid-stream engine ERR", raw)
            recs = self._read_jsonl()
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["http_status"], 200)
            self.assertIsNotNone(recs[0]["error"])
            self.assertIn("simulated mid-stream engine ERR", recs[0]["error"])
        finally:
            httpd.shutdown()
            httpd.server_close()

        # Empty JSONL exports cleanly.
        exp = _load_exporter_module()
        empty_log = Path(self.tmpdir.name) / "empty.jsonl"
        empty_log.write_text("\n   \n", encoding="utf-8")
        recs, malformed = exp.load_session_log(empty_log)
        self.assertEqual((recs, malformed), ([], 0))
        summary = exp.summarize_records(recs, malformed_lines=malformed)
        self.assertEqual(summary["turns"], 0)
        md = exp.render_markdown(summary, recs)
        self.assertIn("No turns recorded", md)


if __name__ == "__main__":
    unittest.main()
