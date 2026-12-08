import struct
from unittest import mock

import pytest

from serve import server
from strata_control import drafting


@pytest.mark.parametrize("source", ["args", "user_args"])
@pytest.mark.parametrize("vocab", [[], ["--mtp", "/model/mtp"], ["--mtp-draft-vocab", "/model/subset.bin"]])
def test_custom_pack_reaches_cuda_engine(source, vocab):
    cfg = {"arch": "qwen4exp", "model_name": "Qwen4-35B-A3B-Q4_K", "backend": "cuda",
           "mtp": False, "args": [], "env": {"STRATA_DF2_HEAD": "native"}}
    cfg[source] = ["--draft", "dflash2", "--draft-model", "/model/q4.pack", "--spec", "4", *vocab]
    with mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_120"])):
        args = server.engine_args(cfg, announce=False)
    assert args.count("--draft") == args.count("--draft-model") == args.count("--spec") == 1
    assert args[args.index("--draft") + 1] == "dflash2"
    assert args[args.index("--draft-model") + 1] == "/model/q4.pack"
    assert args[args.index("--spec") + 1] == "4"
    assert args[args.index("--draft-fallback") + 1] == "none"
    assert args[args.index("--draft-tap") + 1] == "block-input"
    assert float(args[args.index("--draft-conf") + 1]) == pytest.approx(0.5)
    if vocab:
        assert args[args.index(vocab[0]) + 1] == vocab[1]
    else:
        assert "--mtp" not in args and "--mtp-draft-vocab" not in args
    assert server.mtp_retry_args(cfg, None) is None
    assert server.nodraft_retry_args(cfg, None) is None


def test_named_drafter_on_shape_engine_defaults_to_native_head_and_q4_lite_settings(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATA_DF2_HEAD", raising=False)
    subset = tmp_path / "draft_vocab.bin"
    subset.write_bytes(bytes(4))
    cfg = {"exe": "component:strata-q4-lite", "drafting": "dflash2", "args": ["--draft-model", "q4.pack"]}
    with mock.patch.object(drafting, "shipped_vocab", return_value=subset):
        choice = drafting.apply(cfg, backend="cuda")
    assert choice.drafter == "dflash2"
    args = cfg["args"]
    assert "--mtp-draft-vocab" not in args and "--mtp" not in args
    assert cfg["env"]["STRATA_DF2_HEAD"] == "native"
    assert args[args.index("--draft-model") + 1] == "q4.pack"
    assert args[args.index("--draft-tap") + 1] == "block-input"
    assert float(args[args.index("--draft-conf") + 1]) == pytest.approx(0.5)
    assert int(args[args.index("--spec") + 1]) >= 2


def test_q4_lite_explicit_vocab_subset_keeps_subset_without_forcing_native_head(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATA_DF2_HEAD", raising=False)
    subset = tmp_path / "draft_vocab_latin.bin"
    subset.write_bytes(bytes(4))
    cfg = {"exe": "component:strata-q4-lite", "drafting": "dflash2",
           "args": ["--draft-model", "q4.pack", "--mtp-draft-vocab", str(subset)]}
    choice = drafting.apply(cfg, backend="cuda")
    assert choice.drafter == "dflash2"
    args = cfg["args"]
    assert args[args.index("--mtp-draft-vocab") + 1] == str(subset)
    assert "STRATA_DF2_HEAD" not in (cfg.get("env") or {})
    assert args[args.index("--draft-tap") + 1] == "block-input"
    assert float(args[args.index("--draft-conf") + 1]) == pytest.approx(0.5)


def test_q4_lite_custom_dflash2_config_block_and_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATA_DF2_HEAD", raising=False)
    pack = str(tmp_path / "qwen4-35b-a3b-dflash2-q4.df2p")
    cfg = {"exe": "component:strata-q4-lite", "model_name": "Qwen4-35B-A3B",
           "dflash2": {"pack": pack}, "args": []}
    choice = drafting.apply(cfg, backend="cuda")
    assert choice.drafter == "dflash2"
    args = cfg["args"]
    assert args[args.index("--draft-model") + 1] == pack
    assert args[args.index("--draft-tap") + 1] == "block-input"
    assert float(args[args.index("--draft-conf") + 1]) == pytest.approx(0.5)
    assert cfg["env"]["STRATA_DF2_HEAD"] == "native"
    assert "--mtp-draft-vocab" not in args and "--mtp" not in args

    # Explicit user overrides (--draft-conf and tap=output) are respected
    cfg_ov = {"exe": "component:strata-q4-lite", "drafting": "dflash2",
              "dflash2": {"pack": pack, "tap": "output"},
              "args": [], "user_args": ["--draft-conf", "0.55"]}
    choice_ov = drafting.apply(cfg_ov, backend="cuda")
    assert choice_ov.drafter == "dflash2"
    assert "--draft-tap" not in cfg_ov["args"]
    assert float(cfg_ov["args"][cfg_ov["args"].index("--draft-conf") + 1]) == pytest.approx(0.55)


def test_qwen4_custom_pack_without_vocab_uses_native_head_and_050_conf(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATA_DF2_HEAD", raising=False)
    meta = b"cfg hidden 2048\ncfg taps 19,23,27,31,35\ncfg vocab 248320\nt fc.weight q4_0 2048 10240 0 1048576\nend\n"
    pack = tmp_path / "qwen4-35b-a3b-dflash2-q4.df2p"
    pack.write_bytes(struct.pack("<4sII", b"DF2P", 1, len(meta)) + meta + bytes(1048576 + 16))
    cfg = {"model_name": "Qwen4-35B-A3B", "drafting": "dflash2",
           "dflash2": {"pack": str(pack), "tap": "block-input"}, "args": ["--native", "m.gguf"]}
    choice = drafting.apply(cfg, backend="cuda")
    assert choice.drafter == "dflash2"
    args = cfg["args"]
    assert args[args.index("--draft-model") + 1] == str(pack)
    assert args[args.index("--draft-tap") + 1] == "block-input"
    assert float(args[args.index("--draft-conf") + 1]) == pytest.approx(0.5)
    assert cfg["env"]["STRATA_DF2_HEAD"] == "native"
    assert "--mtp-draft-vocab" not in args and "--mtp" not in args


def test_shape_engine_does_not_auto_select_flash_next_pack(tmp_path):
    cfg = {"exe": "component:strata-q4-lite", "model_name": "Qwen4-35B-A3B", "args": []}
    choice = drafting.apply(cfg, backend="cuda", data_dir=tmp_path)
    assert choice.drafter != "dflash2"
    assert "--draft-model" not in cfg["args"]


def test_arch_only_config_uses_relative_pinned_pack_metadata(tmp_path):
    metadata = b"cfg hidden 2048\ncfg taps 19,23,27,31,35\nend\n"
    (tmp_path / "q4.pack").write_bytes(struct.pack("<4sII", b"DF2P", 1, len(metadata)) + metadata)
    cfg = {"arch": "qwen4exp", "cwd": str(tmp_path), "drafting": "dflash2", "args": ["--draft-model", "q4.pack"]}
    assert drafting.apply(cfg, backend="cuda").drafter == "dflash2"
    assert cfg["args"][cfg["args"].index("--draft-model") + 1] == "q4.pack"


@pytest.mark.parametrize("mode", ["off", "mtp"])
def test_switch_away_from_pinned_drafter(mode):
    cfg = {"geometry": "q4_lite", "drafting": mode, "args": ["--draft", "dflash2", "--draft-model", "q4.pack", "--mtp", "rt"]}
    assert drafting.apply(cfg, backend="cuda").drafter == mode
    assert "--draft-model" not in cfg["args"] and "--draft" not in cfg["args"]
    assert ("--mtp" in cfg["args"]) == (mode == "mtp")
