#!/usr/bin/env python3
"""Convert a qwen4-bare SPRO v1 expert-routing profile into Strata's STRP v1 binary format.

Input format (SPRO v1, 24 B header + total_experts * uint64_t little-endian):
  uint32 magic         : 0x50524F53 ("SORP" LE, PROFILE_MAGIC_SPRO) or
                         0x4F525053 ("SPRO" LE, PROFILE_MAGIC_SPRO_ALT)
  uint32 version       : 1
  uint32 n_layers      : e.g. 40
  uint32 n_experts     : e.g. 256
  uint32 total_experts : n_layers * n_experts (e.g. 10240)
  uint32 routing_step  : clamped step counter from calibration run
  uint64 counts[total] : per-expert access counts indexed by layer * n_experts + expert

Output format (STRP v1, byte-for-byte compatible with engine/src/core/expert_cache.cpp
`read_expert_profile` / `write_expert_profile` and `terminal/tools/make_profile.py`):
  4 B    magic         : b"STRP"
  uint32 version       : 1
  uint32 n_layers      : e.g. 40
  uint32 n_expert      : e.g. 256
  uint32 slots         : total_experts (n_ranked)
  uint32 n_ranked      : total_experts
  uint16 pairs[n_ranked * 2] : (layer, expert) sorted by descending count/heat,
                               tie-broken in balanced expert-major round-robin across layers
  int32  table[n_layers * n_expert] : inverse rank table, table[layer * n_expert + expert] = rank
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PROFILE_MAGIC_SPRO = 0x50524F53      # qwen4-bare standard SPRO magic
PROFILE_MAGIC_SPRO_ALT = 0x4F525053  # qwen4-bare alternate ASCII "SPRO" magic
SPRO_VERSION = 1

STRP_MAGIC = b"STRP"
STRP_VERSION = 1


@dataclass(frozen=True)
class SproProfile:
    magic: int
    version: int
    n_layers: int
    n_experts: int
    routing_step: int
    counts: tuple[int, ...]


def read_spro(path: Path) -> SproProfile:
    """Read and validate a qwen4-bare SPRO v1 binary profile."""
    raw = Path(path).read_bytes()
    if len(raw) < 24:
        raise ValueError(f"{path}: truncated SPRO header ({len(raw)} bytes < 24)")
    magic, version, n_layers, n_experts, total_experts, routing_step = struct.unpack_from("<6I", raw, 0)
    if magic not in (PROFILE_MAGIC_SPRO, PROFILE_MAGIC_SPRO_ALT):
        raise ValueError(
            f"{path}: unexpected SPRO magic 0x{magic:08X} "
            f"(expected 0x{PROFILE_MAGIC_SPRO:08X} or 0x{PROFILE_MAGIC_SPRO_ALT:08X})"
        )
    if version != SPRO_VERSION:
        raise ValueError(f"{path}: unsupported SPRO version {version} (expected {SPRO_VERSION})")
    if n_layers <= 0 or n_experts <= 0 or n_layers > 65535 or n_experts > 65535:
        raise ValueError(f"{path}: invalid dimensions {n_layers}x{n_experts}")
    expected_total = n_layers * n_experts
    if total_experts != expected_total:
        raise ValueError(
            f"{path}: header total_experts={total_experts} does not match {n_layers}*{n_experts}={expected_total}"
        )
    expected_bytes = 24 + expected_total * 8
    if len(raw) != expected_bytes:
        raise ValueError(f"{path}: unexpected file size {len(raw)} bytes (expected {expected_bytes})")
    counts = struct.unpack_from(f"<{expected_total}Q", raw, 24)
    return SproProfile(
        magic=magic,
        version=version,
        n_layers=n_layers,
        n_experts=n_experts,
        routing_step=routing_step,
        counts=counts,
    )


def encode_spro(profile: SproProfile) -> bytes:
    """Serialize a SproProfile back to SPRO v1 bytes (used for self-tests)."""
    total = profile.n_layers * profile.n_experts
    if len(profile.counts) != total:
        raise ValueError(f"counts length {len(profile.counts)} != {total}")
    hdr = struct.pack(
        "<6I",
        profile.magic,
        profile.version,
        profile.n_layers,
        profile.n_experts,
        total,
        profile.routing_step,
    )
    payload = struct.pack(f"<{total}Q", *profile.counts)
    return hdr + payload


def rank_from_counts(counts: tuple[int, ...] | list[int], n_layers: int, n_experts: int) -> list[tuple[int, int]]:
    """Rank every (layer, expert) by descending count with balanced round-robin tie-breaking."""
    total = n_layers * n_experts
    if len(counts) != total:
        raise ValueError(f"counts length {len(counts)} != {total}")
    # Balanced round-robin base order (expert-major across layers), matching qwen4-bare ExpertCache
    # and Strata's neutral profile fill so ties and zero-count tails spread evenly across layers.
    pairs = [(layer, expert) for expert in range(n_experts) for layer in range(n_layers)]
    pairs.sort(key=lambda le: (-counts[le[0] * n_experts + le[1]], le[1], le[0]))
    return pairs


def encode_strp_v1(ranked: list[tuple[int, int]], n_layers: int, n_experts: int) -> bytes:
    """Encode a full (layer, expert) ranking in Strata STRP v1 format."""
    if n_layers <= 0 or n_experts <= 0 or n_layers > 65535 or n_experts > 65535:
        raise ValueError(f"invalid STRP dimensions {n_layers}x{n_experts}")
    total = n_layers * n_experts
    if len(ranked) != total:
        raise ValueError(f"expected {total} ranked pairs, got {len(ranked)}")

    table = [-1] * total
    pair_buf = bytearray(total * 4)
    for rank, (layer, expert) in enumerate(ranked):
        if not (0 <= layer < n_layers and 0 <= expert < n_experts):
            raise ValueError(f"ranked pair ({layer}, {expert}) out of range for {n_layers}x{n_experts}")
        idx = layer * n_experts + expert
        if table[idx] != -1:
            raise ValueError(f"duplicate ranked pair ({layer}, {expert}) at rank {rank}")
        table[idx] = rank
        struct.pack_into("<HH", pair_buf, rank * 4, layer, expert)

    hdr = STRP_MAGIC + struct.pack("<5I", STRP_VERSION, n_layers, n_experts, total, total)
    table_buf = struct.pack(f"<{total}i", *table)
    return hdr + bytes(pair_buf) + table_buf


def verify_strp_v1(
    raw: bytes,
    n_layers: int | None = None,
    n_experts: int | None = None,
) -> tuple[int, int, list[tuple[int, int]], tuple[int, ...]]:
    """Validate an STRP v1 binary payload identically to Strata's read_expert_profile + inverse table check."""
    if len(raw) < 24:
        raise ValueError(f"STRP payload truncated ({len(raw)} bytes < 24)")
    magic, version, nl, ne, slots, n_ranked = struct.unpack_from("<4s5I", raw, 0)
    if magic != STRP_MAGIC:
        raise ValueError(f"invalid STRP magic {magic!r} (expected {STRP_MAGIC!r})")
    if version != STRP_VERSION:
        raise ValueError(f"unsupported STRP version {version} (expected {STRP_VERSION})")
    if nl <= 0 or ne <= 0 or nl > 65535 or ne > 65535:
        raise ValueError(f"invalid STRP dimensions {nl}x{ne}")
    if n_layers is not None and nl != n_layers:
        raise ValueError(f"STRP n_layers={nl} != expected {n_layers}")
    if n_experts is not None and ne != n_experts:
        raise ValueError(f"STRP n_experts={ne} != expected {n_experts}")

    total = nl * ne
    if slots != total or n_ranked != total:
        raise ValueError(f"STRP slots/n_ranked=({slots}, {n_ranked}) != total {total}")
    expected_bytes = 24 + total * 4 + total * 4
    if len(raw) != expected_bytes:
        raise ValueError(f"STRP byte length {len(raw)} != expected {expected_bytes}")

    ranked = [struct.unpack_from("<HH", raw, 24 + i * 4) for i in range(n_ranked)]
    table = struct.unpack_from(f"<{total}i", raw, 24 + total * 4)

    seen = [False] * total
    for rank, (layer, expert) in enumerate(ranked):
        if not (0 <= layer < nl and 0 <= expert < ne):
            raise ValueError(f"pair {rank} is ({layer}, {expert}), out of range for {nl}x{ne}")
        idx = layer * ne + expert
        if seen[idx]:
            raise ValueError(f"duplicate pair ({layer}, {expert}) at rank {rank}")
        seen[idx] = True
        if table[idx] != rank:
            raise ValueError(f"inverse table mismatch for ({layer}, {expert}): table={table[idx]} != rank={rank}")

    return nl, ne, ranked, table


def write_atomic(path: Path, data: bytes) -> None:
    """Write bytes atomically via a sibling .tmp file and os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def convert_file(input_path: Path, output_path: Path) -> dict[str, object]:
    """Convert SPRO v1 `input_path` to STRP v1 `output_path` and return summary statistics."""
    spro = read_spro(input_path)
    ranked = rank_from_counts(spro.counts, spro.n_layers, spro.n_experts)

    # Verify strict non-increasing count monotonicity along the produced ranking.
    prev_c = None
    for layer, expert in ranked:
        c = spro.counts[layer * spro.n_experts + expert]
        if prev_c is not None and c > prev_c:
            raise RuntimeError(f"ranking monotonicity broken at ({layer}, {expert}): {c} > {prev_c}")
        prev_c = c

    strp_bytes = encode_strp_v1(ranked, spro.n_layers, spro.n_experts)
    nl, ne, verified_ranked, _table = verify_strp_v1(strp_bytes, spro.n_layers, spro.n_experts)
    if verified_ranked != ranked:
        raise RuntimeError("STRP round-trip verification failed")

    write_atomic(output_path, strp_bytes)

    counts = spro.counts
    total_experts = nl * ne
    nonzero = sum(1 for c in counts if c > 0)
    total_sum = sum(counts)
    max_count = max(counts) if counts else 0
    top_pair = ranked[0] if ranked else (-1, -1)

    layer_stats = []
    for layer in range(nl):
        row = counts[layer * ne : (layer + 1) * ne]
        l_sum = sum(row)
        l_max = max(row) if row else 0
        l_nz = sum(1 for c in row if c > 0)
        l_top8 = sum(sorted(row, reverse=True)[:8])
        l_top8_pct = (100.0 * l_top8 / l_sum) if l_sum > 0 else 0.0
        layer_stats.append((layer, l_max, l_nz, l_sum, l_top8_pct))

    top5_layers = sorted(layer_stats, key=lambda item: (-item[1], -item[4], -item[3], item[0]))[:5]

    return {
        "n_layers": nl,
        "n_experts": ne,
        "total_experts": total_experts,
        "routing_step": spro.routing_step,
        "input_bytes": input_path.stat().st_size,
        "output_bytes": len(strp_bytes),
        "nonzero": nonzero,
        "sum": total_sum,
        "max": max_count,
        "top_pair": top_pair,
        "top5_pairs": [(l, e, counts[l * ne + e]) for l, e in ranked[:5]],
        "top5_layers": top5_layers,
        "ranked": ranked,
        "counts": counts,
    }


def run_self_test() -> None:
    """Verify SPRO parsing, ranking, STRP v1 encoding, inverse table, and error rejection."""
    # 1. Small deterministic round-trip with ties and zero-count tail (standard SPRO magic).
    nl, ne = 4, 8
    counts = [0] * (nl * ne)
    counts[2 * ne + 5] = 100
    counts[0 * ne + 3] = 50
    counts[3 * ne + 3] = 50   # tie with (0, 3) on same expert=3 -> layer 0 before layer 3
    counts[1 * ne + 1] = 50   # tie with expert=1 -> expert 1 before expert 3 in RR order
    counts[2 * ne + 0] = 10

    spro = SproProfile(
        magic=PROFILE_MAGIC_SPRO,
        version=1,
        n_layers=nl,
        n_experts=ne,
        routing_step=77,
        counts=tuple(counts),
    )

    with tempfile.TemporaryDirectory(prefix="strata_spro_strp_test_") as tmpdir:
        tmp = Path(tmpdir)
        spro_path = tmp / "test.spro.bin"
        strp_path = tmp / "test.strp.bin"
        spro_path.write_bytes(encode_spro(spro))

        stats = convert_file(spro_path, strp_path)
        assert stats["nonzero"] == 5, f"expected 5 nonzero, got {stats['nonzero']}"
        assert stats["sum"] == 260, f"expected sum 260, got {stats['sum']}"
        assert stats["max"] == 100, f"expected max 100, got {stats['max']}"
        assert stats["output_bytes"] == 24 + (nl * ne) * 8

        raw = strp_path.read_bytes()
        got_nl, got_ne, got_ranked, got_table = verify_strp_v1(raw, nl, ne)
        assert (got_nl, got_ne) == (nl, ne)
        assert got_ranked[:5] == [(2, 5), (1, 1), (0, 3), (3, 3), (2, 0)], f"unexpected head: {got_ranked[:5]}"
        # Zero tail starts with round-robin (0, 0), (1, 0), (3, 0) since (2, 0) already placed
        assert got_ranked[5:8] == [(0, 0), (1, 0), (3, 0)], f"unexpected zero tail: {got_ranked[5:8]}"
        for rank, (l, e) in enumerate(got_ranked):
            assert got_table[l * ne + e] == rank
        assert not (tmp / "test.strp.bin.tmp").exists()

        # 2. Full 40x256 synthetic profile with alternate SPRO magic (0x4F525053)
        nl40, ne256 = 40, 256
        counts40 = [((l * 131 + e * 17) % 97) if ((l + e) % 3 != 0) else 0 for l in range(nl40) for e in range(ne256)]
        spro40 = SproProfile(
            magic=PROFILE_MAGIC_SPRO_ALT,
            version=1,
            n_layers=nl40,
            n_experts=ne256,
            routing_step=12345,
            counts=tuple(counts40),
        )
        spro40_path = tmp / "test40.spro.bin"
        strp40_path = tmp / "test40.strp.bin"
        spro40_path.write_bytes(encode_spro(spro40))
        stats40 = convert_file(spro40_path, strp40_path)
        assert stats40["input_bytes"] == 81944
        assert stats40["output_bytes"] == 81944
        raw40 = strp40_path.read_bytes()
        verify_strp_v1(raw40, 40, 256)

        # 3. Negative checks: bad magic, bad version, truncated SPRO, corrupted inverse table
        bad_magic = tmp / "bad_magic.bin"
        bad_magic.write_bytes(b"NOPE" + raw40[4:])
        for fn, arg in [
            (read_spro, bad_magic),
            (verify_strp_v1, b"NOPE" + raw40[4:]),
            (verify_strp_v1, b"STRP" + struct.pack("<5I", 2, 40, 256, 10240, 10240) + raw40[24:]),
            (verify_strp_v1, raw40[:-4] + struct.pack("<i", -1)),
        ]:
            try:
                fn(arg)  # type: ignore[arg-type]
            except ValueError:
                pass
            else:
                raise AssertionError(f"expected ValueError for {fn.__name__}")

    print("convert_spro_to_strp self-test: PASS (4x8 round-trip, 40x256 81,944B alt-magic, 4 negative checks)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert a qwen4-bare SPRO v1 expert profile to Strata STRP v1 format."
    )
    ap.add_argument("-i", "--input", type=Path, help="Input SPRO v1 binary file (e.g. calibrated-iq3-profile.bin)")
    ap.add_argument("-o", "--output", type=Path, help="Output STRP v1 binary file (e.g. expert-profile-40x256.bin)")
    ap.add_argument("--self-test", action="store_true", help="Run round-trip header/payload integrity self-tests")
    args = ap.parse_args(argv)

    if args.self_test:
        run_self_test()
        if args.input is None and args.output is None:
            return 0

    if args.input is None or args.output is None:
        ap.error("--input and --output are required unless --self-test is used standalone")

    stats = convert_file(args.input, args.output)
    counts = stats["counts"]
    ranked = stats["ranked"]
    ne = int(stats["n_experts"])
    total_sum = int(stats["sum"])

    print(
        f"Converted SPRO v1 -> STRP v1: {args.input} ({stats['input_bytes']} B) -> "
        f"{args.output} ({stats['output_bytes']} B)"
    )
    print(
        f"  layout={stats['n_layers']}x{ne} routing_step={stats['routing_step']} "
        f"nonzero={stats['nonzero']}/{stats['total_experts']} "
        f"sum={total_sum} max={stats['max']} (layer {stats['top_pair'][0]}, expert {stats['top_pair'][1]})"
    )
    if total_sum > 0:
        cov = []
        for k in (512, 1251, 1500, 2000):
            if k <= len(ranked):
                mass = sum(counts[l * ne + e] for l, e in ranked[:k])  # type: ignore[index]
                cov.append(f"top-{k}={100.0 * mass / total_sum:.1f}%")
        if cov:
            print("  in-sample coverage: " + ", ".join(cov))
    print(
        "  top-5 pairs: "
        + ", ".join(f"(L{l},E{e})={c}" for l, e, c in stats["top5_pairs"])  # type: ignore[misc]
    )
    print("  top-5 layers (by peak expert count):")
    for l, l_max, l_nz, l_sum, l_top8_pct in stats["top5_layers"]:  # type: ignore[misc]
        print(f"    layer {l:2d}: max={l_max:3d}, nonzero={l_nz:3d}/{ne}, sum={l_sum}, top8_share={l_top8_pct:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
