"""Pooled calibration for GPUs without public runs (#362, ``lamport calibrate pooled``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from lamport import machine, pooled, public
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]


def _base(name: str) -> dict:  # type: ignore[type-arg]
    return machine.load(ROOT / "machines" / f"{name}.yaml").data


def test_offsets_invert_the_shipped_files() -> None:
    """A shipped file's values, read back as offsets and applied again, give the same values."""
    for src in pooled.pool(ROOT):
        base = _base(src.machine)
        sp = public.space(base, pooled.STAGE1, engine="vllm")
        z = np.array([src.offsets.get(n, 0.0) for n in sp.names])
        doc = yaml.safe_load((public.public_dir() / f"{src.machine}.vllm.calib.yaml")
                             .read_text(encoding="utf-8"))  # fmt: skip
        x = public._from_z(sp, z)
        got = dict(zip(sp.names, x, strict=True))
        if "bw" in src.offsets:
            want = doc["tier_read_bytes_per_s"][sp.tier]["value"]
            assert got["bw"] * sp.nominal_bw == pytest.approx(want, rel=1e-9)
        if "c0" in src.offsets:
            assert got["c0"] == pytest.approx(doc["c0_s"]["value"], rel=1e-9)
        if "layer" in src.offsets:
            assert got["layer"] == pytest.approx(doc["overhead_layer_s"]["value"], rel=1e-9)


def test_pool_excludes_the_machine_and_pools_by_name() -> None:
    src = pooled.pool(ROOT, exclude=["h100x8-nvlink"])
    assert "h100x8-nvlink" not in {s.machine for s in src}
    p = pooled.build(ROOT, _base("h100x8-nvlink"), src)
    assert p.names == ("bw", "hop", "c0")
    # Native-FP4 machines fit `layer`, not `c0`: they don't feed H100's c0.
    assert not {"b200x8-nvlink", "mi355x8-xgmi"} & set(p.pooled_from["c0"])
    assert np.allclose(p.z, p.mu) and p.claim_best_tok_s is None
    have = [s.offsets["bw"] for s in src if "bw" in s.offsets]
    assert p.mu[0] == pytest.approx(np.mean(have))


def test_other_cost_kinds_are_refused() -> None:
    with pytest.raises(ValueError, match="cost kind dataflow"):
        pooled.build(ROOT, _base("sn40l-8"), pooled.pool(ROOT))


def test_a_claim_only_ever_speeds_the_calibration_up() -> None:
    base = _base("a100x8-nvlink")
    src = pooled.pool(ROOT)
    plain = pooled.build(ROOT, base, src)
    slow = pooled.Claim(1.0, "llama-3.1-8b", 1024, 128)
    got = pooled.build(ROOT, base, src, slow)
    assert np.allclose(got.z, plain.z)  # already faster than 1 tok/s: nothing moves
    assert got.claim_best_tok_s is not None and got.claim_best_tok_s[0] > 1.0
    before = got.claim_best_tok_s[0]
    fast = pooled.Claim(before * 1.3, "llama-3.1-8b", 1024, 128)
    raised = pooled.build(ROOT, base, src, fast)
    assert raised.claim_best_tok_s is not None
    b0, b1 = raised.claim_best_tok_s
    assert b0 == pytest.approx(before) and b1 > b0 * 1.15  # pulled most of the way to the claim
    with pytest.raises(ValueError, match="> 0"):
        pooled.build(ROOT, base, src, pooled.Claim(0.0, "llama-3.1-8b", 1024, 128))


def test_document_is_a_valid_calibration(tmp_path: Path,
                                         capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    base = _base("a100x8-nvlink")
    src = pooled.pool(ROOT)
    p = pooled.build(ROOT, base, src)
    doc = pooled.document(base, p, src)
    assert doc["schema"] == "calib-v1" and doc["machine"] == "a100x8-nvlink"
    assert "not an interval" in doc["environment"]
    bw = doc["tier_read_bytes_per_s"]["hbm"]
    assert bw["lo"] <= bw["value"] <= bw["hi"] and bw["n"] == len(p.pooled_from["bw"])
    path = tmp_path / "a.calib.yaml"
    public.write_calibration(doc, path)
    plan = tmp_path / "plan.json"
    assert main(["plan", "--model", str(ROOT / "models" / "llama-3.1-8b"), "--machine",
                 str(ROOT / "machines" / "a100x8-nvlink.yaml"), "--calibration", str(path),
                 "--concurrency", "4", "--context", "2048", "-o", str(plan)]) == 0  # fmt: skip
    ir = json.loads(plan.read_text(encoding="utf-8"))
    assert ir["provenance"]["calibration"]
    capsys.readouterr()


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "a100.calib.yaml"
    assert main(["calibrate", "pooled", "--machine", "a100x8-nvlink", "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "bw: x" in text and "not an interval" in text and out.is_file()
    for bad, msg in (
        (["--claim-tok-s", "30"], "needs --model"),
        (["--model", "llama-3.1-8b"], "go with --claim-tok-s"),
        (["--engine", "sglang"], "only vLLM"),
    ):
        with pytest.raises(SystemExit, match=msg):
            main(["calibrate", "pooled", "--machine", "a100x8-nvlink", *bad])
    with pytest.raises(SystemExit, match="cost kind"):
        main(["calibrate", "pooled", "--machine", "sn40l-8", "-o", str(tmp_path / "s.yaml")])
