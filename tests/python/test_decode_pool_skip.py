"""A decode pool skips batch sizes its search can't win with, for the same answer (#365)."""

from __future__ import annotations

from pathlib import Path

import pytest
from lamport import disagg

ROOT = Path(__file__).resolve().parents[2]
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
CODE = ROOT / "workloads" / "azure-code-2023.yaml"


def _every_batch(s: disagg.Sizer, d: int) -> disagg.Pool | None:
    """``decode_pool`` as it was: search every batch, keep the best rate within the target."""
    best = None
    for b in s.batches():
        got = s.decode_plan(d, b)
        if got is None:
            continue
        r, _ = got
        tpot = float(r["ir"]["prediction"]["tpot_s"])
        if s.tpot is not None and tpot > s.tpot:
            continue
        rate = b / (tpot * s.len.output_mean)
        if best is None or rate > best.rate:
            best = disagg.Pool(d, disagg._split(r), rate, tpot_s=tpot, detail=f"batch {b}",
                               batch=b)  # fmt: skip
    return best


@pytest.mark.parametrize(("machine", "tpot", "sizes"), [
    ("h100x8-nvlink", 0.020, (1, 2, 4, 8)),
    ("h100x8-nvlink", 0.004, (1, 2, 4, 8)),  # tight: the largest batches miss the target
    ("sn40l-8", 0.020, (1,)),
])  # fmt: skip
def test_same_pool_with_fewer_searches(machine: str, tpot: float, sizes: tuple[int, ...]) -> None:
    def sizer() -> disagg.Sizer:
        return disagg.Sizer(LLAMA8, ROOT / "machines" / f"{machine}.yaml", CODE,
                            ttft_target_s=0.3, tpot_target_s=tpot)  # fmt: skip

    lazy, full = sizer(), sizer()
    for d in sizes:
        assert lazy.decode_pool(d) == _every_batch(full, d)
    assert len(lazy._decode) < len(full._decode)
    # Every floor is at most the TPOT the search found at that batch.
    for (d, b), got in full._decode.items():
        floor = lazy.decode_floor(d, b)
        if got is not None:
            assert floor is not None and floor <= float(got[0]["ir"]["prediction"]["tpot_s"])
