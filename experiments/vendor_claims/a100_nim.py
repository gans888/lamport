"""An external check of the pooled calibration (#362): A100 against NVIDIA NIM's published rows.

Usage: ``python experiments/vendor_claims/a100_nim.py``

A100 has no shipped vLLM calibration, so ``lamport calibrate pooled`` builds one from the six
GPUs that do. NVIDIA's NIM benchmarking page publishes 36 inter-token latencies for Llama-3.1-70B
on A100 (engine not stated, ``calibrations/public/corpus/nim.yaml``), never used by any fit.
Scores the median |error| of uncalibrated, pooled and pooled-with-a-headline predictions on them.
The headline is NIM's own best per-user speed for that model, so it is in-sample for the claim
row only. Writes ``a100_nim.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "public_calibration"))
import evaluate as ev  # noqa: E402
from lamport import machine, pooled, public  # noqa: E402

NAME = "a100x8-nvlink"


def main() -> int:
    base = machine.load(ROOT / "machines" / f"{NAME}.yaml").data
    _, sp, pr = ev._predictor(NAME, "vllm")
    nim = [p for p in public.load_corpus(ev.CORPUS / "nim.yaml")
           if p.machine == NAME and ev._decode(p)]  # fmt: skip
    pts, dropped = ev._usable(nim, pr, sp)

    def med(z: np.ndarray) -> float:
        x = public._from_z(sp, z)
        return float(np.median([abs(pr.predict(p, x) / p.value - 1) for p in pts]))

    src = pooled.pool(ROOT, exclude=[NAME])
    plain = pooled.build(ROOT, base, src)
    head = min(pts, key=lambda p: p.value)
    claim = pooled.Claim(1 / head.value, head.model, head.isl, head.osl, head.weight_format,
                         head.kv_format)  # fmt: skip
    withc = pooled.build(ROOT, base, src, claim)
    nvidia = [s for s in src if not s.machine.startswith("mi")]
    out = {
        "machine": NAME, "points": len(pts), "dropped_infeasible": dropped,
        "uncalibrated": med(np.zeros(len(sp.names))),
        "pooled": med(plain.z),
        "pooled_nvidia_only": med(pooled.build(ROOT, base, nvidia).z),
        "pooled+claim": med(withc.z), "claim_best_tok_s": withc.claim_best_tok_s,
        "claim_tok_s": claim.tok_s,
    }  # fmt: skip
    for k in ("uncalibrated", "pooled", "pooled_nvidia_only", "pooled+claim"):
        print(f"{k}: {100 * out[k]:.1f}% median |error| on {len(pts)} NIM A100 ITL points")
    (Path(__file__).parent / "a100_nim.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
