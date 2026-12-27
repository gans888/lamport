"""Calibrate a machine from one vendor headline and its siblings (#362), tested on public GPUs.

Usage: ``python experiments/vendor_claims/headline.py``

Each vLLM machine of the public corpus is held out in turn and treated as if nobody had
published a serving run on it, only a headline: the best per-user speed (1 / mean TPOT) its
vendor could quote for one model, with the batch, TP and concurrency behind it unstated. Its
calibration is then built five ways and scored on its full corpus (median |error| of TPOT):

- **uncalibrated**: every default;
- **sibling**: the fitted calibration of the same-vendor machine nearest in HBM bandwidth;
- **pooled**: the mean of the other same-vendor machines' fitted parameters (log offsets from
  each machine's own default, so a fraction of peak transfers, not an absolute figure);
- **pooled + headline**: the pooled prior, then the headline as a one-sided observation, as a
  bound and not a point: the best predicted per-user speed over that model's configurations
  must reach the headline (Lamport is pessimistic if it can't), with no penalty above it;
- **pooled + headline (point)**: the same headline fitted as an equality, for contrast.

Intervals: 400 draws from the pooled prior (spread: the other machines' parameters, floored),
kept when they meet the headline bound; a point is covered if its measured TPOT lies between the
5th and 95th percentile of the kept draws' predictions. Writes ``results.json`` (summaries only;
the corpus is not redistributed).
"""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "public_calibration"))
import evaluate as ev  # noqa: E402
from lamport import machine, pooled, public  # noqa: E402

VENDOR = {m: ("amd" if m.startswith("mi") else "nvidia") for m in ev.MACHINES}
SD_FLOOR = 0.10  # log units: two machines can agree by chance
DRAWS = 400


def _bandwidth(name: str) -> float:
    m = machine.load(ROOT / "machines" / f"{name}.yaml").data
    return float(public._nominal_bw(m, public._fast_tier(m)))


def _points(name: str) -> tuple[list[public.Point], public.Predictor]:
    pts_all = public.load_corpus(ev.CORPUS / "inferencemax.yaml")
    _, sp, pr = ev._predictor(name, "vllm")
    mine = [p for p in pts_all if p.machine == name and p.engine == "vllm" and ev._decode(p)]
    pts, _ = ev._usable(mine, pr, sp)
    return pts, pr


def fitted(name: str) -> dict[str, float]:
    """The machine's full-corpus fit, as log offsets from its defaults, by parameter name (B200
    and MI355X fit a per-layer overhead, ``layer``, where the others fit ``c0``)."""
    pts, pr = _points(name)
    f = public.fit_points(ROOT, name, pts, ev.PARAMS, engine="vllm")
    return {e.name: math.log(e.value / s) for e, s in zip(f.estimates, pr.sp.start, strict=True)}


def _stack(names: tuple[str, ...], fits: list[dict[str, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread of each parameter over the fits that have it; a parameter none of them
    fits stays at its default (0) with the floor spread."""
    mu, sd = [], []
    for n in names:
        v = np.array([f[n] for f in fits if n in f])
        mu.append(float(v.mean()) if v.size else 0.0)
        sd.append(max(float(v.std()), SD_FLOOR) if v.size > 1 else SD_FLOOR)
    return np.array(mu), np.array(sd)


def _err(pr: public.Predictor, pts: list[public.Point], z: np.ndarray) -> np.ndarray:
    x = public._from_z(pr.sp, z)
    return np.array([pr.predict(p, x) / p.value - 1 for p in pts])


def held_out(args: tuple[str, dict[str, dict[str, float]]]) -> dict[str, Any]:
    name, z_all = args
    pts, pr = _points(name)
    others = [m for m in ev.MACHINES if m != name and VENDOR[m] == VENDOR[name]]
    names = tuple(pr.sp.names)
    mu, sd = _stack(names, [z_all[m] for m in others])

    def own(m: str) -> np.ndarray:
        """Machine ``m``'s fit on this machine's parameters (a missing one at its default)."""
        return np.array([z_all[m].get(n, 0.0) for n in names])

    bw = _bandwidth(name)
    sib = min(others, key=lambda m: abs(math.log(_bandwidth(m) / bw)))
    out: dict[str, Any] = {"machine": name, "points": len(pts), "sibling": sib,
                           "pooled_from": others}  # fmt: skip

    def med(z: np.ndarray) -> float:
        return float(np.median(np.abs(_err(pr, pts, z))))

    out["uncalibrated"] = med(np.zeros(len(mu)))
    out["sibling_error"] = med(own(sib))
    out["pooled"] = med(mu)
    out["own_fit"] = med(own(name))
    cross = [m for m in ev.MACHINES if VENDOR[m] != VENDOR[name]]
    every = [z_all[m] for m in ev.MACHINES if m != name]
    spread = np.array([max(math.sqrt(np.mean([f[n] ** 2 for f in every if n in f] or [0.0])),
                           SD_FLOOR) for n in names])  # fmt: skip
    priors = {
        "pooled": (mu, sd),
        # No sibling (a dataflow chip): the defaults, spread as wide as every other machine.
        "default": (np.zeros(len(mu)), spread),
        # A sibling from the wrong family: the other vendor's mean.
        "cross": _stack(names, [z_all[m] for m in cross]),
        # Every other calibrated machine, either vendor: a better default for any GPU.
        "all": _stack(names, every),
    }
    out["all"] = med(priors["all"][0])
    out["cross"] = med(priors["cross"][0])
    rows = []
    for model in sorted({p.model for p in pts}):
        cand = [p for p in pts if p.model == model]
        head = max(1 / p.value for p in cand)  # the vendor's best per-user tok/s

        def best(z: np.ndarray, cand: list[public.Point] = cand) -> float:
            x = public._from_z(pr.sp, z)
            return max(1 / pr.predict(p, x) for p in cand)

        def loss(z: np.ndarray, point: bool, m0: np.ndarray, s0: np.ndarray,
                 head: float = head) -> float:  # fmt: skip
            gap = math.log(head / best(z))  # > 0: the model is slower than the claim
            pen = gap**2 if point else max(gap, 0.0) ** 2
            return float(np.sum(((z - m0) / s0) ** 2) + pen / 0.05**2)

        row: dict[str, Any] = {"headline_model": model}
        for key, (m0, s0) in priors.items():
            for point in (False, True):
                z = minimize(loss, m0, args=(point, m0, s0), method="Nelder-Mead",
                             options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 400}).x  # fmt: skip
                row[f"{key}+{'point' if point else 'bound'}"] = med(z)
        # Interval: pooled-prior draws that meet the bound (within 5%).
        rng = np.random.default_rng(0)
        kept = [z for z in mu + sd * rng.standard_normal((DRAWS, len(mu)))
                if best(z) >= head * 0.95]  # fmt: skip
        cover = math.nan
        if len(kept) >= 20:
            preds = np.array([[pr.predict(p, public._from_z(pr.sp, z)) for p in pts]
                              for z in kept])  # fmt: skip
            lo, hi = np.quantile(preds, [0.05, 0.95], axis=0)
            meas = np.array([p.value for p in pts])
            cover = float(np.mean((meas >= lo) & (meas <= hi)))
        row["coverage_90"] = cover
        row["draws_kept"] = len(kept)
        rows.append(row)
    out["headline"] = rows
    for key in rows[0]:
        if "+" in key:
            out[key] = float(np.median([r[key] for r in rows]))
    cov = [r["coverage_90"] for r in rows if not math.isnan(r["coverage_90"])]
    out["coverage_90"] = float(np.median(cov)) if cov else math.nan
    return out


def product(name: str) -> dict[str, Any]:
    """What ships: ``lamport calibrate pooled`` on the held-out machine, from the shipped public
    vLLM calibrations of the other machines, without and with each model's headline (its best
    measured per-user speed, at that point's ISL, OSL and formats) as ``--claim-tok-s``."""
    pts, pr = _points(name)
    base = machine.load(ROOT / "machines" / f"{name}.yaml").data
    src = pooled.pool(ROOT, exclude=[name])

    def med(z: np.ndarray) -> float:
        return float(np.median(np.abs(_err(pr, pts, z))))

    plain = pooled.build(ROOT, base, src)
    rows = []
    for model in sorted({p.model for p in pts}):
        head = min((p for p in pts if p.model == model), key=lambda p: p.value)
        c = pooled.Claim(1 / head.value, model, head.isl, head.osl, head.weight_format,
                         head.kv_format)  # fmt: skip
        got = pooled.build(ROOT, base, src, c)
        rows.append({"headline_model": model, "error": med(got.z),
                     "best_tok_s": got.claim_best_tok_s, "claim_tok_s": c.tok_s})  # fmt: skip
    return {"machine": name, "pool": med(plain.z),
            "pool+claim": float(np.median([r["error"] for r in rows])), "claims": rows,
            "pooled_from": plain.pooled_from}  # fmt: skip


def main() -> int:
    with ProcessPoolExecutor() as ex:
        z_all = dict(zip(ev.MACHINES, ex.map(fitted, ev.MACHINES), strict=True))
        out = list(ex.map(held_out, [(m, z_all) for m in ev.MACHINES]))
        shipped = list(ex.map(product, ev.MACHINES))
    for r, q in zip(out, shipped, strict=True):
        r["product"] = q
    cols = ["uncalibrated", "default+bound", "default+point", "cross", "cross+bound", "all",
            "all+bound", "sibling_error", "pooled", "pooled+bound", "own_fit"]  # fmt: skip
    print("| machine | " + " | ".join(cols) + " | 90% cover |")
    print("|---" * (len(cols) + 2) + "|")
    for r in out:
        print(
            f"| {r['machine']} | "
            + " | ".join(f"{100 * r[c]:.0f}%" for c in cols)
            + f" | {100 * r['coverage_90']:.0f}% |"
        )
    print("\nWhat ships (lamport calibrate pooled, from the shipped calibrations):")
    print("| machine | uncalibrated | pool | pool + headline claim | sibling copy |")
    print("|---|---|---|---|---|")
    for r in out:
        q = r["product"]
        print(
            f"| {r['machine']} | {100 * r['uncalibrated']:.0f}% | {100 * q['pool']:.0f}% | "
            f"{100 * q['pool+claim']:.0f}% | {100 * r['sibling_error']:.0f}% |"
        )
    (Path(__file__).parent / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
