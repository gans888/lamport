"""Pooled calibration for a GPU nobody has published serving runs on (#362, decision 0023).

``lamport calibrate pooled --machine M`` writes a ``calib-v1`` file for machine ``M`` from the
shipped public vLLM calibrations of *other* machines. Each fitted stage-1 parameter (HBM read
efficiency ``bw``, the hop latency ``hop``, and the host overhead ``c0`` or, on native-FP4
machines, the per-layer overhead ``layer``) is pooled as its mean log offset from each machine's
own default, so it transfers as "a fraction of peak" or "a multiple of the default", not as an
absolute figure, and is applied to ``M``'s defaults. A parameter no other machine fits stays at
its default.

Optionally, a vendor headline (``--claim-tok-s`` per user, for ``--model`` at ``--isl`` and
``--osl``) is added as a one-sided observation: the best predicted per-user speed over the
machine's TP choices at one request must reach it. It only ever makes the calibration faster,
and only where the pool is slower than the claim.

What the evidence supports, and what it does not (``experiments/vendor_claims/``): holding out
each of the six vLLM GPUs in turn, the pool cut median TPOT error from 40-58% (uncalibrated) to
8-25%, and with a headline bound to 7-25%; on NVIDIA NIM's A100 rows, which no fit saw, from 40.5%
to 9.8%. It did not beat copying the nearest same-vendor machine's calibration on most GPUs: that
copy is 6-19% where the two fit the same overhead parameter and 21-42% where they don't. The pool's
spread across machines is not a calibrated interval (23-68% coverage of a nominal 90%), so the
file's ``lo``/``hi`` show that spread and no more. The headline bound moves the calibration only
when the pool is slower than the claim (H100 23% -> 14%, B200 22% -> 9%); real headlines can
include settings it doesn't model, such as speculative decoding. Tested on layerwise GPUs only:
other cost kinds (dataflow chips) are refused.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from lamport import machine, public

STAGE1 = ("bw", "hop", "c0")
SD_FLOOR = 0.10  # log units: a handful of machines can agree by chance


@dataclass(frozen=True)
class Source:
    """One shipped calibration in the pool: its machine and its parameters' log offsets."""

    machine: str
    cost_kind: str
    offsets: dict[str, float]
    data_sha256: str


def _load(path: Path) -> dict[str, Any]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != "calib-v1":
        raise ValueError(f"{path}: not a calib-v1 file")
    return doc


def offsets(base: dict[str, Any], doc: dict[str, Any], engine: str = "vllm") -> dict[str, float]:
    """The log offsets from ``base``'s defaults of the stage-1 parameters ``doc`` fits (the
    inverse of ``public.to_calibration``)."""
    sp = public.space(base, STAGE1, engine=engine)
    start = dict(zip(sp.names, sp.start, strict=True))
    out: dict[str, float] = {}
    tier = (doc.get("tier_read_bytes_per_s") or {}).get(sp.tier)
    if tier is not None:
        out["bw"] = math.log(float(tier["value"]) / sp.nominal_bw / start["bw"])
    alpha = (doc.get("alpha_s") or {}).get(sp.level) if sp.level is not None else None
    if alpha is not None and "hop" in start:
        out["hop"] = math.log(float(alpha["value"]) / start["hop"])
    if doc.get("c0_s") is not None and doc["c0_s"].get("n", 1) > 0:
        out["c0"] = math.log(float(doc["c0_s"]["value"]) / public.DEFAULT_C0_S)
    if doc.get("overhead_layer_s") is not None:
        out["layer"] = math.log(float(doc["overhead_layer_s"]["value"]) / public.DEFAULT_LAYER_S)
    return out


def pool(
    root: str | Path, engine: str = "vllm", exclude: Sequence[str] = (),
    directory: str | Path | None = None,
) -> list[Source]:  # fmt: skip
    """Every shipped public calibration on ``engine`` except ``exclude``'s machines."""
    root = Path(root)
    out = []
    for r in public.shipped(directory):
        if r.engine != engine or r.machine in exclude or not r.path.is_file():
            continue
        base = machine.load(root / "machines" / f"{r.machine}.yaml").data
        doc = _load(r.path)
        out.append(Source(r.machine, str(base.get("cost_kind", "layerwise")),
                          offsets(base, doc, engine), str(doc["data_sha256"])))  # fmt: skip
    return out


@dataclass(frozen=True)
class Claim:
    """A vendor headline: ``tok_s`` per user for ``model`` at ``isl`` and ``osl`` tokens."""

    tok_s: float
    model: str
    isl: int
    osl: int
    weight_format: str = "bf16"
    kv_format: str = "bf16"


@dataclass(frozen=True)
class Pooled:
    """The pooled parameters for one machine and how they were reached."""

    names: tuple[str, ...]
    mu: np.ndarray  # pooled log offsets, per name
    sd: np.ndarray  # their spread across the pool (floored)
    z: np.ndarray  # after the claim bound (= mu without a claim)
    pooled_from: dict[str, list[str]]  # machines behind each name
    claim_best_tok_s: tuple[float, float] | None  # best predicted (before, after) the bound


def _tp_choices(base: dict[str, Any]) -> list[int]:
    n = int(base["device_count"])
    return [t for t in (1, 2, 4, 8, 16, 32, 64) if t <= n and n % t == 0]


def best_tok_s(pr: public.Predictor, z: np.ndarray, c: Claim, tps: Sequence[int]) -> float:
    """The best predicted per-user decode speed (1 / mean TPOT) at one request over ``tps``;
    0 if none fits."""
    x = public._from_z(pr.sp, z)
    best = 0.0
    src = public.Source("claim", "primary-vendor", "", "page")
    for tp in tps:
        p = public.Point("claim", src, "vllm", c.model, pr.base["name"], tp, "tpot", "mean", 1.0,
                         1, c.isl, c.osl, weight_format=c.weight_format,
                         kv_format=c.kv_format)  # fmt: skip
        try:
            best = max(best, 1.0 / pr.predict(p, x))
        except ValueError:
            continue  # doesn't fit at this TP
    return best


def _project(pr: public.Predictor, mu: np.ndarray, sd: np.ndarray, claim: Claim,
             tps: Sequence[int], *, iterations: int = 30) -> np.ndarray:  # fmt: skip
    """The smallest move from ``mu`` (in units of ``sd``) that brings the best predicted speed
    up to the claim: minimise ``|(z - mu) / sd|^2`` subject to ``log best(z) = log claim``, by
    Gauss-Newton on the linearised constraint (a parameter held at a bound has no gradient and
    stays put). Stops within 0.1% of the claim, or when the claim can't be reached."""
    target = math.log(claim.tok_s)
    w = sd**2
    z = mu.copy()
    for _ in range(iterations):
        h = math.log(best_tok_s(pr, z, claim, tps))
        if h >= target - 1e-3:
            break
        g = np.empty_like(z)
        for j in range(z.size):
            dz = np.zeros_like(z)
            dz[j] = 1e-4
            g[j] = (math.log(best_tok_s(pr, z + dz, claim, tps)) - h) / 1e-4
        den = float(g @ (w * g))
        if den <= 1e-12:
            break  # nothing left to move
        lam = (target - h + float(g @ (z - mu))) / den
        nz = mu + lam * w * g
        if np.allclose(nz, z, atol=1e-6):
            break
        z = nz
    return z


def build(
    root: str | Path, base: dict[str, Any], sources: Sequence[Source], claim: Claim | None = None,
    *, engine: str = "vllm",
) -> Pooled:  # fmt: skip
    """Pool ``sources`` onto ``base`` (refusing another cost kind), then apply ``claim``."""
    kind = str(base.get("cost_kind", "layerwise"))
    same = [s for s in sources if s.cost_kind == kind and s.machine != base["name"]]
    if not same:
        raise ValueError(f"{base['name']}: no shipped {engine} calibration of cost kind {kind} "
                         "to pool from (pooling is tested on layerwise GPUs only)")  # fmt: skip
    sp = public.space(base, STAGE1, engine=engine)
    mu, sd, used = [], [], {}
    for n in sp.names:
        have = [(s.machine, s.offsets[n]) for s in same if n in s.offsets]
        v = np.array([x for _, x in have])
        mu.append(float(v.mean()) if v.size else 0.0)
        sd.append(max(float(v.std()), SD_FLOOR) if v.size > 1 else SD_FLOOR)
        used[n] = [m for m, _ in have]
    mu_a, sd_a = np.array(mu), np.array(sd)
    z = mu_a.copy()
    got = None
    if claim is not None:
        if not (math.isfinite(claim.tok_s) and claim.tok_s > 0):
            raise ValueError("--claim-tok-s must be > 0")
        pr = public.Predictor(Path(root), base, sp)
        tps = _tp_choices(base)
        before = best_tok_s(pr, mu_a, claim, tps)
        if before <= 0:
            raise ValueError(f"{claim.model} fits on no TP choice of {base['name']}")
        if before < claim.tok_s:
            z = _project(pr, mu_a, sd_a, claim, tps)
        got = (before, best_tok_s(pr, z, claim, tps))
    return Pooled(tuple(sp.names), mu_a, sd_a, z, used, got)


def document(base: dict[str, Any], p: Pooled, sources: Sequence[Source],
             claim: Claim | None = None, *, engine: str = "vllm") -> dict[str, Any]:  # fmt: skip
    """The ``calib-v1`` document: each pooled parameter with its spread across the pool as
    ``lo``/``hi`` (not a confidence interval) and the machines behind it as ``n``."""
    sp = public.space(base, STAGE1, engine=engine)
    x = public._from_z(sp, p.z)
    lo = public._from_z(sp, p.z - 1.96 * p.sd)
    hi = public._from_z(sp, p.z + 1.96 * p.sd)
    v = {n: (float(x[i]), float(min(lo[i], hi[i])), float(max(lo[i], hi[i])),
             len(p.pooled_from[n])) for i, n in enumerate(p.names) if p.pooled_from[n]}  # fmt: skip
    canon = json.dumps(sorted(s.data_sha256 for s in sources
                              if any(s.machine in m for m in p.pooled_from.values())))  # fmt: skip
    who = sorted({m for ms in p.pooled_from.values() for m in ms})
    env = (f"pooled calibration (lamport calibrate pooled): {engine} public calibrations of "
           f"{', '.join(who)}; not fitted to {base['name']}. Held-out median TPOT error "
           "8-25% on six GPUs (decision 0023); lo/hi are the spread across machines, not an "
           "interval")  # fmt: skip
    if claim is not None and p.claim_best_tok_s is not None:
        env += (f"; vendor headline {claim.tok_s:g} tok/s per user ({claim.model}, ISL "
                f"{claim.isl}, OSL {claim.osl}) as a lower bound: best predicted "
                f"{p.claim_best_tok_s[0]:.1f} -> {p.claim_best_tok_s[1]:.1f}")  # fmt: skip
    doc: dict[str, Any] = {
        "schema": "calib-v1",
        "machine": base["name"],
        "data_sha256": hashlib.sha256(canon.encode()).hexdigest(),
        "environment": env,
        "tier_read_bytes_per_s": {},
        "efficiency": {},
        "overhead_layer_s": None,
        "c0_s": None,
        "c1_s": None,
        "alpha_s": {},
        "beta_bytes_per_s": {},
    }
    if "bw" in v:
        b = v["bw"]
        nb = sp.nominal_bw
        doc["tier_read_bytes_per_s"][sp.tier] = public._fitted(b[0] * nb, b[1] * nb, b[2] * nb,
                                                               b[3])  # fmt: skip
    if "hop" in v and sp.level is not None:
        doc["alpha_s"][sp.level] = public._fitted(*v["hop"])
    if "c0" in v:
        doc["c0_s"] = public._fitted(*v["c0"])
        doc["c1_s"] = public._fitted(public.DEFAULT_C1_S, public.DEFAULT_C1_S,
                                     public.DEFAULT_C1_S, 0)  # fmt: skip
    if "layer" in v:
        doc["overhead_layer_s"] = public._fitted(*v["layer"])
    return doc
