# 0023: A pooled calibration for GPUs without public runs, opt-in

- **Status:** accepted, 2026-12-27. Issue #362.
- **Context:**
  - A machine with no published serving runs plans on its defaults. On the six public vLLM GPUs, the defaults predict TPOT 40–58% too fast (median error; the bias is in the same direction on every machine), because the HBM efficiency, hop latency and host overhead they assume are all optimistic.
  - #362 proposed treating a vendor headline speed as a one-sided bound averaged over the unknowns (batch, precision, speculation), pooled with the parameters of machines in the same family. Its kill gates: a 10-point gain over uncalibrated on four of six machines, sensible 90% interval coverage, and a win over copying the nearest sibling's calibration.

## What the tests found

The test is `experiments/vendor_claims/headline.py`, on the vLLM TPOT corpus. Each GPU is held out in turn. Its only input is a synthetic headline: the best measured per-user speed (1 ÷ mean TPOT) for one model, with its batch, TP and concurrency left unstated. The result is scored on the GPU's full corpus. "Pool" is exactly what `lamport calibrate pooled` writes, built from the shipped calibrations of the other five machines.

| Median TPOT error | H100 | H200 | B200 | MI300X | MI325X | MI355X |
|---|---|---|---|---|---|---|
| Uncalibrated | 40% | 45% | 47% | 54% | 58% | 54% |
| Pool | 23% | 8% | 22% | 23% | 25% | 12% |
| Pool + headline bound | 14% | 7% | 9% | 23% | 25% | 12% |
| Nearest same-vendor machine's calibration | 7% | 6% | 21% | 13% | 19% | 42% |
| Headline bound on the defaults | 40% | 45% | 47% | 54% | 58% | 54% |
| Its own fit (the floor) | 4% | 5% | 6% | 12% | 17% | 9% |

There's also an external check, `a100_nim.py`. A100 has no shipped vLLM calibration. On NVIDIA NIM's 32 usable Llama-3.1-70B A100 inter-token latencies, which no fit used, the pool cuts median error from 40.5% to 9.8%.

Against the gates:

1. **Gain over uncalibrated:** it passes on all six GPUs, by 17–42 points (26–42 with a headline), and on A100.
2. **Coverage:** it fails. Prior draws that meet the headline cover 23–68% of points against a nominal 90%. The spread across five machines is not an interval.
3. **Beating the sibling copy:** it fails on four of six. Copying the nearest same-vendor machine's calibration is better when the two fit the same overhead parameter (H100, H200, MI300X, MI325X). It's worse when they don't: B200 and MI355X fit a per-layer overhead where their siblings fit a per-step one, and the copy gives 21% and 42% there. The pool's worst case is 25%, against the copy's 42%.

The headline bound helps only when the prior is slower than the claim. It moved H100 from 23% to 14% and B200 from 22% to 9%. On the defaults it never binds, because they're already faster than any measured speed. Fitting the headline as a point instead of a bound was erratic: errors ranged from 14% to 112%.

## Decision

1. **`lamport calibrate pooled --machine M` writes a `calib-v1` file for `M`, opt-in.**
   - The pooled parameters are the stage-1 ones: HBM read efficiency, hop latency, and host or per-layer overhead.
   - Each is pooled as the mean of the other shipped vLLM calibrations' log offsets from their own defaults, matched by parameter name, and applied to `M`'s defaults.
   - A parameter no other machine fits stays at its default.
2. **`--claim-tok-s` adds a vendor headline as a lower bound.** With `--model`, `--isl` and `--osl`, the best predicted per-user speed over `M`'s TP choices at one request must reach the claim. It can only make the calibration faster.
3. **Claims are limited to what was measured.** The claim is median TPOT error of 8–25% on held-out GPUs (7–25% with a headline), against 40–58% uncalibrated. It is not a confidence interval: the file's `lo` and `hi` are the spread across machines, and both the file and the command say so.
4. **Other cost kinds are refused.** Every machine in the pool is a layerwise GPU, so a dataflow chip such as the SN40L gets an error, not a borrowed GPU calibration. For SN40L, Lamport is about 10% pessimistic against SambaNova's 198 tok/s per user (#359), which is the regime where a headline bound would bind. The public data can't test that case, so it isn't shipped.
5. **Not done here:** a same-vendor sibling copy (`--calibration` with that machine's file works today, and it wins where parameter structures match), and the one-run rescaling #362 also listed (already shown by ServeRoofline).

## Consequences

- The pool changes whenever a shipped calibration is refitted, so the file records the source calibrations' hashes (`data_sha256`).
- Real headlines may include settings the model leaves out, such as speculative decoding or a lower precision. Such a claim is faster than the test's measured best, and the bound would then make the calibration optimistic.
- vLLM only: the SGLang and TensorRT-LLM calibrations fit different overheads, and weren't tested.
