# Vendor claims and pooled calibration (#362)

These scripts test how to calibrate a GPU that has no public serving runs. Decision 0023 records what they found and what shipped (`lamport calibrate pooled`).

- `headline.py`: holds out each of the six vLLM GPUs in turn, gives it only a synthetic vendor headline (its best measured per-user speed for one model), and scores its full TPOT corpus under several calibrations: uncalibrated, the headline on the defaults, a cross-vendor or all-machine pool, the nearest sibling's calibration, a same-vendor pool, each with and without the headline, and the shipped `calibrate pooled` itself. It also reports the 90% interval coverage of prior draws that meet the headline. Writes `results.json`.
- `a100_nim.py`: an external check. A100 has no shipped vLLM calibration, and NVIDIA NIM's 32 usable Llama-3.1-70B A100 inter-token latencies are scored uncalibrated, pooled and pooled with a headline. Writes `a100_nim.json`.

`headline.py` needs `calibrations/public/corpus/inferencemax.yaml` (git-ignored, not redistributed; `experiments/public_calibration/fetch_inferencemax.py`). The outputs hold summaries only.
