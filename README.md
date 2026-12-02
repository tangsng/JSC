# Exact Modulus-Chain Design for CKKS — Code & Data

Source code and raw result files for the study on exact modulus-chain (and scaling-factor)
design for approximate homomorphic encryption (CKKS), solved by dynamic programming over a
Pareto frontier and validated on an NVIDIA H100 GPU.

This repository contains **only the implementation and the raw measurements**. The manuscript is
not included and will be released separately upon publication.

## Contents

- `ckks_core.py` — the CKKS scheme in exact 64-bit RNS arithmetic (PyTorch), including the
  negacyclic NTT, relinearisation, rescale-to-nearest, Galois rotations and the noise-measurement
  harness.
- `noise_model.py` — the per-slot variance model, the exact dynamic programme (Pareto frontier),
  the two problems (P1)/(P2), and the baselines (uniform, scale-filling, SEAL default, DP with a
  reserved key-switching prime).
- `run_experiments.py` — the experiment drivers `exp1` … `exp6` that produce every CSV in
  `results/`.
- `smoke_test.py`, `test_ckks.py`, `count_primes.py` — self-tests and a utility for counting NTT
  primes per class.
- `results/` — all raw measurements used in the study (`*.csv`) plus `runtime_fit.json`
  (least-squares fits of the runtime model) and `environment.json` (software versions).

## Requirements

- Python 3.10+
- PyTorch (CUDA build) — used for exact int64 tensors; a GPU is needed to reproduce the timings
- NumPy

```bash
pip install torch numpy
```

## Running

```bash
python run_experiments.py          # runs exp1..exp6 and writes results/*.csv
```

The experiments are deterministic (fixed seeds recorded in the logs). `exp1`–`exp3`, `exp6` run on
the GPU; `exp2` (analytical) and `exp4` run on the CPU.

## Notes

- All noise measurements are made in exact integer arithmetic; the model and the implementation
  share the same prime sizes, so the analytical chains are exactly the instantiated ones.
- The results directory is the single source of truth for every number reported in the study.
