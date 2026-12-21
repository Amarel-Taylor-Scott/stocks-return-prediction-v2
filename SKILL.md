---
name: stocks-return-prediction-v2
description: Evaluate expanding-window leakage-safe Rank IC stock return models.
version: 0.2.0
author: Taylor Scott Amarel (Amarel-Taylor-Scott), Teleion Labs
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [quant, time-series, rank-ic, cross-validation, stocks]
---

# Stocks Return Prediction V2

Leakage-safe expanding-window Rank IC cross-sectional stock return evaluation, causal distillation, and aligned blend court.

## When to Use

- Auditing cross-sectional return models under strict chronological expanding-window splits without lookahead leakage.
- Don't use for: Live execution orders or financial investment advice.

## Procedure

1. Inspect `SECOND_GENERATION_AUDIT.md` and `src/run_pipeline.py` via `read_file`.
2. Run `python3 -m pytest -q` via `terminal` to verify leakage-free split and formula candidate invariants.

## Verification

Confirm `python3 -m pytest -q` passes all 9 test cases cleanly.
