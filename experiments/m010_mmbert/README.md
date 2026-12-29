# M010 with mmBERT

This experiment keeps M010's candidates, engineered features, XGBoost fusion, A1a/A1b protocol, decoder grid, and assertions unchanged. It replaces both mDeBERTa cross-encoders with `jhu-clsp/mmBERT-base`:

- the tagged name/address cross-encoder;
- the empty-address name-only cross-encoder.

All new checkpoints, scores, fusion files, and diagnostics are written to `experiments/m010_mmbert/artifacts`; the original M010 artifacts are read-only inputs.

Run from any directory:

```bash
experiments/m010_mmbert/run_dev.sh
experiments/m010_mmbert/run_test.sh
```

The first training command downloads the MIT-licensed base checkpoint unless `MMBERT_BASE` points to a local snapshot. Scoring is local-only. Override `CUDA_VISIBLE_DEVICES` when needed.
