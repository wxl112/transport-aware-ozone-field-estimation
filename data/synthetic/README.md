# Synthetic test dataset

This directory contains a small synthetic dataset used only for installation
checks, tutorials, and repository review. It does not contain the Chengdu data
used for the manuscript results.

Files expected by the training code:

- `stgnn_dataset.npz`: arrays `X`, `y`, and `X_geo`.
- `meta.pkl`: region IDs, feature names, target names, and wind feature indices.
- `scalers.pkl`: fitted scikit-learn scalers for inverse transformation.

To regenerate the files:

```bash
python scripts/generate_synthetic_dataset.py --output-dir data/synthetic
```
