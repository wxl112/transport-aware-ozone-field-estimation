# User guide

## Task definition

The code estimates the target-day ozone field `Y_t` from a temporal window of exogenous drivers `X_{t-K:t}`. The input may include target-day meteorology, traffic, geographic, and other non-ozone covariates. The target ozone concentration is not included in the input tensor.

## Required input files

Each dataset directory must contain three files:

```text
stgnn_dataset.npz
meta.pkl
scalers.pkl
```

### `stgnn_dataset.npz`

Required arrays:

- `X`: shape `(T, N, F)`. Exogenous features over time, grid cells, and feature channels.
- `y`: shape `(T, N, 2)`. Two-channel pollutant target tensor. Channel 1 is O3 by default.
- `X_geo`: shape `(N, 2)`. Grid-cell coordinates, typically longitude and latitude or projected coordinates.

### `meta.pkl`

Required fields:

- `region_ids`: list of H3 cell IDs or synthetic cell IDs.
- `wind_indices`: three integer indices in `X` for wind speed, wind sine, and wind cosine.

Recommended fields:

- `dates`: list of dates.
- `feature_names`: list of feature names.
- `target_names`: target channel names.
- `T`, `N`, `F`: dataset dimensions.

### `scalers.pkl`

Required field:

- `scaler_y`: a fitted scaler with an `inverse_transform` method. It is used to recover real-valued O3 metrics after model prediction.

## Command-line options

Run:

```bash
python -m src.main_o3_single_task --help
```

Important options:

- `--data-dir`: directory containing the three input files.
- `--output-dir`: directory for checkpoints, logs, and results.
- `--epochs`: number of training epochs.
- `--batch-size`: mini-batch size.
- `--input-len`: length of the exogenous driver window.
- `--seed`: random seed.
- `--device`: `auto`, `cpu`, or `cuda`.
- `--use-pe`: enable node, time, and edge positional encodings.
- `--no-skip`: disable the target-day exogenous skip connection.
- `--no-edge-attr`: disable dynamic wind-aware edge attributes.
- `--no-temporal-attn`: disable temporal self-attention.

## Outputs

The program creates:

- `checkpoints/best_o3_model.pth`: best validation checkpoint.
- `checkpoints/final_o3_model.pth`: final checkpoint.
- `logs/history_*.json`: training and validation loss history.
- `results/o3_eval_seed*.json`: evaluation metrics and run configuration.
- `results/y_true_test.npy`: inverse-transformed O3 reference values.
- `results/y_pred_test.npy`: inverse-transformed O3 predictions.

## Expected behavior

The script first loads the dataset, builds the graph, prints tensor shapes, runs a forward-pass sanity check, trains the model, reloads the best checkpoint, and evaluates on the chronological test split.

For synthetic data, the metrics only verify that the computational pipeline runs. They should not be interpreted as scientific performance.
