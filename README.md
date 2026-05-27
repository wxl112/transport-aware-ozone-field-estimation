# Dynamic Transport-Aware Ozone Field Estimation

This repository contains the code accompanying the manuscript:

**Dynamic Transport-Aware Spatiotemporal Graph Transformer for High-Resolution Urban Ozone Field Estimation**

The code trains a single-task spatiotemporal graph transformer for same-day high-resolution urban ozone field estimation from exogenous drivers. The target ozone concentration is not used as an input feature. Dynamic edge attributes encode wind projection, source-node wind speed, and distance decay over an H3-style urban grid graph.

## Repository contents

- `src/main_o3_single_task.py`: main training and evaluation entry point.
- `src/models/`: transport-aware spatiotemporal graph transformer.
- `src/data/`: dataset and chronological split DataLoader utilities.
- `src/training/`: training, checkpointing, and evaluation loop.
- `src/utils/`: metrics and graph construction utilities.
- `scripts/generate_synthetic_dataset.py`: synthetic dataset generator for public test cases.
- `data/synthetic/`: small synthetic dataset for installation checks and tutorials.
- `docs/`: user guide, reproducibility notes, and tutorial.

## License

The source code is released under the MIT License. See `LICENSE`.

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/<your-github-username>/transport-aware-ozone-field-estimation.git
cd transport-aware-ozone-field-estimation
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

PyTorch and PyTorch Geometric installation can depend on CUDA and operating system versions. If the generic installation fails, install them following the official PyTorch and PyTorch Geometric instructions for your platform, then rerun `pip install -r requirements.txt`.

## Quick start with the synthetic dataset

The repository includes a small synthetic dataset so that reviewers can run a complete training and evaluation path without accessing the manuscript data.

```bash
python -m src.main_o3_single_task --data-dir data/synthetic --output-dir outputs/synthetic --epochs 3 --batch-size 8 --device cpu
```

Expected outputs:

- `outputs/synthetic/checkpoints/`: model checkpoints.
- `outputs/synthetic/logs/`: training history.
- `outputs/synthetic/results/`: test predictions, test targets, and JSON metrics.

## Reproducing the manuscript experiments

The real processed data are expected under:

```text
data/processed_data/
  stgnn_dataset.npz
  meta.pkl
  scalers.pkl
```

The manuscript data product is derived from the public TPDC ozone dataset cited in the paper. The raw and processed study data are not bundled in this repository because of size and data-source redistribution considerations. See `docs/reproducibility.md` for the data format, processing assumptions, and the command used for the manuscript-style run.

Example command for the real processed data:

```bash
python -m src.main_o3_single_task --data-dir data/processed_data --output-dir outputs/chengdu --epochs 80 --batch-size 8 --seed 9999
```

## Computational requirements

The manuscript experiments were designed for GPU training. A typical configuration is:

- CPU: Intel Core i7 class or better.
- Memory: 16 GB RAM or more.
- GPU: NVIDIA GPU with at least 8 GB memory recommended for full Chengdu runs.
- Program language: Python.
- Main libraries: PyTorch, PyTorch Geometric, NumPy, SciPy, scikit-learn, h3.

The synthetic example can run on CPU.

## Documentation

- `docs/user_guide.md`: inputs, outputs, command-line options, and expected behavior.
- `docs/tutorial_synthetic.md`: complete walkthrough using the synthetic dataset.
- `docs/reproducibility.md`: data requirements and manuscript reproduction notes.

## Citation

If this code supports your work, please cite the accompanying manuscript after publication.
