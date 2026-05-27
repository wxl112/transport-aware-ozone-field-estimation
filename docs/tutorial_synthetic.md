# Tutorial: running the synthetic example

This tutorial verifies that installation, data loading, graph construction, training, and evaluation work end to end.

## 1. Install dependencies

```bash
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

## 2. Regenerate the synthetic dataset

The repository already includes the synthetic data. Regeneration is optional:

```bash
python scripts/generate_synthetic_dataset.py --output-dir data/synthetic
```

## 3. Train and evaluate

```bash
python -m src.main_o3_single_task --data-dir data/synthetic --output-dir outputs/synthetic --epochs 3 --batch-size 8 --device cpu
```

## 4. Inspect outputs

After the run, inspect:

```text
outputs/synthetic/checkpoints/
outputs/synthetic/logs/
outputs/synthetic/results/
```

The JSON report in `outputs/synthetic/results/` contains the configuration and test metrics. The `.npy` files contain inverse-transformed reference and predicted O3 arrays.

## 5. Run ablation examples

Disable dynamic edge attributes:

```bash
python -m src.main_o3_single_task --data-dir data/synthetic --output-dir outputs/no_edge --epochs 3 --device cpu --no-edge-attr
```

Enable positional encodings:

```bash
python -m src.main_o3_single_task --data-dir data/synthetic --output-dir outputs/with_pe --epochs 3 --device cpu --use-pe
```
