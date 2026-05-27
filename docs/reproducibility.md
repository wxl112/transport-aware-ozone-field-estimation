# Reproducibility notes

## Public test case

The repository includes `data/synthetic/`, a compact synthetic dataset that exercises the complete training and evaluation pipeline. This satisfies the public test-case requirement without redistributing large third-party data files.

## Manuscript data

The manuscript uses a public TPDC ozone-related data product cited in the paper, together with meteorological, traffic, geographic, and other exogenous covariates aggregated to the study grid. Because the complete processed study tensor is large and may be subject to source-specific redistribution terms, it is not committed directly to this repository.

Users who have access to the processed data should place the files as:

```text
data/processed_data/
  stgnn_dataset.npz
  meta.pkl
  scalers.pkl
```

The required array and metadata fields are described in `docs/user_guide.md`.

## Manuscript-style run

The single-task O3 experiment can be launched with:

```bash
python -m src.main_o3_single_task --data-dir data/processed_data --output-dir outputs/chengdu --epochs 80 --batch-size 8 --seed 9999
```

The code uses a chronological split with default ratios 0.70, 0.15, and 0.15 for training, validation, and testing. The split is applied over sliding-window samples and does not shuffle the temporal boundary between subsets.

## Randomness

The main script sets Python, NumPy, and PyTorch random seeds. CUDA deterministic settings are enabled when CUDA is available. Some GPU operations may still differ slightly across hardware, driver versions, and PyTorch/PyTorch Geometric releases.

## Limitations

The public synthetic data reproduce the code pathway, not the scientific results in the manuscript. Full numerical reproduction requires the processed Chengdu tensors generated from the data sources described in the paper.
