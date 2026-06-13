# bfVAE and LSSI Reproducibility Code

This repository provides  code for the paper
[A Unified Latent Space Disentanglement VAE Framework with Robust Disentanglement Effectiveness Evaluation](https://arxiv.org/abs/2603.11242), including code to train
bfVAE models, compute FVH-LT and DBSR-LS, align matrices across runs with GAS,
and summarize the aligned matrices with LSSI scores.

The repository is organized into three parts:

- `tabular/`: tabular bfVAE training and FVH-LT / DBSR-LS analysis utilities.
- `lssi/`: standalone LSSI metric implementation.
- `image/`: MNIST and CelebA training and FVH-LT / DBSR-LS workflow scripts.

Generated checkpoints, aligned results, and figures are not included. They are
written to user-specified output folders.

## Installation

Install the required Python packages from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Repository Structure

```text
tabular/
  code/
    bfvae_cv.py                 # bfVAE / VAE-family training helpers
    fa15_structure_methods.py   # FVH-LT, DBSR-LS, and GAS alignment utilities
    mlp_bf_VAE.py               # fully connected tabular VAE model
    data.py                     # tabular Dataset wrapper
    discriminator.py            # TC discriminator
    utils.py                    # shared utilities
  data/
    FA15/
      FA15.csv
      FA15_groundtruth.csv
    FA24/
      FA24.csv
    FA100/
      FA100.csv
      FA100_groundtruth.csv

lssi/
  lssi_metrics.py               # LSSI, LSSI_info, and LSSI0 computations

image/
  MNIST/code/
    train_mnist_vae_benchmark.py
    run_fvhlt_all.py
    run_dbsr_all.py
    alignment_n.py
    dirty_model.py
  CelebA/code/
    train_celeba_vae_benchmark.py
    run_fvhlt_all_celeba.py
    alignment_celeba.py
```

## Tabular Data

The bundled tabular data are:

- `tabular/data/FA15/FA15.csv`
- `tabular/data/FA15/FA15_groundtruth.csv`
- `tabular/data/FA24/FA24.csv`
- `tabular/data/FA100/FA100.csv`
- `tabular/data/FA100/FA100_groundtruth.csv`


## Tabular FVH-LT and DBSR-LS

The tabular code is provided as a Python API rather than a command-line script.
The core workflow is to load a tabular matrix as a pandas DataFrame `X`, define
the model configuration, and call the FVH-LT or DBSR-LS helper:

```python
bfvae_cfg = {
    "model_key": "fa15_bfvae",
    "model_family": "bfvae",
    "latent_dim": 5,
    "hidden_dims": [256, 128, 64],
    "dropout_rate": 0.2,
    "epochs": 150,
    "batch_size": 16,
    "beta": 0.05,
    "gamma": 5.0,
    "C_max": 15.0,
    "warmup_epochs": 0,
}

run_fvhlt_experiment(
    X_df=X,
    model_cfg=bfvae_cfg,
    output_root="results/tabular/FA15/fvhlt",
    num_runs=10,
    traversal_n_steps=1000,
    traversal_range_mode="posterior_std",
    traversal_std_multiplier=5.0,
    correlation_threshold=0.5,
)

run_dbsr_ls_experiment(
    X_df=X,
    model_cfg=bfvae_cfg,
    output_root="results/tabular/FA15/dbsr_ls",
    num_runs=10,
    lambda_S=0.01,
    lambda_B=0.01,
    correlation_threshold=0.5,
)
```

For FA100, use `tabular/data/FA100/FA100.csv`, set `latent_dim=10`, and adjust
the hyperparameters as needed. For FA24, use `tabular/data/FA24/FA24.csv`.

### Tabular Outputs

Each experiment folder contains one subfolder per run plus an aligned result
folder:

```text
results/tabular/FA15/fvhlt/fa15_bfvae/
  run_1/
  ...
  run_summary.csv
  aligned_results/

results/tabular/FA15/dbsr_ls/fa15_bfvae/
  run_1/
  ...
  run_summary.csv
  aligned_results/
```

## LSSI Scores

LSSI can be computed from any aligned FVH-LT or DBSR-LS output folder. The
function automatically detects the average matrix and recovers the reference
run information when alignment metadata are present.

```python
lssi_row = summarize_aligned_result(
    aligned_dir="results/tabular/FA15/fvhlt/fa15_bfvae/aligned_results",
    dataset="FA15",
    method="FVH-LT",
    model_name="bfVAE",
    k0=4,
)
```

For DBSR-LS, set `method="DBSR-LS"` and point `aligned_dir` to the DBSR-LS
aligned output folder.


## MNIST Pipeline

MNIST training uses `torchvision.datasets.MNIST` and can download the data
automatically. The FVH-LT and DBSR-LS scripts expect an IDX image file named
`train-images.idx3-ubyte` inside the data directory. Place that file at
`image/MNIST/data/train-images.idx3-ubyte` before running the analysis scripts.

### Step 1: Train bfVAE

```bash
python image/MNIST/code/train_mnist_vae_benchmark.py \
  --model_family bfvae \
  --data_dir image/MNIST/data \
  --output_root results/MNIST/models \
  --experiment_name bfvae \
  --num_runs 10 \
  --latent_dim 15 \
  --epochs 35 \
  --batch_size 128 \
  --learning_rate 5e-4 \
  --discriminator_learning_rate 5e-4 \
  --beta 30 \
  --gamma 5 \
  --C 30 \
  --warmup_epochs 25 \
  --reconstruction_loss mse \
  --device auto
```

Output:

```text
results/MNIST/models/bfvae/
  run_01/
    <pythae_training_folder>/
      final_model/
    summary/
      loss_history.csv
      latent_statistics.csv
      reconstruction_grid.png
  ...
```

### Step 2: Run FVH-LT

```bash
python image/MNIST/code/run_fvhlt_all.py \
  --registry results/MNIST/models/bfvae/model_registry.csv \
  --data_dir image/MNIST/data \
  --output_dir results/MNIST/fvhlt \
  --families bfvae \
  --traversal_range 2 \
  --n_samples 100 \
  --n_steps 1000 \
  --n_stats_samples 1000 \
  --device cuda
```

### Step 3: Run DBSR-LS

```bash
python image/MNIST/code/run_dbsr_all.py \
  --registry results/MNIST/models/bfvae/model_registry.csv \
  --data_dir image/MNIST/data \
  --output_dir results/MNIST/dbsr_ls \
  --families bfvae \
  --n_samples 1000 \
  --lambda_d 0.001 \
  --lambda_b 0.001 \
  --max_iter 1000 \
  --device cuda
```

### Step 4: Align Runs with GAS

```bash
python image/MNIST/code/alignment_n.py \
  --base_dir results/MNIST/fvhlt/bfvae \
  --num_runs 10 \
  --mode fvhlt \
  --output_dir results/MNIST/aligned_fvhlt/bfvae \
  --correlation_threshold 0.3

python image/MNIST/code/alignment_n.py \
  --base_dir results/MNIST/dbsr_ls/bfvae \
  --num_runs 10 \
  --mode dbsr_abs \
  --output_dir results/MNIST/aligned_dbsr_abs/bfvae \
  --correlation_threshold 0.3
```

## CelebA Pipeline

CelebA images are not included in this repository. Prepare the data directory
with the following structure:

```text
image/CelebA/data/
  50k/
    000001.jpg
    ...
  Anno/
    list_attr_celeba.txt
```

The scripts filter images using `Wearing_Hat=0` and `No_Beard=1` by default.

### Step 1: Train bfVAE

```bash
python image/CelebA/code/train_celeba_vae_benchmark.py \
  --model_family bfvae \
  --data_dir image/CelebA/data \
  --annotation_file Anno/list_attr_celeba.txt \
  --image_dir 50k \
  --output_root results/CelebA/models \
  --experiment_name bfvae \
  --num_runs 5 \
  --latent_dim 20 \
  --epochs 64 \
  --batch_size 128 \
  --learning_rate 3.5e-4 \
  --discriminator_learning_rate 3.5e-4 \
  --beta 100 \
  --gamma 10 \
  --C 125 \
  --warmup_epochs 25 \
  --reconstruction_loss mse \
  --device auto
```

Output:

```text
results/CelebA/models/bfvae/
  run_01/
    <pythae_training_folder>/
      final_model/
    summary/
      loss_history.csv
      latent_statistics.csv
  ...
  model_registry.csv
  experiment_config.json
```

### Step 2: Run FVH-LT

```bash
python image/CelebA/code/run_fvhlt_all_celeba.py \
  --registry results/CelebA/models/bfvae/model_registry.csv \
  --data_dir image/CelebA/data \
  --image_dir image/CelebA/data/50k \
  --annotation_file image/CelebA/data/Anno/list_attr_celeba.txt \
  --output_dir results/CelebA/fvhlt \
  --families bfvae \
  --num_runs 5 \
  --max_images 5000 \
  --traversal_range 1 \
  --n_samples 100 \
  --n_steps 500 \
  --n_stats_samples 1000 \
  --batch_size 32 \
  --device cuda
```

FVH-LT outputs include per-channel matrices:

```text
results/CelebA/fvhlt/bfvae/run_01/
  variance_matrix_red.csv
  variance_matrix_green.csv
  variance_matrix_blue.csv
  variance_matrix_mean.csv
  latent_statistics.csv
  heatmaps/
```

### Step 3: Align Runs with GAS

```bash
python image/CelebA/code/alignment_celeba.py \
  --base_dir results/CelebA/fvhlt/bfvae \
  --num_runs 5 \
  --mode fvhlt \
  --output_dir results/CelebA/aligned_fvhlt/bfvae \
  --correlation_threshold 0.3
```

Aligned CelebA outputs include:

```text
results/CelebA/aligned_fvhlt/bfvae/
  average_matrix_red.csv
  average_matrix_green.csv
  average_matrix_blue.csv
  average_matrix_mean.csv
  average_matrix_rgb_combined.csv
  alignment_info.txt
  individual_heatmaps/
```


