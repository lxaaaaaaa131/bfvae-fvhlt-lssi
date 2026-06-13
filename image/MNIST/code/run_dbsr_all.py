#!/usr/bin/env python3
"""
run_dbsr_all.py - Run DBSR-LS analysis for models in model_registry.csv
========================================================================
Reads model_registry.csv, runs DBSR-LS on selected final_model entries, and saves
results organised by model_family and run_id.

Usage:
    # Single model family:
    python run_dbsr_all.py \
        --registry   mnist_pythae_results/bfvae_beta50_gamma10_C60_latent15_epoch35/model_registry.csv \
        --data_dir   data \
        --output_dir results/dbsr_all/bfvae \
        --device     cuda

    # Multiple families from a registry root:
    python run_dbsr_all.py \
        --registry   mnist_pythae_results \
        --data_dir   data \
        --output_dir results/dbsr_all \
        --device     cuda

Output layout:
    results/dbsr_all/
        bfvae/
            run_01/  latent_statistics.csv  D_matrix.csv  D_abs_matrix.csv
                     B_matrix.csv  heatmaps/  analysis_config.json
            run_02/  ...
            run_10/
        beta_vae/
            run_01/  ...
        ...
        summary/
            all_latent_statistics.csv
            per_model_family_summary.csv
"""

import os
import sys
import json
import glob
import argparse
import struct
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# ── Multi-task model import ──────────────────────────────────────────────────
sys.path.append(os.path.join(os.path.dirname(__file__), '../../tabular/code'))
try:
    from dirty_model import DirtyModel
except ImportError:
    print("ERROR: Could not import DirtyModel.")
    print("  Make sure dirty_model.py is on sys.path or in the same directory.")
    sys.exit(1)

try:
    from pythae.models import AutoModel
except ImportError:
    print("Missing required packages. Please install: pip install pythae torch")
    sys.exit(1)


# =====================================================================
# DATA LOADING
# =====================================================================
def load_mnist_from_idx_file(filepath):
    """Load MNIST data from IDX file format. Returns tensor of shape (N, 1, 28, 28)."""
    print(f"Loading MNIST from: {filepath}")
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        sys.exit(1)

    with open(filepath, 'rb') as f:
        struct.unpack('>I', f.read(4))[0]
        num_images = struct.unpack('>I', f.read(4))[0]
        num_rows   = struct.unpack('>I', f.read(4))[0]
        num_cols   = struct.unpack('>I', f.read(4))[0]
        buffer     = f.read(num_images * num_rows * num_cols)
        images     = np.frombuffer(buffer, dtype=np.uint8).copy()
        images     = images.reshape(num_images, num_rows, num_cols)
        images     = torch.from_numpy(images).float() / 255.0
        images     = images.unsqueeze(1)  # (N, 1, 28, 28)

    print(f"Loaded {len(images):,} images with shape {images.shape}")
    return images


# =====================================================================
# MODEL LOADING
# =====================================================================
def load_model(model_path, device='cpu'):
    """Load trained Pythae model from path."""
    print(f"\nLoading model from: {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    model = AutoModel.load_from_folder(model_path)
    model.to(device)
    model.eval()
    print(f"Model loaded. Latent dimensions: {model.model_config.latent_dim}")
    return model


# =====================================================================
# EXTRACT EMBEDDINGS
# =====================================================================
def extract_embeddings(model, dataset, device, n_samples):
    """
    Randomly sample n_samples images, extract flattened pixels (X)
    and posterior means mu_Z (Z).
    """
    print(f"\nExtracting embeddings from {n_samples} random samples...")

    n_samples = min(n_samples, len(dataset))
    indices   = torch.randperm(len(dataset))[:n_samples]
    sampled   = dataset[indices].to(device)

    model.eval()
    with torch.no_grad():
        encoder_output = model.encoder(sampled)
        mu      = encoder_output.embedding           # (n_samples, latent_dim)
        log_var = encoder_output.log_covariance      # (n_samples, latent_dim)
        var     = torch.exp(log_var)

    kl_per_dim   = 0.5 * (mu.pow(2) + var - log_var - 1)
    kl_divergence = kl_per_dim.mean(dim=0).cpu().numpy()

    X = sampled.view(n_samples, -1).cpu().numpy()   # (n_samples, 784)
    Z = mu.cpu().numpy()                             # (n_samples, latent_dim)

    print(f"X shape (pixels): {X.shape}")
    print(f"Z shape (posterior means): {Z.shape}")
    print(f"KL divergence range: [{kl_divergence.min():.4f}, {kl_divergence.max():.4f}]")

    return X, Z, kl_divergence


# =====================================================================
# VISUALISATION
# =====================================================================
def _combined_heatmap(matrix, latent_dim, cmap, vmin, vmax, title, filepath):
    """Helper to plot a combined heatmap with shared colorbar."""
    cols = min(5, latent_dim)
    rows = int(np.ceil(latent_dim / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))

    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    axes = axes.flatten()

    for k in range(latent_dim):
        sns.heatmap(matrix[:, k].reshape(28, 28), cmap=cmap, ax=axes[k],
                    cbar=False, vmin=vmin, vmax=vmax)
        axes[k].set_title(f"Latent {k+1}", fontsize=12)
        axes[k].set_xticks([])
        axes[k].set_yticks([])

    for k in range(latent_dim, len(axes)):
        axes[k].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
    plt.colorbar(sm, ax=axes[:latent_dim], shrink=0.6)
    plt.suptitle(title, fontsize=16, y=1.01)
    plt.subplots_adjust(top=0.92, right=0.88, hspace=0.4, wspace=0.3)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()


def plot_d_matrix_heatmaps(D, D_abs, output_dir):
    """Visualize both D (signed) and |D| (absolute) as 28x28 pixel heatmaps."""
    print(f"\nCreating pixel heatmaps for D and |D| matrices...")
    os.makedirs(output_dir, exist_ok=True)

    latent_dim   = D.shape[1]
    vmax_abs     = D_abs.max()
    vmax_signed  = np.abs(D).max()

    for k in range(latent_dim):
        # |D|
        plt.figure(figsize=(6, 6))
        sns.heatmap(D_abs[:, k].reshape(28, 28), cmap='Oranges', cbar=True,
                    vmin=0, vmax=vmax_abs)
        plt.title(f"Latent {k+1} |D| Pixel Association", fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"latent_{k+1}_D_abs_heatmap.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()

        # Signed D
        plt.figure(figsize=(6, 6))
        sns.heatmap(D[:, k].reshape(28, 28), cmap='coolwarm', cbar=True,
                    vmin=-vmax_signed, vmax=vmax_signed)
        plt.title(f"Latent {k+1} D Pixel Association (signed)", fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"latent_{k+1}_D_signed_heatmap.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()

    _combined_heatmap(D_abs, latent_dim, cmap='Oranges', vmin=0, vmax=vmax_abs,
                      title="All Latent Dimensions - |D| Pixel Heatmaps",
                      filepath=os.path.join(output_dir, "combined_D_abs_heatmaps.png"))

    _combined_heatmap(D, latent_dim, cmap='coolwarm',
                      vmin=-vmax_signed, vmax=vmax_signed,
                      title="All Latent Dimensions - D Pixel Heatmaps (signed)",
                      filepath=os.path.join(output_dir, "combined_D_signed_heatmaps.png"))

    print(f"Heatmaps saved to: {output_dir}")


# =====================================================================
# PROCESS ONE RUN  (wraps the dbsr.py pipeline for a single registry row)
# =====================================================================
def process_one_run(row, mnist_data, args):
    """Run full DBSR-LS pipeline for a single row from model_registry.csv."""
    model_family = row["model_family"]
    run_id       = int(row["run_id"])
    model_path   = row["final_model_dir"]

    run_out = os.path.join(args.output_dir, model_family, f"run_{run_id:02d}")
    os.makedirs(run_out, exist_ok=True)

    # Skip if already done
    done_flag = os.path.join(run_out, "done.flag")
    if os.path.exists(done_flag):
        print(f"  [SKIP] {model_family} run {run_id} already processed")
        return _load_summary_row(row, run_out)

    print(f"\n  Loading {model_family} run {run_id} ...")
    print(f"    Path: {model_path}")

    # ── Step 1: Load model ────────────────────────────────────────────
    try:
        model = load_model(model_path, args.device)
    except Exception as e:
        print(f"    ERROR loading model: {e}")
        return None

    latent_dim = model.model_config.latent_dim

    # ── Step 2: Extract embeddings ────────────────────────────────────
    X, Z, kl_divergence = extract_embeddings(
        model, mnist_data, args.device, args.n_samples
    )

    # ── Step 3: Save KL stats ─────────────────────────────────────────
    kl_df = pd.DataFrame({
        "Latent_Dimension": [f"Latent_{k+1}" for k in range(latent_dim)],
        "KL_Divergence"   : kl_divergence,
    })
    kl_df.to_csv(os.path.join(run_out, "latent_statistics.csv"), index=False)

    # ── Step 4: Fit DBSR-LS ───────────────────────────────────────────
    print(f"\n  Fitting DirtyModel: X {X.shape} -> Z {Z.shape}")
    dirty_model = DirtyModel(
        lambda_s=args.lambda_d,
        lambda_b=args.lambda_b,
        max_iter=args.max_iter,
    )
    dirty_model.fit(X, Z)
    B, D, _ = dirty_model.get_parameters()  # D is task-specific (S in DirtyModel)
    D_abs   = np.abs(D)

    print(f"  D matrix shape   : {D.shape}  (pixels x latent_dims)")
    print(f"  Nonzero in |D|   : {np.sum(D_abs > 1e-6)}")

    # ── Step 5: Save matrices ─────────────────────────────────────────
    pd.DataFrame(D,
        index  =[f"Pixel_{j+1}"  for j in range(D.shape[0])],
        columns=[f"Latent_{k+1}" for k in range(D.shape[1])],
    ).to_csv(os.path.join(run_out, "D_matrix.csv"))

    pd.DataFrame(D_abs,
        index  =[f"Pixel_{j+1}"  for j in range(D_abs.shape[0])],
        columns=[f"Latent_{k+1}" for k in range(D_abs.shape[1])],
    ).to_csv(os.path.join(run_out, "D_abs_matrix.csv"))

    pd.DataFrame(B,
        index  =[f"Pixel_{j+1}"  for j in range(B.shape[0])],
        columns=[f"Latent_{k+1}" for k in range(B.shape[1])],
    ).to_csv(os.path.join(run_out, "B_matrix.csv"))

    # ── Step 6: Heatmaps ──────────────────────────────────────────────
    plot_d_matrix_heatmaps(D, D_abs, os.path.join(run_out, "heatmaps"))

    # ── Step 7: Config ────────────────────────────────────────────────
    with open(os.path.join(run_out, "analysis_config.json"), 'w') as f:
        json.dump({
            "model_family": model_family,
            "run_id"      : run_id,
            "model_path"  : model_path,
            "n_samples"   : args.n_samples,
            "lambda_d"    : args.lambda_d,
            "lambda_b"    : args.lambda_b,
            "max_iter"    : args.max_iter,
            "device"      : args.device,
            "timestamp"   : datetime.now().strftime("%Y%m%d_%H%M%S"),
        }, f, indent=2)

    open(done_flag, 'w').close()

    return {
        "model_family"  : model_family,
        "run_id"        : run_id,
        "seed"          : int(row["seed"]),
        "latent_dim"    : latent_dim,
        "total_kl"      : float(kl_divergence.sum()),
        "mean_kl"       : float(kl_divergence.mean()),
        "max_kl"        : float(kl_divergence.max()),
        "active_dims"   : int((kl_divergence > 0.1).sum()),
        "nonzero_D"     : int(np.sum(D_abs > 1e-6)),
        "mean_abs_D"    : float(D_abs.mean()),
        "max_abs_D"     : float(D_abs.max()),
    }


def _load_summary_row(row, run_out):
    """Reconstruct summary dict from already-saved files (for skipped runs)."""
    try:
        kl_df  = pd.read_csv(os.path.join(run_out, "latent_statistics.csv"))
        D_abs  = pd.read_csv(os.path.join(run_out, "D_abs_matrix.csv"),
                             index_col=0).values
        return {
            "model_family": row["model_family"],
            "run_id"      : int(row["run_id"]),
            "seed"        : int(row["seed"]),
            "latent_dim"  : int(row["latent_dim"]),
            "total_kl"    : float(kl_df["KL_Divergence"].sum()),
            "mean_kl"     : float(kl_df["KL_Divergence"].mean()),
            "max_kl"      : float(kl_df["KL_Divergence"].max()),
            "active_dims" : int((kl_df["KL_Divergence"] > 0.1).sum()),
            "nonzero_D"   : int(np.sum(D_abs > 1e-6)),
            "mean_abs_D"  : float(D_abs.mean()),
            "max_abs_D"   : float(D_abs.max()),
        }
    except Exception:
        return None


# =====================================================================
# SUMMARY PLOTS
# =====================================================================
def save_summary_plots(summary_df, output_dir):
    plots_dir = os.path.join(output_dir, "summary", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    order = sorted(summary_df["model_family"].unique())

    for metric, ylabel, title in [
        ("active_dims", "Active Dimensions",    "Active Latent Dimensions (KL > 0.1)"),
        ("mean_kl",     "Mean KL Divergence",   "Mean KL Divergence per Model"),
        ("nonzero_D",   "Nonzero entries in D", "Sparsity of D Matrix per Model"),
        ("mean_abs_D",  "Mean |D|",             "Mean Absolute D per Model"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxplot(data=summary_df, x="model_family", y=metric,
                    order=order, ax=ax, palette="Set2")
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Model Family")
        ax.set_ylabel(ylabel)
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"{metric}_boxplot.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()

    print(f"Summary plots saved to: {plots_dir}")


# =====================================================================
# MAIN
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Run DBSR-LS on all models in model_registry.csv",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--registry",   type=str, required=True,
                        help="Path to model_registry.csv OR a root directory containing registries")
    parser.add_argument("--data_dir",   type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--n_samples",  type=int,   default=1000)
    parser.add_argument("--lambda_d",   type=float, default=0.01)
    parser.add_argument("--lambda_b",   type=float, default=0.01)
    parser.add_argument("--max_iter",   type=int,   default=1000)
    parser.add_argument("--device",     type=str,   default="cuda",
                        choices=["cpu", "cuda"])
    parser.add_argument("--families",   type=str,   nargs="*", default=None,
                        help="Only run these model families (default: all)")
    args = parser.parse_args()

    print("\n" + "="*80)
    print("DBSR-LS ANALYSIS")
    print("="*80)

    # ── Load registry ─────────────────────────────────────────────────
    registry_path = args.registry
    if os.path.isdir(registry_path):
        csv_files = glob.glob(
            os.path.join(registry_path, "**", "model_registry.csv"), recursive=True
        )
        if not csv_files:
            print(f"ERROR: No model_registry.csv found under: {registry_path}")
            sys.exit(1)
        print(f"Found {len(csv_files)} model_registry.csv files:")
        for f in sorted(csv_files):
            print(f"   {f}")
        registry = pd.concat(
            [pd.read_csv(f) for f in sorted(csv_files)], ignore_index=True
        )
        print(f"Combined registry: {len(registry)} rows")
    else:
        registry = pd.read_csv(registry_path)

    if args.families:
        registry = registry[registry["model_family"].isin(args.families)]
        print(f"Filtering to families: {args.families}")

    total    = len(registry)
    families = sorted(registry["model_family"].unique())
    print(f"\nModels to evaluate : {total}  ({len(families)} families × runs)")
    print(f"Families           : {families}")
    print(f"Output dir         : {args.output_dir}")
    print(f"Device             : {args.device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load MNIST once ───────────────────────────────────────────────
    print("\n" + "="*80)
    print("LOADING MNIST DATA (once)")
    print("="*80)
    data_file  = os.path.join(args.data_dir, "train-images.idx3-ubyte")
    mnist_data = load_mnist_from_idx_file(data_file)

    # ── Process every run ─────────────────────────────────────────────
    summary_rows = []
    start_time   = datetime.now()

    for i, (_, row) in enumerate(registry.iterrows(), 1):
        print(f"\n{'='*80}")
        print(f"[{i}/{total}]  {row['model_family']}  run {int(row['run_id'])}")
        print(f"{'='*80}")

        result = process_one_run(row, mnist_data, args)
        if result is not None:
            summary_rows.append(result)

    # ── Save combined summary ─────────────────────────────────────────
    summary_dir = os.path.join(args.output_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)

    summary_df  = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(summary_dir, "all_latent_statistics.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved combined summary: {summary_csv}")

    agg = summary_df.groupby("model_family").agg(
        mean_active_dims = ("active_dims",  "mean"),
        std_active_dims  = ("active_dims",  "std"),
        mean_kl          = ("mean_kl",      "mean"),
        std_kl           = ("mean_kl",      "std"),
        mean_nonzero_D   = ("nonzero_D",    "mean"),
        std_nonzero_D    = ("nonzero_D",    "std"),
        mean_abs_D       = ("mean_abs_D",   "mean"),
        std_abs_D        = ("mean_abs_D",   "std"),
    ).round(4)
    agg_csv = os.path.join(summary_dir, "per_model_family_summary.csv")
    agg.to_csv(agg_csv)
    print(f"Saved per-family summary: {agg_csv}")

    save_summary_plots(summary_df, args.output_dir)

    total_time = datetime.now() - start_time
    print("\n" + "="*80)
    print("ALL DONE!")
    print("="*80)
    print(f"Total time : {total_time}")
    print(f"Results in : {args.output_dir}")
    print("\nOutput structure:")
    for fam in families:
        print(f"  {fam}/run_01/ ... run_10/")
    print("  summary/all_latent_statistics.csv")
    print("  summary/per_model_family_summary.csv")
    print("  summary/plots/")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
