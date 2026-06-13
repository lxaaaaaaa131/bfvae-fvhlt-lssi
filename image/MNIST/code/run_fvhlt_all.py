#!/usr/bin/env python3
"""
run_fvhlt_all.py - Run FVH-LT analysis on all models in model_registry.csv
===========================================================================
Reads model_registry.csv, runs FVH-LT on every final_model, and saves
results organised by model_family and run_id.

Usage:
    python run_fvhlt_all.py \
        --registry   mnist_pythae_results/model_registry.csv \
        --data_dir   data \
        --output_dir results/fvhlt_all \
        --traversal_range 2 \
        --n_samples  100 \
        --n_steps    1000 \
        --device     cuda

    # Run only specific model families:
    python run_fvhlt_all.py \
        --registry   mnist_pythae_results/model_registry.csv \
        --data_dir   data \
        --output_dir results/fvhlt_all \
        --families   bfvae beta_vae \
        --device     cuda

Output layout:
    results/fvhlt_all/
        bfvae/
            run_01/  latent_statistics.csv  variance_matrix.csv  heatmaps/
            run_02/  ...
            ...
            run_10/
        beta_vae/
            run_01/  ...
        ...
        summary/
            all_latent_statistics.csv   (all runs, all models, long format)
            mean_variance_per_model.csv (mean variance matrix per model family)
"""

import os
import sys
import json
import argparse
import struct
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from datetime import datetime
import glob

try:
    from pythae.models import AutoModel
except ImportError:
    print("Missing required packages. Please install: pip install pythae torch")
    sys.exit(1)


# =====================================================================
# DATA LOADING
# =====================================================================
def load_mnist(data_dir):
    filepath = os.path.join(data_dir, "train-images.idx3-ubyte")
    print(f"Loading MNIST from: {filepath}")
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        sys.exit(1)

    with open(filepath, 'rb') as f:
        struct.unpack('>I', f.read(4))[0]
        num_images = struct.unpack('>I', f.read(4))[0]
        num_rows   = struct.unpack('>I', f.read(4))[0]
        num_cols   = struct.unpack('>I', f.read(4))[0]
        buffer = f.read(num_images * num_rows * num_cols)
        images = np.frombuffer(buffer, dtype=np.uint8).copy()
        images = images.reshape(num_images, num_rows, num_cols)
        images = torch.from_numpy(images).float() / 255.0
        images = images.unsqueeze(1)  # (N, 1, 28, 28)

    print(f"   Loaded {len(images):,} images {images.shape}")
    return images


# =====================================================================
# MODEL LOADING
# =====================================================================
def load_model(model_path, device):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path does not exist: {model_path}")
    model = AutoModel.load_from_folder(model_path)
    model.to(device)
    model.eval()
    return model


# =====================================================================
# LATENT STATISTICS
# =====================================================================
def compute_latent_statistics(model, dataset, device, n_samples=1000):
    n_samples = min(n_samples, len(dataset))
    indices = torch.randperm(len(dataset))[:n_samples]
    images  = dataset[indices].to(device)

    with torch.no_grad():
        # Use model.encoder directly (bypasses forward/TC term) — works for
        # all model families including FactorVAE/bfvae with batch size >= 1
        enc     = model.encoder(images)
        mu      = enc.embedding
        log_var = enc.log_covariance
        var     = torch.exp(log_var)

    kl = (0.5 * (mu.pow(2) + var - log_var - 1)).mean(dim=0).cpu().numpy()

    latent_dim = model.model_config.latent_dim
    return pd.DataFrame({
        "Latent_Dimension" : [f"Latent_{i+1}" for i in range(latent_dim)],
        "Mean_Mu"          : mu.mean(dim=0).cpu().numpy(),
        "Mean_LogVar"      : log_var.mean(dim=0).cpu().numpy(),
        "Mean_Variance"    : var.mean(dim=0).cpu().numpy(),
        "KL_Divergence"    : kl,
    })


# =====================================================================
# LATENT TRAVERSAL
# =====================================================================
def latent_traversal_variance(model, dataset, device,
                               traversal_range=2, n_samples=100, n_steps=1000):
    latent_dim = model.model_config.latent_dim
    cumulative_variance = np.zeros((latent_dim, 784))

    n_samples    = min(n_samples, len(dataset))
    sample_idx   = torch.randperm(len(dataset))[:n_samples]

    # FactorVAE/bfvae forward() requires batch size >= 2 (TC discriminator term).
    # Detect this once before the loop and use the appropriate encode function.
    is_factor_vae = model.__class__.__name__ in ("FactorVAE", "BFFactorVAE")

    for idx in tqdm(sample_idx, desc="  Traversing", leave=False):
        sample = dataset[idx : idx+1].to(device)

        with torch.no_grad():
            if is_factor_vae:
                # Bypass forward() — call encoder directly to get mu
                z = model.encoder(sample).embedding  # (1, latent_dim)
            else:
                z = model.embed(sample)              # (1, latent_dim)

        for dim in range(latent_dim):
            center = z[0, dim].item()
            values = np.linspace(center - traversal_range,
                                 center + traversal_range, n_steps)
            recons = []
            for v in values:
                zt = z.clone()
                zt[0, dim] = float(v)
                with torch.no_grad():
                    r = model.decoder(zt).reconstruction.view(-1).cpu().numpy()
                recons.append(r)

            cumulative_variance[dim] += np.var(np.array(recons), axis=0)

    return cumulative_variance / n_samples


# =====================================================================
# VISUALISATION
# =====================================================================
def plot_heatmaps(variance_matrix, output_dir, title_prefix=""):
    os.makedirs(output_dir, exist_ok=True)
    latent_dim = variance_matrix.shape[0]
    vmin, vmax = variance_matrix.min(), variance_matrix.max()

    # Individual
    for i in range(latent_dim):
        fig, ax = plt.subplots(figsize=(5, 5))
        sns.heatmap(variance_matrix[i].reshape(28, 28),
                    cmap="viridis", cbar=True, ax=ax, vmin=vmin, vmax=vmax)
        ax.set_title(f"{title_prefix} Latent {i+1}", fontsize=13)
        ax.set_xticks([]); ax.set_yticks([])
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"latent_{i+1:02d}_heatmap.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()

    # Combined
    cols = min(5, latent_dim)
    rows = int(np.ceil(latent_dim / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*4))
    axes = np.array(axes).reshape(rows, cols).flatten()

    for i in range(latent_dim):
        sns.heatmap(variance_matrix[i].reshape(28, 28),
                    cmap="viridis", ax=axes[i], cbar=False, vmin=vmin, vmax=vmax)
        axes[i].set_title(f"Latent {i+1}", fontsize=11)
        axes[i].set_xticks([]); axes[i].set_yticks([])
    for i in range(latent_dim, len(axes)):
        axes[i].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap="viridis",
                                norm=plt.Normalize(vmin=vmin, vmax=vmax))
    plt.colorbar(sm, ax=axes[:latent_dim], shrink=0.6)
    plt.suptitle(f"{title_prefix} — All Latent Dimensions", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "combined_heatmaps.png"),
                dpi=150, bbox_inches='tight')
    plt.close()


# =====================================================================
# PROCESS ONE MODEL RUN
# =====================================================================
def process_one_run(row, mnist_data, device, output_dir, args):
    """
    Run full FVH-LT pipeline for a single row from model_registry.csv.
    Returns a flat dict of summary stats, or None on failure.
    """
    model_family = row["model_family"]
    run_id       = int(row["run_id"])
    model_path   = row["final_model_dir"]

    run_out = os.path.join(output_dir, model_family, f"run_{run_id:02d}")
    os.makedirs(run_out, exist_ok=True)

    # Skip if already done
    done_flag = os.path.join(run_out, "done.flag")
    if os.path.exists(done_flag):
        print(f"  [SKIP] {model_family} run {run_id} already processed")
        stats_df = pd.read_csv(os.path.join(run_out, "latent_statistics.csv"))
        var_df   = pd.read_csv(os.path.join(run_out, "variance_matrix.csv"),
                               index_col=0)
        return _make_summary_row(row, stats_df, var_df.values)

    print(f"\n  Loading {model_family} run {run_id} ...")
    print(f"    Path: {model_path}")

    try:
        model = load_model(model_path, device)
    except Exception as e:
        print(f"    ERROR loading model: {e}")
        return None

    # Latent statistics
    stats_df = compute_latent_statistics(model, mnist_data, device,
                                         n_samples=args.n_stats_samples)
    stats_df.to_csv(os.path.join(run_out, "latent_statistics.csv"), index=False)

    # Traversal variance
    var_matrix = latent_traversal_variance(
        model, mnist_data, device,
        traversal_range=args.traversal_range,
        n_samples=args.n_samples,
        n_steps=args.n_steps,
    )

    latent_dim = var_matrix.shape[0]
    var_df = pd.DataFrame(
        var_matrix,
        index=[f"Latent_{i+1}" for i in range(latent_dim)],
        columns=[f"Pixel_{i+1}" for i in range(var_matrix.shape[1])]
    )
    var_df.to_csv(os.path.join(run_out, "variance_matrix.csv"))

    # Heatmaps
    plot_heatmaps(var_matrix, os.path.join(run_out, "heatmaps"),
                  title_prefix=f"{model_family} run {run_id}")

    # Config
    with open(os.path.join(run_out, "analysis_config.json"), 'w') as f:
        json.dump({
            "model_family"   : model_family,
            "run_id"         : run_id,
            "model_path"     : model_path,
            "traversal_range": args.traversal_range,
            "n_samples"      : args.n_samples,
            "n_steps"        : args.n_steps,
            "n_stats_samples": args.n_stats_samples,
            "device"         : args.device,
            "timestamp"      : datetime.now().strftime("%Y%m%d_%H%M%S"),
        }, f, indent=2)

    # Mark done
    open(done_flag, 'w').close()

    return _make_summary_row(row, stats_df, var_matrix)


def _make_summary_row(registry_row, stats_df, var_matrix):
    """Flatten one run's results into a single summary dict."""
    return {
        "model_family"     : registry_row["model_family"],
        "run_id"           : int(registry_row["run_id"]),
        "seed"             : int(registry_row["seed"]),
        "latent_dim"       : int(registry_row["latent_dim"]),
        "beta"             : registry_row["beta"],
        "gamma"            : registry_row["gamma"],
        "C"                : registry_row["C"],
        "total_kl"         : float(stats_df["KL_Divergence"].sum()),
        "mean_kl"          : float(stats_df["KL_Divergence"].mean()),
        "max_kl"           : float(stats_df["KL_Divergence"].max()),
        "active_dims"      : int((stats_df["KL_Divergence"] > 0.1).sum()),
        "mean_variance"    : float(var_matrix.mean()),
        "max_variance"     : float(var_matrix.max()),
    }


# =====================================================================
# SUMMARY PLOTS
# =====================================================================
def save_summary_plots(summary_df, output_dir):
    """Cross-model comparison plots."""
    plots_dir = os.path.join(output_dir, "summary", "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Active dimensions per model
    fig, ax = plt.subplots(figsize=(10, 5))
    order = sorted(summary_df["model_family"].unique())
    sns.boxplot(data=summary_df, x="model_family", y="active_dims",
                order=order, ax=ax, palette="Set2")
    ax.set_title("Active Latent Dimensions per Model (KL > 0.1)", fontsize=14)
    ax.set_xlabel("Model Family")
    ax.set_ylabel("Number of Active Dimensions")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "active_dims_boxplot.png"),
                dpi=150, bbox_inches='tight')
    plt.close()

    # Mean KL divergence per model
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=summary_df, x="model_family", y="mean_kl",
                order=order, ax=ax, palette="Set2")
    ax.set_title("Mean KL Divergence per Model", fontsize=14)
    ax.set_xlabel("Model Family")
    ax.set_ylabel("Mean KL Divergence")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "mean_kl_boxplot.png"),
                dpi=150, bbox_inches='tight')
    plt.close()

    # Mean traversal variance per model
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=summary_df, x="model_family", y="mean_variance",
                order=order, ax=ax, palette="Set2")
    ax.set_title("Mean Traversal Variance per Model", fontsize=14)
    ax.set_xlabel("Model Family")
    ax.set_ylabel("Mean Pixel Variance")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "mean_variance_boxplot.png"),
                dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Summary plots saved to: {plots_dir}")


# =====================================================================
# MAIN
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Run FVH-LT on models listed in model_registry.csv",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--registry",        type=str, required=True,
                        help="Path to model_registry.csv")
    parser.add_argument("--data_dir",        type=str, required=True)
    parser.add_argument("--output_dir",      type=str, required=True)
    parser.add_argument("--traversal_range", type=float, default=2)
    parser.add_argument("--n_samples",       type=int,   default=100)
    parser.add_argument("--n_steps",         type=int,   default=1000)
    parser.add_argument("--n_stats_samples", type=int,   default=1000)
    parser.add_argument("--device",          type=str,   default="cuda",
                        choices=["cpu", "cuda"])
    parser.add_argument("--families",        type=str,   nargs="*", default=None,
                        help="Only run these model families (default: all)")
    args = parser.parse_args()

    print("\n" + "="*80)
    print("FVH-LT ANALYSIS")
    print("="*80)

    # Load registry — accepts either:
    #   (a) a single model_registry.csv file, or
    #   (b) a root directory containing per-model subfolders each with
    #       their own model_registry.csv (the training output layout)
    registry_path = args.registry
    if os.path.isdir(registry_path):
        csv_files = glob.glob(os.path.join(registry_path, "**", "model_registry.csv"),
                              recursive=True)
        if not csv_files:
            print(f"ERROR: No model_registry.csv files found under: {registry_path}")
            sys.exit(1)
        print(f"Found {len(csv_files)} model_registry.csv files:")
        for f in sorted(csv_files):
            print(f"   {f}")
        registry = pd.concat([pd.read_csv(f) for f in sorted(csv_files)],
                             ignore_index=True)
        print(f"Combined registry: {len(registry)} rows")
    else:
        registry = pd.read_csv(registry_path)
    if args.families:
        registry = registry[registry["model_family"].isin(args.families)]
        print(f"Filtering to families: {args.families}")

    total = len(registry)
    families = sorted(registry["model_family"].unique())
    print(f"Models to evaluate : {total}  ({len(families)} families × runs)")
    print(f"Families           : {families}")
    print(f"Output dir         : {args.output_dir}")
    print(f"Device             : {args.device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load MNIST once — reused for all models
    print("\n" + "="*80)
    print("LOADING MNIST DATA (once)")
    print("="*80)
    mnist_data = load_mnist(args.data_dir)

    # Process every run
    summary_rows = []
    start_time   = datetime.now()

    for i, (_, row) in enumerate(registry.iterrows(), 1):
        print(f"\n{'='*80}")
        print(f"[{i}/{total}]  {row['model_family']}  run {int(row['run_id'])}")
        print(f"{'='*80}")

        result = process_one_run(row, mnist_data, args.device,
                                 args.output_dir, args)
        if result is not None:
            summary_rows.append(result)

    # Save combined summary
    summary_dir = os.path.join(args.output_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(summary_dir, "all_latent_statistics.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved combined summary to: {summary_csv}")

    # Per-family aggregate
    agg = summary_df.groupby("model_family").agg(
        mean_active_dims  = ("active_dims",   "mean"),
        std_active_dims   = ("active_dims",   "std"),
        mean_kl           = ("mean_kl",       "mean"),
        std_kl            = ("mean_kl",       "std"),
        mean_variance     = ("mean_variance", "mean"),
        std_variance      = ("mean_variance", "std"),
    ).round(4)
    agg_csv = os.path.join(summary_dir, "per_model_family_summary.csv")
    agg.to_csv(agg_csv)
    print(f"Saved per-family summary to: {agg_csv}")

    # Summary plots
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
    print("  summary/plots/active_dims_boxplot.png")
    print("  summary/plots/mean_kl_boxplot.png")
    print("  summary/plots/mean_variance_boxplot.png")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
