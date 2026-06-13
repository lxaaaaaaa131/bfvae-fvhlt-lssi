#!/usr/bin/env python3
"""
run_fvhlt_all_celeba.py - Run FVH-LT analysis for CelebA models
================================================================
Reads model_registry.csv (one or more), runs FVH-LT on selected final_model entries,
and saves results organised by model_family and run_id.

Differences from the MNIST version:
  - CelebA images: RGB (3, 64, 64)  →  variance matrix shape: (latent_dim, 3, 4096)
  - Data loaded once from img_align_celeba/ with annotation filtering
  - Heatmaps rendered per RGB channel + combined grayscale
  - Summary statistics track per-channel variance separately

Usage:
    # Point at a training output directory (auto-discovers all registry CSVs):
    python run_fvhlt_all_celeba.py \\
        --registry   results/celeba_models \\
        --data_dir   data \\
        --annotation_file data/Anno/list_attr_celeba.txt \\
        --image_dir  data/img_align_celeba \\
        --output_dir results/fvhlt_celeba \\
        --n_samples  100 \\
        --n_steps    500 \\
        --device     cuda

    # Or point directly at a single model_registry.csv:
    python run_fvhlt_all_celeba.py \\
        --registry   results/celeba_models/beta_vae_beta20/model_registry.csv \\
        --data_dir   data \\
        --image_dir  data/img_align_celeba \\
        --output_dir results/fvhlt_celeba \\
        --device     cuda

    # Run only specific families:
    python run_fvhlt_all_celeba.py \\
        --registry   results/celeba_models \\
        --data_dir   data \\
        --image_dir  data/img_align_celeba \\
        --output_dir results/fvhlt_celeba \\
        --families   beta_vae bfvae \\
        --device     cuda

Output layout:
    results/fvhlt_celeba/
        vanilla_vae/
            run_01/  latent_statistics.csv  variance_matrix_red.csv
                     variance_matrix_green.csv  variance_matrix_blue.csv
                     heatmaps/  analysis_config.json  done.flag
            run_02/ ... run_10/
        beta_vae/  factor_vae/  bfvae/  dipvae_i/  dipvae_ii/
        summary/
            all_latent_statistics.csv
            per_model_family_summary.csv
            plots/  active_dims_boxplot.png  mean_kl_boxplot.png ...
"""

import argparse
import glob
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from tqdm import tqdm

try:
    from pythae.models import AutoModel
except ImportError:
    print("Missing required packages. Please install: pip install pythae torch")
    sys.exit(1)


IMAGE_SIZE   = 64
N_PIXELS     = IMAGE_SIZE * IMAGE_SIZE   # 4096
CHANNELS     = 3
CHANNEL_NAMES = ["red", "green", "blue"]
CHANNEL_CMAPS = ["Reds", "Greens", "Blues"]


# =====================================================================
# DATA LOADING  (CelebA)
# =====================================================================
def load_celeba_annotations(annotation_file, wearing_hat=0, no_beard=1):
    """Load list_attr_celeba.txt and return filtered image IDs."""
    print(f"  Loading annotations: {annotation_file}")
    with open(annotation_file, "r") as f:
        lines = f.readlines()
    attr_names = lines[1].strip().split()
    data = [line.strip().split() for line in lines[2:]]
    df = pd.DataFrame(data, columns=["image_id"] + attr_names)
    df[attr_names] = df[attr_names].astype(int)
    df[attr_names] = (df[attr_names] + 1) // 2   # -1/1  →  0/1

    filtered = df[(df["Wearing_Hat"] == wearing_hat) & (df["No_Beard"] == no_beard)]
    print(f"  Filtered annotations: {len(filtered)} images "
          f"(Wearing_Hat={wearing_hat}, No_Beard={no_beard})")
    return set(filtered["image_id"].values)


def load_celeba_images(image_dir, annotation_file=None,
                       wearing_hat=0, no_beard=1,
                       max_images=5000, seed=42):
    """
    Load CelebA images as a (N, 3, 64, 64) float32 tensor in [0, 1].

    Steps:
      1. Optionally filter by annotation attributes.
      2. Limit to max_images (randomly sampled for reproducibility).
      3. Load, resize to 64×64, normalise.
    """
    print(f"\nLoading CelebA images from: {image_dir}")

    all_files = sorted(
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    print(f"  Total images on disk: {len(all_files)}")

    # Filter by annotations if provided
    if annotation_file and os.path.exists(annotation_file):
        valid_ids = load_celeba_annotations(annotation_file, wearing_hat, no_beard)
        all_files = [f for f in all_files if f in valid_ids]
        print(f"  After annotation filter: {len(all_files)} images")
    else:
        print("  No annotation file — using all images")

    # Random subsample for FVH-LT (we don't need all 162k images)
    if len(all_files) > max_images:
        random.seed(seed)
        all_files = sorted(random.sample(all_files, max_images))
        print(f"  Subsampled to: {len(all_files)} images (seed={seed})")

    print(f"  Loading and preprocessing {len(all_files)} images …")
    data   = []
    failed = 0
    for fname in tqdm(all_files, desc="  Loading"):
        try:
            img = Image.open(os.path.join(image_dir, fname)).convert("RGB")
            if img.size != (IMAGE_SIZE, IMAGE_SIZE):
                img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
            arr = np.asarray(img).astype(np.float32) / 255.0
            data.append(np.transpose(arr, (2, 0, 1)))   # (3, 64, 64)
        except Exception as exc:
            failed += 1
            if failed <= 3:
                print(f"  Failed to load {fname}: {exc}")

    if failed:
        print(f"  Total failed: {failed}")

    tensor = torch.tensor(np.stack(data))   # (N, 3, 64, 64)
    print(f"  Dataset tensor shape: {tensor.shape}")
    return tensor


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
def compute_latent_statistics(model, dataset, device, n_samples=1000, batch_size=32):
    """
    Compute per-dimension mu, log_var, variance, KL divergence.
    Uses model.encoder directly (safe for FactorVAE/bfvae with batch >= 1).
    """
    n_samples = min(n_samples, len(dataset))
    indices   = torch.randperm(len(dataset))[:n_samples]
    images    = dataset[indices]

    all_mu      = []
    all_log_var = []

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            batch   = images[start : start + batch_size].to(device)
            enc     = model.encoder(batch)
            all_mu.append(enc.embedding.cpu())
            all_log_var.append(enc.log_covariance.cpu())

    mu      = torch.cat(all_mu,      dim=0)   # (N, latent_dim)
    log_var = torch.cat(all_log_var, dim=0)
    var     = torch.exp(log_var)

    kl = (0.5 * (mu.pow(2) + var - log_var - 1)).mean(dim=0).numpy()

    latent_dim = model.model_config.latent_dim
    return pd.DataFrame({
        "Latent_Dimension": [f"Latent_{i+1}" for i in range(latent_dim)],
        "Mean_Mu"         : mu.mean(dim=0).numpy(),
        "Mean_LogVar"     : log_var.mean(dim=0).numpy(),
        "Mean_Variance"   : var.mean(dim=0).numpy(),
        "KL_Divergence"   : kl,
    })


# =====================================================================
# LATENT TRAVERSAL  (CelebA: 3-channel output)
# =====================================================================
def latent_traversal_variance(model, dataset, device,
                               traversal_range=2, n_samples=100, n_steps=500,
                               batch_size=32):
    """
    FVH-LT for CelebA.

    For each sample and each latent dimension, sweep the dimension over
    [mu - range, mu + range] in n_steps steps, collect decoder outputs,
    and compute per-pixel variance across the traversal.

    Returns:
        variance_matrix: np.ndarray shape (latent_dim, 3, N_PIXELS)
            i.e. (latent_dim, 3, 4096) for 64×64 RGB
    """
    latent_dim = model.model_config.latent_dim
    # shape: (latent_dim, channels, pixels)
    cumulative_variance = np.zeros((latent_dim, CHANNELS, N_PIXELS))

    n_samples  = min(n_samples, len(dataset))
    sample_idx = torch.randperm(len(dataset))[:n_samples]

    # FactorVAE/bfvae forward() needs batch >= 2 for TC discriminator.
    # We always call encoder directly to get mu — safe for all families.
    for idx in tqdm(sample_idx, desc="  Traversing samples", leave=False):
        sample = dataset[idx : idx + 1].to(device)   # (1, 3, 64, 64)

        with torch.no_grad():
            z = model.encoder(sample).embedding       # (1, latent_dim)

        for dim in range(latent_dim):
            center = z[0, dim].item()
            values = np.linspace(
                center - traversal_range,
                center + traversal_range,
                n_steps,
            )

            # Collect all reconstructions for this dimension in batches
            # to avoid OOM on large n_steps
            recons = []   # list of (3, N_PIXELS) arrays

            for batch_start in range(0, n_steps, batch_size):
                batch_values = values[batch_start : batch_start + batch_size]
                # Build batch of z vectors: (B, latent_dim)
                zt = z.repeat(len(batch_values), 1)
                zt[:, dim] = torch.tensor(batch_values, dtype=zt.dtype,
                                          device=device)
                with torch.no_grad():
                    r = model.decoder(zt).reconstruction  # (B, 3, 64, 64)
                # Flatten spatial dims: (B, 3, 4096)
                r_flat = r.view(len(batch_values), CHANNELS, N_PIXELS).cpu().numpy()
                recons.append(r_flat)

            recons_arr = np.concatenate(recons, axis=0)  # (n_steps, 3, 4096)
            # Variance over traversal steps → (3, 4096)
            cumulative_variance[dim] += np.var(recons_arr, axis=0)

    return cumulative_variance / n_samples   # (latent_dim, 3, 4096)


# =====================================================================
# VISUALISATION
# =====================================================================
def plot_heatmaps(variance_matrix, output_dir, title_prefix=""):
    """
    Save per-dimension heatmaps (one subplot per RGB channel) plus
    a combined overview grid per channel.

    variance_matrix: (latent_dim, 3, 4096)
    """
    os.makedirs(output_dir, exist_ok=True)
    latent_dim = variance_matrix.shape[0]

    # ── Per-dimension: 3-channel side-by-side ────────────────────────
    for i in range(latent_dim):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ch in range(3):
            hm = variance_matrix[i, ch].reshape(IMAGE_SIZE, IMAGE_SIZE)
            sns.heatmap(hm, cmap=CHANNEL_CMAPS[ch], ax=axes[ch],
                        cbar=True, xticklabels=False, yticklabels=False)
            axes[ch].set_title(CHANNEL_NAMES[ch].capitalize())
        fig.suptitle(f"{title_prefix}  Latent {i+1} — FVH-LT Variance", fontsize=13)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"latent_{i+1:02d}_heatmap.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

    # ── Combined overview per channel ─────────────────────────────────
    for ch in range(3):
        cols = min(5, latent_dim)
        rows = int(np.ceil(latent_dim / cols))
        vmin = variance_matrix[:, ch, :].min()
        vmax = variance_matrix[:, ch, :].max()

        fig, axes = plt.subplots(rows, cols,
                                  figsize=(cols * 3.5, rows * 3.5))
        axes = np.array(axes).reshape(-1)

        for i in range(latent_dim):
            hm = variance_matrix[i, ch].reshape(IMAGE_SIZE, IMAGE_SIZE)
            im = axes[i].imshow(hm, cmap=CHANNEL_CMAPS[ch],
                                vmin=vmin, vmax=vmax, aspect="equal")
            axes[i].set_title(f"L{i+1}", fontsize=10)
            axes[i].axis("off")
        for i in range(latent_dim, len(axes)):
            axes[i].set_visible(False)

        sm = plt.cm.ScalarMappable(
            cmap=CHANNEL_CMAPS[ch],
            norm=plt.Normalize(vmin=vmin, vmax=vmax),
        )
        plt.colorbar(sm, ax=axes[:latent_dim], shrink=0.6, label="Variance")
        plt.suptitle(
            f"{title_prefix} — All Latent Dims  "
            f"({CHANNEL_NAMES[ch].capitalize()} channel)",
            fontsize=13,
        )
        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir,
                         f"combined_heatmaps_{CHANNEL_NAMES[ch]}.png"),
            dpi=150, bbox_inches="tight",
        )
        plt.close()

    # ── Combined grayscale (mean across channels) ─────────────────────
    mean_var = variance_matrix.mean(axis=1)   # (latent_dim, 4096)
    cols = min(5, latent_dim)
    rows = int(np.ceil(latent_dim / cols))
    vmin, vmax = mean_var.min(), mean_var.max()

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
    axes = np.array(axes).reshape(-1)

    for i in range(latent_dim):
        hm = mean_var[i].reshape(IMAGE_SIZE, IMAGE_SIZE)
        im = axes[i].imshow(hm, cmap="viridis", vmin=vmin, vmax=vmax,
                            aspect="equal")
        axes[i].set_title(f"L{i+1}", fontsize=10)
        axes[i].axis("off")
    for i in range(latent_dim, len(axes)):
        axes[i].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap="viridis",
                               norm=plt.Normalize(vmin=vmin, vmax=vmax))
    plt.colorbar(sm, ax=axes[:latent_dim], shrink=0.6, label="Mean Variance")
    plt.suptitle(f"{title_prefix} — All Latent Dims (mean RGB)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "combined_heatmaps_mean.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


# =====================================================================
# PROCESS ONE RUN
# =====================================================================
def _make_summary_row(registry_row, stats_df, variance_matrix):
    """Flatten one run's results into a single summary dict."""
    return {
        "model_family"    : registry_row["model_family"],
        "run_id"          : int(registry_row["run_id"]),
        "seed"            : int(registry_row["seed"]),
        "latent_dim"      : int(registry_row["latent_dim"]),
        "beta"            : registry_row.get("beta",  float("nan")),
        "gamma"           : registry_row.get("gamma", float("nan")),
        "C"               : registry_row.get("C",     float("nan")),
        # KL stats
        "total_kl"        : float(stats_df["KL_Divergence"].sum()),
        "mean_kl"         : float(stats_df["KL_Divergence"].mean()),
        "max_kl"          : float(stats_df["KL_Divergence"].max()),
        "active_dims"     : int((stats_df["KL_Divergence"] > 0.1).sum()),
        # Variance stats (mean across all channels and pixels)
        "mean_variance"   : float(variance_matrix.mean()),
        "max_variance"    : float(variance_matrix.max()),
        # Per-channel mean variance
        "mean_var_red"    : float(variance_matrix[:, 0, :].mean()),
        "mean_var_green"  : float(variance_matrix[:, 1, :].mean()),
        "mean_var_blue"   : float(variance_matrix[:, 2, :].mean()),
    }


def process_one_run(row, celeba_data, device, output_dir, args):
    """
    Run full FVH-LT pipeline for a single row from model_registry.csv.
    Returns a flat dict of summary stats, or None on failure.
    """
    model_family = row["model_family"]
    run_id       = int(row["run_id"])
    model_path   = row["final_model_dir"]

    run_out   = os.path.join(output_dir, model_family, f"run_{run_id:02d}")
    done_flag = os.path.join(run_out, "done.flag")
    os.makedirs(run_out, exist_ok=True)

    # ── Skip if already done ──────────────────────────────────────────
    if os.path.exists(done_flag):
        print(f"  [SKIP] {model_family} run {run_id} already processed")
        stats_df = pd.read_csv(os.path.join(run_out, "latent_statistics.csv"))
        # Re-load variance from saved per-channel CSVs
        ch_arrays = []
        for ch in CHANNEL_NAMES:
            ch_df = pd.read_csv(
                os.path.join(run_out, f"variance_matrix_{ch}.csv"),
                index_col=0,
            )
            ch_arrays.append(ch_df.values)   # (latent_dim, 4096)
        var_matrix = np.stack(ch_arrays, axis=1)  # (latent_dim, 3, 4096)
        return _make_summary_row(row, stats_df, var_matrix)

    print(f"\n  Loading {model_family} run {run_id} …")
    print(f"    Path: {model_path}")

    try:
        model = load_model(model_path, device)
    except Exception as exc:
        print(f"    ERROR loading model: {exc}")
        return None

    # ── Latent statistics ─────────────────────────────────────────────
    stats_df = compute_latent_statistics(
        model, celeba_data, device,
        n_samples=args.n_stats_samples,
        batch_size=args.batch_size,
    )
    stats_df.to_csv(os.path.join(run_out, "latent_statistics.csv"), index=False)

    # ── Traversal variance ────────────────────────────────────────────
    var_matrix = latent_traversal_variance(
        model, celeba_data, device,
        traversal_range=args.traversal_range,
        n_samples=args.n_samples,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
    )
    # var_matrix: (latent_dim, 3, 4096)

    latent_dim = var_matrix.shape[0]
    pixel_cols = [f"Pixel_{i+1}" for i in range(N_PIXELS)]
    row_labels  = [f"Latent_{i+1}" for i in range(latent_dim)]

    # Save per-channel CSVs
    for ci, ch in enumerate(CHANNEL_NAMES):
        pd.DataFrame(
            var_matrix[:, ci, :],
            index=row_labels,
            columns=pixel_cols,
        ).to_csv(os.path.join(run_out, f"variance_matrix_{ch}.csv"))

    # Save combined CSV  (latent_dim, 3*4096)
    combined_cols = [f"{ch}_pixel_{i+1}"
                     for ch in CHANNEL_NAMES for i in range(N_PIXELS)]
    pd.DataFrame(
        var_matrix.reshape(latent_dim, -1),
        index=row_labels,
        columns=combined_cols,
    ).to_csv(os.path.join(run_out, "variance_matrix_combined.csv"))

    # ── Heatmaps ──────────────────────────────────────────────────────
    plot_heatmaps(
        var_matrix,
        os.path.join(run_out, "heatmaps"),
        title_prefix=f"{model_family} run {run_id}",
    )

    # ── Config ────────────────────────────────────────────────────────
    with open(os.path.join(run_out, "analysis_config.json"), "w") as f:
        json.dump(
            {
                "model_family"   : model_family,
                "run_id"         : run_id,
                "model_path"     : model_path,
                "traversal_range": args.traversal_range,
                "n_samples"      : args.n_samples,
                "n_steps"        : args.n_steps,
                "n_stats_samples": args.n_stats_samples,
                "device"         : args.device,
                "timestamp"      : datetime.now().strftime("%Y%m%d_%H%M%S"),
            },
            f, indent=2,
        )

    open(done_flag, "w").close()
    return _make_summary_row(row, stats_df, var_matrix)


# =====================================================================
# SUMMARY PLOTS
# =====================================================================
def save_summary_plots(summary_df, output_dir):
    plots_dir = os.path.join(output_dir, "summary", "plots")
    os.makedirs(plots_dir, exist_ok=True)

    order = sorted(summary_df["model_family"].unique())

    specs = [
        ("active_dims",   "Active Latent Dimensions (KL > 0.1)",   "# Active Dims"),
        ("mean_kl",       "Mean KL Divergence per Model",           "Mean KL"),
        ("mean_variance", "Mean Traversal Variance (all channels)", "Mean Pixel Variance"),
        ("mean_var_red",  "Mean Traversal Variance — Red channel",  "Mean Pixel Variance"),
        ("mean_var_green","Mean Traversal Variance — Green channel","Mean Pixel Variance"),
        ("mean_var_blue", "Mean Traversal Variance — Blue channel", "Mean Pixel Variance"),
    ]
    for col, title, ylabel in specs:
        if col not in summary_df.columns:
            continue
        fig, ax = plt.subplots(figsize=(11, 5))
        sns.boxplot(data=summary_df, x="model_family", y=col,
                    order=order, ax=ax, palette="Set2")
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Model Family")
        ax.set_ylabel(ylabel)
        plt.xticks(rotation=20)
        plt.tight_layout()
        fname = col + "_boxplot.png"
        plt.savefig(os.path.join(plots_dir, fname), dpi=150, bbox_inches="tight")
        plt.close()

    print(f"Summary plots saved to: {plots_dir}")


# =====================================================================
# MAIN
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Run FVH-LT on CelebA models listed in model registries.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--registry",         type=str, required=True,
                        help="Path to model_registry.csv OR root dir "
                             "containing per-model subdirs (auto-discovers CSVs)")
    parser.add_argument("--data_dir",         type=str, required=True,
                        help="Root data directory")
    parser.add_argument("--image_dir",        type=str, default=None,
                        help="Image directory (absolute, or relative to cwd). "
                             "Default: data_dir/img_align_celeba")
    parser.add_argument("--annotation_file",  type=str, default=None,
                        help="Path to list_attr_celeba.txt. "
                             "Default: data_dir/Anno/list_attr_celeba.txt")
    parser.add_argument("--wearing_hat",      type=int, default=0)
    parser.add_argument("--no_beard",         type=int, default=1)
    parser.add_argument("--max_images",       type=int, default=5000,
                        help="Max CelebA images to load for FVH-LT "
                             "(random subsample, same seed every run)")
    parser.add_argument("--output_dir",       type=str, required=True)
    parser.add_argument("--traversal_range",  type=float, default=1.0)
    parser.add_argument("--n_samples",        type=int,   default=100,
                        help="Images per model for traversal (100 is good)")
    parser.add_argument("--n_steps",          type=int,   default=500,
                        help="Steps per latent dimension per sample")
    parser.add_argument("--n_stats_samples",  type=int,   default=1000)
    parser.add_argument("--batch_size",       type=int,   default=32,
                        help="Decoder batch size during traversal (reduce if OOM)")
    parser.add_argument("--device",           type=str,   default="cuda",
                        choices=["cpu", "cuda"])
    parser.add_argument("--families",         type=str,   nargs="*", default=None,
                        help="Only run these model families (default: all)")
    parser.add_argument("--num_runs",         type=int,   default=5,
                        help="Only evaluate the first N runs per family "
                             "(e.g. --num_runs 5). Default: all runs in registry.")
    args = parser.parse_args()

    # ── Resolve data paths ────────────────────────────────────────────
    data_dir = args.data_dir
    image_dir = args.image_dir or os.path.join(data_dir, "img_align_celeba")
    annotation_file = (
        args.annotation_file
        or os.path.join(data_dir, "Anno", "list_attr_celeba.txt")
    )

    print("\n" + "="*80)
    print("FVH-LT ANALYSIS — CELEBA")
    print("="*80)

    # ── Load registry ─────────────────────────────────────────────────
    registry_path = args.registry
    if os.path.isdir(registry_path):
        csv_files = sorted(
            glob.glob(os.path.join(registry_path, "**", "model_registry.csv"),
                      recursive=True)
        )
        if not csv_files:
            print(f"ERROR: No model_registry.csv found under: {registry_path}")
            sys.exit(1)
        print(f"Found {len(csv_files)} model_registry.csv files:")
        for f in csv_files:
            print(f"   {f}")
        registry = pd.concat(
            [pd.read_csv(f) for f in csv_files], ignore_index=True
        )
        print(f"Combined registry: {len(registry)} rows")
    else:
        registry = pd.read_csv(registry_path)

    if args.families:
        registry = registry[registry["model_family"].isin(args.families)]
        print(f"Filtering to families: {args.families}")

    if args.num_runs is not None:
        registry = (
            registry
            .sort_values("run_id")
            .groupby("model_family", group_keys=False)
            .head(args.num_runs)
            .reset_index(drop=True)
        )
        print(f"Limiting to first {args.num_runs} runs per family")

    total    = len(registry)
    families = sorted(registry["model_family"].unique())
    print(f"Models to evaluate : {total}  ({len(families)} families × runs)")
    print(f"Families           : {families}")
    print(f"Output dir         : {args.output_dir}")
    print(f"Image dir          : {image_dir}")
    print(f"Annotation file    : {annotation_file}")
    print(f"Max images loaded  : {args.max_images}")
    print(f"n_samples          : {args.n_samples}")
    print(f"n_steps            : {args.n_steps}")
    print(f"traversal_range    : ±{args.traversal_range}")
    print(f"num_runs filter    : {args.num_runs if args.num_runs else 'all'}")
    print(f"Device             : {args.device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load CelebA ONCE — reused for all models ──────────────────────
    print("\n" + "="*80)
    print("LOADING CELEBA DATA (once, shared across all models)")
    print("="*80)
    celeba_data = load_celeba_images(
        image_dir=image_dir,
        annotation_file=annotation_file if os.path.exists(annotation_file) else None,
        wearing_hat=args.wearing_hat,
        no_beard=args.no_beard,
        max_images=args.max_images,
        seed=42,
    )

    # ── Process every run ─────────────────────────────────────────────
    summary_rows = []
    start_time   = datetime.now()

    for i, (_, row) in enumerate(registry.iterrows(), 1):
        print(f"\n{'='*80}")
        print(f"[{i}/{total}]  {row['model_family']}  run {int(row['run_id'])}")
        print(f"{'='*80}")
        result = process_one_run(row, celeba_data, args.device,
                                 args.output_dir, args)
        if result is not None:
            summary_rows.append(result)

    # ── Save combined summary ─────────────────────────────────────────
    summary_dir = os.path.join(args.output_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)

    summary_df  = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(summary_dir, "all_latent_statistics.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved combined summary: {summary_csv}")

    # Per-family aggregate
    agg_cols = {
        "active_dims"  : ["mean", "std"],
        "mean_kl"      : ["mean", "std"],
        "mean_variance": ["mean", "std"],
        "mean_var_red" : ["mean", "std"],
        "mean_var_green": ["mean", "std"],
        "mean_var_blue": ["mean", "std"],
    }
    agg = summary_df.groupby("model_family").agg(
        **{f"{col}_{stat}": (col, stat)
           for col, stats in agg_cols.items()
           for stat in stats
           if col in summary_df.columns}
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
        print(f"  {fam}/run_01/ … run_10/  "
              "(latent_statistics.csv, variance_matrix_*.csv, heatmaps/)")
    print("  summary/all_latent_statistics.csv")
    print("  summary/per_model_family_summary.csv")
    print("  summary/plots/*.png")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
