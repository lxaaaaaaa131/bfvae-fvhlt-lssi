#!/usr/bin/env python3
"""
alignment_celeba.py - GAS Alignment for CelebA FVH-LT and DBSR-LS Results
==========================================================================
Applies the Greedy Alignment Strategy (GAS, Algorithm 3) across multiple
training runs for either FVH-LT or DBSR-LS results on CelebA.

Differences from the MNIST version:
  - CelebA images: RGB (3, 64, 64)  →  12,288 pixels per image
  - FVH-LT variance matrices stored per channel:
      variance_matrix_red.csv / variance_matrix_green.csv / variance_matrix_blue.csv
      each shape (latent_dim, 4096)
  - DBSR D matrices: shape (12288, latent_dim)  →  transposed to (latent_dim, 12288)
  - Heatmaps rendered per RGB channel + mean-RGB combined overview

Modes:
  fvhlt        -- aligns per-channel variance matrices from FVH-LT
  dbsr_abs     -- aligns |D| matrices from DBSR-LS
  dbsr_signed  -- aligns signed D matrices from DBSR-LS

Usage:
    # FVH-LT alignment for one model family (e.g. beta_vae):
    python alignment_celeba.py \\
        --base_dir   results/fvhlt_celeba/beta_vae \\
        --num_runs   5 \\
        --mode       fvhlt \\
        --output_dir results/aligned_celeba/beta_vae_fvhlt \\
        --correlation_threshold 0.3

    # DBSR-LS |D| alignment:
    python alignment_celeba.py \\
        --base_dir   results/dbsr_celeba/beta_vae \\
        --num_runs   5 \\
        --mode       dbsr_abs \\
        --output_dir results/aligned_celeba/beta_vae_dbsr_abs

    # Run multiple families from a common root:
    python alignment_celeba.py \\
        --base_dir   results/fvhlt_celeba \\
        --num_runs   5 \\
        --mode       fvhlt \\
        --output_dir results/aligned_celeba/fvhlt \\
        --all_families

Output layout:
    results/aligned_celeba/beta_vae_fvhlt/
        average_matrix_red.csv
        average_matrix_green.csv
        average_matrix_blue.csv
        average_matrix_mean.csv          (mean across channels)
        combined_avg_heatmap_red.png
        combined_avg_heatmap_green.png
        combined_avg_heatmap_blue.png
        combined_avg_heatmap_mean.png
        combined_avg_informative_heatmap_mean.png
        individual_heatmaps/
            latent_01_avg_red.png  ... latent_20_avg_blue.png
        alignment_info.txt
"""

import argparse
import glob
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans


IMAGE_SIZE    = 64
N_PIXELS      = IMAGE_SIZE * IMAGE_SIZE          # 4096
CHANNELS      = 3
N_PIXELS_FLAT = CHANNELS * N_PIXELS              # 12288
CHANNEL_NAMES = ["red", "green", "blue"]
CHANNEL_CMAPS = ["Reds", "Greens", "Blues"]

CANONICAL_SIX = [
    "vanilla_vae", "beta_vae", "factor_vae",
    "bfvae", "dipvae_i", "dipvae_ii",
]


# =====================================================================
# DATA LOADING
# =====================================================================
def find_latest_subdir(path):
    """Return the most recently modified subdirectory under path."""
    subdirs = [d for d in glob.glob(os.path.join(path, "run_*"))
               if os.path.isdir(d)]
    if not subdirs:
        return None
    return sorted(subdirs)[-1]


def _try_load_csv(path):
    """Load a CSV as numpy array (index_col=0), return None if missing."""
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, index_col=0).values


def load_matrices_fvhlt(run_folder):
    """
    Load per-channel FVH-LT variance matrices from one run folder.

    Tries two layouts:
      Layout A (run_fvhlt_all_celeba.py output):
          run_XX/variance_matrix_red.csv   shape (latent_dim, 4096)
      Layout B (nested timestamped output):
          run_XX/fvhlt_analysis/<subdir>/variance_matrix_red.csv

    Returns dict  {channel: np.ndarray (latent_dim, 4096)}  or None on failure.
    """
    for ch in CHANNEL_NAMES:
        fname = f"variance_matrix_{ch}.csv"

        # Layout A
        candidate = os.path.join(run_folder, fname)
        if os.path.exists(candidate):
            matrices = {}
            for c in CHANNEL_NAMES:
                p = os.path.join(run_folder, f"variance_matrix_{c}.csv")
                if not os.path.exists(p):
                    return None
                matrices[c] = _try_load_csv(p)
            return matrices

        # Layout B
        nested = find_latest_subdir(os.path.join(run_folder, "fvhlt_analysis"))
        if nested:
            candidate_b = os.path.join(nested, fname)
            if os.path.exists(candidate_b):
                matrices = {}
                for c in CHANNEL_NAMES:
                    p = os.path.join(nested, f"variance_matrix_{c}.csv")
                    if not os.path.exists(p):
                        return None
                    matrices[c] = _try_load_csv(p)
                return matrices

    return None


def load_matrices_dbsr(run_folder, abs_version=True):
    """
    Load DBSR D matrix from one run folder.

    File: D_abs_matrix.csv or D_matrix.csv  shape (12288, latent_dim)
    Returned as (latent_dim, 12288) — transposed.
    Also split into per-channel slices: dict {channel: (latent_dim, 4096)}
    """
    fname = "D_abs_matrix.csv" if abs_version else "D_matrix.csv"

    # Layout A
    candidate = os.path.join(run_folder, fname)
    if not os.path.exists(candidate):
        # Layout B
        nested = find_latest_subdir(os.path.join(run_folder, "dbsr_analysis"))
        if nested:
            candidate = os.path.join(nested, fname)
        if not os.path.exists(candidate):
            return None

    D = _try_load_csv(candidate)
    if D is None:
        return None

    # D is (12288, latent_dim) — transpose to (latent_dim, 12288)
    D = D.T

    # Split into per-channel slices
    matrices = {}
    for ci, ch in enumerate(CHANNEL_NAMES):
        matrices[ch] = D[:, ci * N_PIXELS : (ci + 1) * N_PIXELS]
    return matrices


def load_kl(run_folder):
    """Load KL divergences from latent_statistics.csv in run_folder."""
    for fname in ["latent_statistics.csv"]:
        for search_dir in [run_folder,
                           find_latest_subdir(os.path.join(run_folder, "fvhlt_analysis")),
                           find_latest_subdir(os.path.join(run_folder, "dbsr_analysis"))]:
            if search_dir is None:
                continue
            p = os.path.join(search_dir, fname)
            if os.path.exists(p):
                df = pd.read_csv(p)
                col = next(
                    (c for c in ["KL_Divergence", "KL Divergence", "KL_divergence"]
                     if c in df.columns),
                    None,
                )
                if col:
                    return df[col].values
    return None


def load_all_runs(base_dir, num_runs, mode):
    """
    Load matrices and KL stats for all runs.

    Returns:
        channel_matrices : dict {channel: list of (latent_dim, 4096) arrays}
        kl_list          : list of (latent_dim,) arrays
        run_dirs         : list of run folder paths that loaded OK
    """
    channel_matrices = {ch: [] for ch in CHANNEL_NAMES}
    kl_list  = []
    run_dirs = []

    for i in range(1, num_runs + 1):
        run_folder = None
        for fmt in (f"run_{i:02d}", f"run_{i}"):
            c = os.path.join(base_dir, fmt)
            if os.path.isdir(c):
                run_folder = c
                break

        if run_folder is None:
            print(f"  WARNING: No run folder for run {i} in {base_dir}, skipping.")
            continue

        # Load matrices
        if mode == "fvhlt":
            mats = load_matrices_fvhlt(run_folder)
        elif mode == "dbsr_abs":
            mats = load_matrices_dbsr(run_folder, abs_version=True)
        else:  # dbsr_signed
            mats = load_matrices_dbsr(run_folder, abs_version=False)

        if mats is None:
            print(f"  WARNING: Could not load {mode} matrices from run {i}, skipping.")
            continue

        # Load KL
        kl = load_kl(run_folder)
        if kl is None:
            print(f"  WARNING: latent_statistics.csv not found for run {i}, skipping.")
            continue

        for ch in CHANNEL_NAMES:
            channel_matrices[ch].append(mats[ch])
        kl_list.append(kl)
        run_dirs.append(run_folder)

        latent_dim = mats[CHANNEL_NAMES[0]].shape[0]
        print(f"  run_{i:02d}: latent_dim={latent_dim}  "
              f"KL range [{kl.min():.4f}, {kl.max():.4f}]")

    return channel_matrices, kl_list, run_dirs


# =====================================================================
# GAS  (identical logic to MNIST version — operates on 1-D row vectors)
# =====================================================================
def gas_align_single_channel(matrices, kl_list, correlation_threshold=0.3,
                              ref_idx=None, ref_high=None):
    """
    Run GAS on a list of (latent_dim, n_pixels) matrices for ONE channel.

    If ref_idx and ref_high are already known (from a prior channel pass),
    they are reused — so alignment is consistent across R/G/B.

    Returns:
        aligned   : list of (latent_dim, n_pixels) aligned matrices
        ref_idx   : index of reference run
        ref_high  : list of informative dim indices in the reference run
    """
    kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)

    if ref_idx is None:
        # Determine informative dims for every run via KMeans on log-KL
        high_kl_sets = []
        for kl in kl_list:
            log_kl = np.log(kl + 1e-10)
            labels = kmeans.fit_predict(log_kl.reshape(-1, 1))
            means  = [np.mean(log_kl[labels == c]) for c in range(2)]
            high_cluster = int(np.argmax(means))
            high_kl_sets.append(
                [i for i in range(len(kl)) if labels[i] == high_cluster]
            )
        ref_idx  = int(np.argmax([len(s) for s in high_kl_sets]))
        ref_high = high_kl_sets[ref_idx]

    ref_matrix = matrices[ref_idx]

    # Re-compute high-KL sets for alignment (needed for every channel call)
    high_kl_sets = []
    for kl in kl_list:
        log_kl = np.log(kl + 1e-10)
        labels = kmeans.fit_predict(log_kl.reshape(-1, 1))
        means  = [np.mean(log_kl[labels == c]) for c in range(2)]
        high_cluster = int(np.argmax(means))
        high_kl_sets.append(
            [i for i in range(len(kl)) if labels[i] == high_cluster]
        )

    aligned = [None] * len(matrices)
    aligned[ref_idx] = ref_matrix.copy()

    for r, matrix in enumerate(matrices):
        if r == ref_idx:
            continue

        curr_high  = high_kl_sets[r]
        latent_dim = matrix.shape[0]
        assignment = {}
        used       = set()

        # Correlation sub-matrix between ref and current high-KL dims
        corr = np.full((latent_dim, latent_dim), -2.0)
        for ri in ref_high:
            for ci in curr_high:
                c = np.corrcoef(ref_matrix[ri], matrix[ci])[0, 1]
                corr[ri, ci] = 0.0 if np.isnan(c) else c

        # Greedy matching
        dims_to_match = ref_high[:]
        while dims_to_match and any(ci not in used for ci in curr_high):
            best_val, best_ri, best_ci = correlation_threshold, -1, -1
            for ri in dims_to_match:
                for ci in curr_high:
                    if ci not in used and corr[ri, ci] > best_val:
                        best_val, best_ri, best_ci = corr[ri, ci], ri, ci
            if best_ri == -1:
                break
            assignment[best_ri] = best_ci
            used.add(best_ci)
            dims_to_match.remove(best_ri)

        # Random assignment for remaining dims
        unmatched_ref  = [i for i in range(latent_dim) if i not in assignment]
        available_curr = [i for i in range(latent_dim) if i not in used]
        np.random.shuffle(available_curr)
        for ri, ci in zip(unmatched_ref, available_curr):
            assignment[ri] = ci

        aligned_matrix = np.zeros_like(matrix)
        for ri, ci in assignment.items():
            aligned_matrix[ri] = matrix[ci]
        aligned[r] = aligned_matrix

    return aligned, ref_idx, ref_high


def gas_align_celeba(channel_matrices, kl_list, correlation_threshold=0.3):
    """
    Run GAS for all three channels, enforcing consistent alignment.

    The reference run and informative dims are determined from the RED
    channel (arbitrary but consistent), then reused for GREEN and BLUE
    so the same permutation is applied to all channels.

    Returns:
        aligned_channels : dict {channel: list of aligned (latent_dim, 4096)}
        ref_idx          : index of reference run
        ref_high         : informative dim indices
    """
    print("\n" + "="*60)
    print("Running GAS — determining reference from RED channel")
    print("="*60)

    # Pass 1: RED — determines ref_idx and ref_high
    aligned_red, ref_idx, ref_high = gas_align_single_channel(
        channel_matrices["red"], kl_list, correlation_threshold,
        ref_idx=None, ref_high=None,
    )
    print(f"\nReference run : run_{ref_idx + 1}  "
          f"({len(ref_high)} informative dims: {[d+1 for d in ref_high]})")

    aligned_channels = {"red": aligned_red}

    # Pass 2: GREEN and BLUE — reuse same ref_idx and ref_high
    for ch in ["green", "blue"]:
        print(f"\nAligning {ch.upper()} channel (using same reference permutation) …")
        aligned_ch, _, _ = gas_align_single_channel(
            channel_matrices[ch], kl_list, correlation_threshold,
            ref_idx=ref_idx, ref_high=ref_high,
        )
        aligned_channels[ch] = aligned_ch

    return aligned_channels, ref_idx, ref_high


# =====================================================================
# VISUALISATION
# =====================================================================
def _combined_heatmap_celeba(matrix, latent_dim, cmap, vmin, vmax,
                              title, filepath):
    """
    Grid of latent_dim heatmaps, each reshaped to (64, 64).

    matrix : (latent_dim, 4096)
    """
    cols = min(5, latent_dim)
    rows = int(np.ceil(latent_dim / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = np.array(axes).reshape(-1)

    for k in range(latent_dim):
        sns.heatmap(
            matrix[k].reshape(IMAGE_SIZE, IMAGE_SIZE),
            cmap=cmap, ax=axes[k], cbar=False,
            vmin=vmin, vmax=vmax,
        )
        axes[k].set_title(f"Latent {k+1}", fontsize=12)
        axes[k].set_xticks([])
        axes[k].set_yticks([])

    for k in range(latent_dim, len(axes)):
        axes[k].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=plt.Normalize(vmin=vmin, vmax=vmax))
    plt.colorbar(sm, ax=axes[:latent_dim], shrink=0.6)
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()


def save_results(avg_channels, output_dir, mode, high_kl_dims):
    """
    Save averaged aligned matrices (per channel + mean), CSVs, and heatmaps.

    avg_channels : dict {channel: (latent_dim, 4096)}
    """
    os.makedirs(output_dir, exist_ok=True)

    # Mean across channels: (latent_dim, 4096)
    avg_mean = np.mean(np.stack(list(avg_channels.values())), axis=0)
    latent_dim = avg_mean.shape[0]

    # ── Colormap settings per mode ────────────────────────────────────
    if mode == "fvhlt":
        label = "Variance"
        def _cmap_settings(m):
            return CHANNEL_CMAPS[CHANNEL_NAMES.index(ch)] if ch != "mean" else "viridis", \
                   m.min(), m.max()
    elif mode == "dbsr_abs":
        label = "|D|"
        def _cmap_settings(m):
            return (CHANNEL_CMAPS[CHANNEL_NAMES.index(ch)]
                    if ch != "mean" else "Oranges"), 0, m.max()
    else:  # dbsr_signed
        label = "D (signed)"
        def _cmap_settings(m):
            vmax = np.abs(m).max()
            return "coolwarm", -vmax, vmax

    # ── Save per-channel and mean matrices ────────────────────────────
    all_matrices = {**avg_channels, "mean": avg_mean}
    all_cmaps = {
        "red"  : CHANNEL_CMAPS[0],
        "green": CHANNEL_CMAPS[1],
        "blue" : CHANNEL_CMAPS[2],
        "mean" : "viridis" if mode == "fvhlt" else
                 "Oranges" if mode == "dbsr_abs" else "coolwarm",
    }

    for ch, matrix in all_matrices.items():
        # Save CSV
        df = pd.DataFrame(
            matrix,
            index=[f"Latent_{k+1}" for k in range(latent_dim)],
            columns=[f"Pixel_{j+1}" for j in range(matrix.shape[1])],
        )
        df.to_csv(os.path.join(output_dir, f"average_matrix_{ch}.csv"))

        # Colormap and range
        cmap = all_cmaps[ch]
        if mode == "dbsr_signed":
            vmax = np.abs(matrix).max()
            vmin, vmax = -vmax, vmax
        elif mode == "dbsr_abs":
            vmin, vmax = 0, matrix.max()
        else:
            vmin, vmax = matrix.min(), matrix.max()

        # Combined heatmap — all latent dims
        _combined_heatmap_celeba(
            matrix, latent_dim, cmap, vmin, vmax,
            title=f"Averaged Aligned {label} ({ch.capitalize()}) — All Latent Dims",
            filepath=os.path.join(output_dir,
                                  f"combined_avg_heatmap_{ch}.png"),
        )

        # Combined heatmap — informative dims highlighted (zeroed elsewhere)
        if high_kl_dims and ch == "mean":
            inf_matrix = np.zeros_like(matrix)
            for k in high_kl_dims:
                inf_matrix[k] = matrix[k]
            _combined_heatmap_celeba(
                inf_matrix, latent_dim, cmap, vmin, vmax,
                title=f"Averaged Aligned {label} — Informative Dims Highlighted",
                filepath=os.path.join(output_dir,
                                      "combined_avg_informative_heatmap_mean.png"),
            )

    print(f"  Average matrices and combined heatmaps saved.")

    # ── Individual per-dimension heatmaps (mean + per-channel) ────────
    ind_dir = os.path.join(output_dir, "individual_heatmaps")
    os.makedirs(ind_dir, exist_ok=True)

    for k in range(latent_dim):
        tag = " [informative]" if high_kl_dims and k in high_kl_dims else ""

        # 3-channel side-by-side + mean
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        for ci, (ch, cmap) in enumerate(
            zip(CHANNEL_NAMES + ["mean"],
                CHANNEL_CMAPS + ["viridis" if mode == "fvhlt" else
                                  "Oranges" if mode == "dbsr_abs" else "coolwarm"])
        ):
            mat = avg_channels[ch] if ch != "mean" else avg_mean
            if mode == "dbsr_signed":
                vmax = np.abs(mat[k]).max()
                vmin_k, vmax_k = -vmax, vmax
            elif mode == "dbsr_abs":
                vmin_k, vmax_k = 0, mat[k].max()
            else:
                vmin_k, vmax_k = mat[k].min(), mat[k].max()

            sns.heatmap(
                mat[k].reshape(IMAGE_SIZE, IMAGE_SIZE),
                cmap=cmap, ax=axes[ci], cbar=True,
                vmin=vmin_k, vmax=vmax_k,
            )
            axes[ci].set_title(ch.capitalize(), fontsize=12)
            axes[ci].set_xticks([])
            axes[ci].set_yticks([])

        fig.suptitle(f"Latent {k+1}{tag} — Avg {label}", fontsize=13)
        plt.tight_layout()
        plt.savefig(
            os.path.join(ind_dir, f"latent_{k+1:02d}_avg_all_channels.png"),
            dpi=150, bbox_inches="tight",
        )
        plt.close()

    print(f"  Individual heatmaps saved to: {ind_dir}")


# =====================================================================
# RUN ONE FAMILY
# =====================================================================
def run_one_family(family_dir, num_runs, mode, output_dir,
                   correlation_threshold):
    """Load, align, and save results for one model family."""
    print(f"\n{'='*80}")
    print(f"Processing: {os.path.basename(family_dir)}  [{mode}]")
    print(f"{'='*80}")

    channel_matrices, kl_list, run_dirs = load_all_runs(
        family_dir, num_runs, mode
    )

    n_loaded = len(kl_list)
    if n_loaded < 2:
        print(f"  Need at least 2 runs — only {n_loaded} loaded. Skipping.")
        return False

    print(f"\n  Loaded {n_loaded}/{num_runs} runs successfully.")

    # Run GAS (consistent across R/G/B)
    aligned_channels, ref_idx, high_kl_dims = gas_align_celeba(
        channel_matrices, kl_list, correlation_threshold
    )

    # Average per channel
    avg_channels = {
        ch: np.mean(np.stack(aligned_channels[ch]), axis=0)
        for ch in CHANNEL_NAMES
    }
    latent_dim = list(avg_channels.values())[0].shape[0]
    print(f"\n  Averaged {n_loaded} aligned matrices. "
          f"Shape per channel: ({latent_dim}, {N_PIXELS})")
    print(f"  Informative dims (reference run_{ref_idx+1}): "
          f"{[d+1 for d in high_kl_dims]}")

    # Save outputs
    os.makedirs(output_dir, exist_ok=True)
    save_results(avg_channels, output_dir, mode, high_kl_dims)

    # alignment_info.txt
    with open(os.path.join(output_dir, "alignment_info.txt"), "w") as f:
        f.write(f"Mode             : {mode}\n")
        f.write(f"Num runs loaded  : {n_loaded}\n")
        f.write(f"Reference run    : run_{ref_idx + 1}\n")
        f.write(f"Informative dims : {[d+1 for d in high_kl_dims]}\n")
        f.write(f"Corr threshold   : {correlation_threshold}\n")
        f.write(f"\nRun directories used:\n")
        for d in run_dirs:
            f.write(f"  {d}\n")

    print(f"\n  Results saved to: {output_dir}")
    return True


# =====================================================================
# MAIN
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description="GAS Alignment for CelebA FVH-LT and DBSR-LS results",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base_dir",  type=str, required=True,
                        help="Base directory: either a single model family dir "
                             "(contains run_01 … run_N) or the root output dir "
                             "when --all_families is set")
    parser.add_argument("--num_runs",  type=int, required=True,
                        help="Number of runs to align per family")
    parser.add_argument("--mode",      type=str, required=True,
                        choices=["fvhlt", "dbsr_abs", "dbsr_signed"],
                        help="Which results to align")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for aligned results")
    parser.add_argument("--correlation_threshold", type=float, default=0.3,
                        help="Minimum correlation to accept a GAS match")
    parser.add_argument("--all_families", action="store_true",
                        help="Process model-family subdirectories found "
                             "under --base_dir")
    parser.add_argument("--families",  type=str, nargs="*", default=None,
                        help="Only process these families (used with "
                             "--all_families or auto-discovery)")
    args = parser.parse_args()

    print("\n" + "="*80)
    print(f"GAS ALIGNMENT — CelebA   mode: {args.mode}")
    print("="*80)
    print(f"base_dir             : {args.base_dir}")
    print(f"num_runs             : {args.num_runs}")
    print(f"correlation_threshold: {args.correlation_threshold}")
    print(f"output_dir           : {args.output_dir}")

    np.random.seed(42)   # reproducible random fallback assignments

    if args.all_families or args.families:
        # ── Multi-family mode ─────────────────────────────────────────
        families = args.families or CANONICAL_SIX
        successes, failures = [], []

        for family in families:
            family_dir = os.path.join(args.base_dir, family)
            if not os.path.isdir(family_dir):
                print(f"\nSkipping {family}: directory not found ({family_dir})")
                failures.append(family)
                continue

            family_out = os.path.join(args.output_dir, family)
            ok = run_one_family(
                family_dir, args.num_runs, args.mode,
                family_out, args.correlation_threshold,
            )
            (successes if ok else failures).append(family)

        print("\n" + "="*80)
        print("ALL FAMILIES COMPLETE")
        print("="*80)
        print(f"Successful : {successes}")
        if failures:
            print(f"Failed     : {failures}")

    else:
        # ── Single-family mode ────────────────────────────────────────
        ok = run_one_family(
            args.base_dir, args.num_runs, args.mode,
            args.output_dir, args.correlation_threshold,
        )
        if not ok:
            sys.exit(1)

    print("\n" + "="*80)
    print("ALIGNMENT COMPLETE")
    print("="*80)
    print("\nOutput files per family:")
    print("  average_matrix_red/green/blue/mean.csv")
    print("  combined_avg_heatmap_red/green/blue/mean.png")
    print("  combined_avg_informative_heatmap_mean.png")
    print("  individual_heatmaps/latent_XX_avg_all_channels.png")
    print("  alignment_info.txt")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
