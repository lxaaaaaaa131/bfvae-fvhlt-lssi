#!/usr/bin/env python3
"""
MNIST GAS Alignment for FVH-LT and DBSR-LS Results
===================================================
Applies the Greedy Alignment Strategy (GAS, Algorithm 3) across multiple
training runs for either FVH-LT or DBSR-LS results.

Modes:
  fvhlt       -- aligns variance matrices from FVH-LT
  dbsr_abs    -- aligns |D| matrices from DBSR-LS
  dbsr_signed -- aligns signed D matrices from DBSR-LS

Usage:
    python MNIST/code/alignment_n.py \
        --base_dir MNIST/results \
        --num_runs 3 \
        --mode fvhlt \
        --output_dir MNIST/results/aligned_fvhlt \
        --correlation_threshold 0.3

    python MNIST/code/alignment_n.py \
        --base_dir MNIST/results \
        --num_runs 3 \
        --mode dbsr_abs \
        --output_dir MNIST/results/aligned_dbsr_abs \
        --correlation_threshold 0.3
"""

import os
import sys
import argparse
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings("ignore")


# ==================== DATA LOADING ====================
def find_latest_subdir(path):
    """Return the most recently created subdirectory under path."""
    subdirs = [d for d in glob.glob(os.path.join(path, "run_*")) if os.path.isdir(d)]
    if not subdirs:
        return None
    return sorted(subdirs)[-1]


def load_matrices(base_dir, num_runs, mode):
    """
    Load matrices and KL divergences for each run.

    For fvhlt:      variance_matrix.csv   shape (latent_dim, 784)
    For dbsr_abs:   D_abs_matrix.csv      shape (784, latent_dim)
    For dbsr_signed: D_matrix.csv         shape (784, latent_dim)

    All matrices are returned as (latent_dim, 784) — transposed if needed.
    """
    file_map = {
        "fvhlt":       ("fvhlt_analysis",  "variance_matrix.csv",  False),
        "dbsr_abs":    ("dbsr_analysis",   "D_abs_matrix.csv",     True),
        "dbsr_signed": ("dbsr_analysis",   "D_matrix.csv",         True),
    }
    analysis_folder, filename, needs_transpose = file_map[mode]

    matrices, kl_list, run_dirs = [], [], []

    for i in range(1, num_runs + 1):
        # Support both zero-padded (run_01) and unpadded (run_1) folder names
        run_folder = None
        for fmt in (f"run_{i:02d}", f"run_{i}"):
            candidate = os.path.join(base_dir, fmt)
            if os.path.isdir(candidate):
                run_folder = candidate
                break

        if run_folder is None:
            print(f"  WARNING: No run folder found for run {i} in {base_dir}, skipping.")
            continue

        # Try two layouts:
        #   Layout A (run_fvhlt_all.py output): base_dir/run_01/variance_matrix.csv
        #   Layout B (original alignment.py):   base_dir/run_1/fvhlt_analysis/run_TIMESTAMP/variance_matrix.csv
        layout_a = run_folder  # files directly inside run_XX/
        layout_b_path = os.path.join(run_folder, analysis_folder)
        layout_b = find_latest_subdir(layout_b_path)  # timestamped subdir

        # Pick whichever layout has the file
        latest = None
        for candidate_dir in [layout_a, layout_b]:
            if candidate_dir and os.path.exists(os.path.join(candidate_dir, filename)):
                latest = candidate_dir
                break

        if latest is None:
            print(f"  WARNING: {filename} not found in run {i}, skipping.")
            continue

        matrix_file = os.path.join(latest, filename)
        stats_file  = os.path.join(latest, "latent_statistics.csv")

        if not os.path.exists(matrix_file):
            print(f"  WARNING: {matrix_file} not found, skipping run {i}.")
            continue
        if not os.path.exists(stats_file):
            print(f"  WARNING: {stats_file} not found, skipping run {i}.")
            continue

        matrix = pd.read_csv(matrix_file, index_col=0).values
        if needs_transpose:
            matrix = matrix.T  # (latent_dim, 784)

        stats_df = pd.read_csv(stats_file)
        kl_col = "KL_Divergence" if "KL_Divergence" in stats_df.columns else "KL Divergence"
        kl = stats_df[kl_col].values

        matrices.append(matrix)
        kl_list.append(kl)
        run_dirs.append(latest)
        print(f"  run_{i}: matrix {matrix.shape}, KL range [{kl.min():.4f}, {kl.max():.4f}]")

    return matrices, kl_list, run_dirs


# ==================== GAS ====================
def gas_align(matrices, kl_list, correlation_threshold=0.3):
    """
    Greedy Alignment Strategy (Algorithm 3 from paper).

    1. Cluster each run's LDs into informative/non-informative via KMeans on log-KL.
    2. Select reference run r* = argmax |I_r|.
    3. For each other run: greedily match high-KL dims by max correlation,
       randomly assign remaining dims.

    """
    kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)

    # Cluster each run, count informative dims
    high_kl_sets = []
    for kl in kl_list:
        log_kl = np.log(kl + 1e-10)
        labels = kmeans.fit_predict(log_kl.reshape(-1, 1))
        means = [np.mean(log_kl[labels == c]) for c in range(2)]
        high_cluster = int(np.argmax(means))
        high_kl_sets.append([i for i in range(len(kl)) if labels[i] == high_cluster])

    # Select reference run
    ref_idx = int(np.argmax([len(s) for s in high_kl_sets]))
    ref_matrix = matrices[ref_idx]
    ref_high = high_kl_sets[ref_idx]
    print(f"\nReference run: run_{ref_idx + 1} ({len(ref_high)} informative dims: {[d+1 for d in ref_high]})")

    aligned = [None] * len(matrices)
    aligned[ref_idx] = ref_matrix.copy()

    for r, (matrix, kl) in enumerate(zip(matrices, kl_list)):
        if r == ref_idx:
            continue

        curr_high = high_kl_sets[r]
        print(f"\nAligning run_{r+1} to reference (informative dims: {[d+1 for d in curr_high]})")

        latent_dim = matrix.shape[0]
        assignment = {}      # ref_idx -> curr_idx
        used = set()

        # Build correlation sub-matrix between ref and current high-KL dims
        corr = np.full((latent_dim, latent_dim), -2.0)
        for ri in ref_high:
            for ci in curr_high:
                c = np.corrcoef(ref_matrix[ri], matrix[ci])[0, 1]
                corr[ri, ci] = 0.0 if np.isnan(c) else c

        # Greedy matching
        dims_to_match = ref_high[:]
        while dims_to_match and any(ci not in used for ci in curr_high):
            # Find max correlation among unmatched pairs
            best_val = correlation_threshold
            best_ri, best_ci = -1, -1
            for ri in dims_to_match:
                for ci in curr_high:
                    if ci in used:
                        continue
                    if corr[ri, ci] > best_val:
                        best_val = corr[ri, ci]
                        best_ri, best_ci = ri, ci

            if best_ri == -1:
                break
            assignment[best_ri] = best_ci
            used.add(best_ci)
            dims_to_match.remove(best_ri)
            print(f"  Ref dim {best_ri+1} -> Run dim {best_ci+1} (corr={best_val:.4f})")

        # Randomly assign remaining unmatched dims
        unmatched_ref  = [i for i in range(latent_dim) if i not in assignment]
        available_curr = [i for i in range(latent_dim) if i not in used]
        np.random.shuffle(available_curr)
        for ri, ci in zip(unmatched_ref, available_curr):
            assignment[ri] = ci
            print(f"  Ref dim {ri+1} -> Run dim {ci+1} (random)")

        # Build aligned matrix
        aligned_matrix = np.zeros_like(matrix)
        for ri, ci in assignment.items():
            aligned_matrix[ri] = matrix[ci]
        aligned[r] = aligned_matrix

    return aligned, ref_idx, ref_high


# ==================== VISUALIZATION ====================
def _combined_heatmap(matrix, latent_dim, cmap, vmin, vmax, title, filepath):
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
        sns.heatmap(matrix[k].reshape(28, 28), cmap=cmap, ax=axes[k],
                    cbar=False, vmin=vmin, vmax=vmax)
        axes[k].set_title(f"Latent {k+1}", fontsize=12)
        axes[k].set_xticks([])
        axes[k].set_yticks([])

    for k in range(latent_dim, len(axes)):
        axes[k].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
    plt.colorbar(sm, ax=axes[:latent_dim], shrink=0.6)
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()


def save_results(avg_matrix, output_dir, mode, high_kl_dims):
    """Save averaged matrix, CSVs, and heatmaps."""
    os.makedirs(output_dir, exist_ok=True)
    latent_dim, n_pixels = avg_matrix.shape

    # Save CSV
    df = pd.DataFrame(avg_matrix,
                      index=[f"Latent_{k+1}" for k in range(latent_dim)],
                      columns=[f"Pixel_{j+1}" for j in range(n_pixels)])
    df.to_csv(os.path.join(output_dir, "average_matrix.csv"))
    print(f"\nAverage matrix saved.")

    # Colormap settings per mode
    if mode == "fvhlt":
        cmap, vmin, vmax = "viridis", avg_matrix.min(), avg_matrix.max()
        label = "Variance"
    elif mode == "dbsr_abs":
        cmap, vmin, vmax = "Oranges", 0, avg_matrix.max()
        label = "|D|"
    else:  # dbsr_signed
        vmax = np.abs(avg_matrix).max()
        cmap, vmin = "coolwarm", -vmax
        label = "D (signed)"

    # Combined heatmap (all latents)
    _combined_heatmap(avg_matrix, latent_dim, cmap, vmin, vmax,
                      title=f"Averaged Aligned {label} - All Latent Dimensions",
                      filepath=os.path.join(output_dir, "combined_avg_heatmap.png"))

    # Combined heatmap highlighting informative dims only
    if high_kl_dims:
        inf_matrix = np.zeros_like(avg_matrix)
        for k in high_kl_dims:
            inf_matrix[k] = avg_matrix[k]
        _combined_heatmap(inf_matrix, latent_dim, cmap, vmin, vmax,
                          title=f"Averaged Aligned {label} - Informative Dims Highlighted",
                          filepath=os.path.join(output_dir, "combined_avg_informative_heatmap.png"))

    # Individual heatmaps
    ind_dir = os.path.join(output_dir, "individual_heatmaps")
    os.makedirs(ind_dir, exist_ok=True)
    for k in range(latent_dim):
        plt.figure(figsize=(6, 6))
        sns.heatmap(avg_matrix[k].reshape(28, 28), cmap=cmap, vmin=vmin, vmax=vmax, cbar=True)
        tag = " [informative]" if k in high_kl_dims else ""
        plt.title(f"Latent {k+1}{tag} - Avg {label}", fontsize=13)
        plt.tight_layout()
        plt.savefig(os.path.join(ind_dir, f"latent_{k+1}_avg_heatmap.png"),
                    dpi=150, bbox_inches='tight')
        plt.close()

    print(f"Heatmaps saved to: {output_dir}")


# ==================== MAIN ====================
def main():
    parser = argparse.ArgumentParser(
        description='GAS Alignment for MNIST FVH-LT and DBSR-LS results',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--base_dir', type=str, required=True,
                        help='Base directory containing run_1, run_2, ... folders')
    parser.add_argument('--num_runs', type=int, required=True,
                        help='Number of runs to align')
    parser.add_argument('--mode', type=str, required=True,
                        choices=['fvhlt', 'dbsr_abs', 'dbsr_signed'],
                        help='Which results to align: fvhlt, dbsr_abs, or dbsr_signed')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for aligned results')
    parser.add_argument('--correlation_threshold', type=float, default=0.3,
                        help='Minimum correlation to accept a GAS match')
    args = parser.parse_args()

    print("\n" + "="*80)
    print(f"GAS ALIGNMENT — mode: {args.mode}")
    print("="*80)

    # Load matrices
    print(f"\nLoading {args.num_runs} runs from {args.base_dir}...")
    matrices, kl_list, run_dirs = load_matrices(args.base_dir, args.num_runs, args.mode)

    if len(matrices) < 2:
        print("Need at least 2 runs for alignment. Exiting.")
        sys.exit(1)

    print(f"\nLoaded {len(matrices)} runs successfully.")

    # Run GAS
    print("\n" + "="*80)
    print("RUNNING GAS (Greedy Alignment Strategy)")
    print("="*80)
    aligned, ref_idx, high_kl_dims = gas_align(matrices, kl_list, args.correlation_threshold)

    # Average aligned matrices
    avg_matrix = np.mean(np.stack(aligned), axis=0)
    print(f"\nAveraged {len(aligned)} aligned matrices. Shape: {avg_matrix.shape}")

    # Save results
    print("\n" + "="*80)
    print("SAVING RESULTS")
    print("="*80)
    save_results(avg_matrix, args.output_dir, args.mode, high_kl_dims)

    # Save alignment info
    with open(os.path.join(args.output_dir, "alignment_info.txt"), 'w') as f:
        f.write(f"Mode: {args.mode}\n")
        f.write(f"Num runs: {len(matrices)}\n")
        f.write(f"Reference run: run_{ref_idx + 1}\n")
        f.write(f"Informative dims (reference): {[d+1 for d in high_kl_dims]}\n")
        f.write(f"Correlation threshold: {args.correlation_threshold}\n")
        f.write(f"\nRun directories used:\n")
        for d in run_dirs:
            f.write(f"  {d}\n")

    print("\n" + "="*80)
    print("ALIGNMENT COMPLETE")
    print("="*80)
    print(f"\nResults saved to: {args.output_dir}")
    print("Output files:")
    print("  - average_matrix.csv")
    print("  - combined_avg_heatmap.png")
    print("  - combined_avg_informative_heatmap.png")
    print("  - individual_heatmaps/")
    print("  - alignment_info.txt")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
