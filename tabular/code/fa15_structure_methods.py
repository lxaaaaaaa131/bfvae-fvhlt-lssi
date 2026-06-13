import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from bfvae_cv import train_bfvae_one_fold, train_dipvae_one_fold
from data import TabularDataset


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_value(value):
    return str(value).replace(".", "p").replace("-", "m")


def make_loader(df, batch_size=256, shuffle=False, seed=0):
    dataset = TabularDataset(df)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
    )


def load_fa15_104(project_dir):
    project_dir = Path(project_dir)
    x_path = project_dir / "data" / "fa15" / "df_X_scaled_104.csv"
    z_path = project_dir / "data" / "fa15" / "df_Z_groundtruth_104.csv"
    X_df = pd.read_csv(x_path)
    Z_df = pd.read_csv(z_path)
    if len(X_df) != len(Z_df):
        raise ValueError(f"X/Z row mismatch: {X_df.shape} vs {Z_df.shape}")
    return X_df, Z_df, x_path, z_path


def split_train_eval(X_df, test_size=0.2, split_seed=42, split_by_pair=False, pair_size=2):
    if split_by_pair:
        if len(X_df) % pair_size != 0:
            raise ValueError(
                f"Pair split expects number of rows divisible by pair_size={pair_size}, "
                f"but got {len(X_df)} rows."
            )
        match_ids = np.floor(np.arange(len(X_df)) / pair_size).astype(int)
        unique_match_ids = np.unique(match_ids)
        train_match_ids, eval_match_ids = train_test_split(
            unique_match_ids,
            test_size=test_size,
            random_state=split_seed,
            shuffle=True,
        )
        train_idx = np.flatnonzero(np.isin(match_ids, train_match_ids))
        eval_idx = np.flatnonzero(np.isin(match_ids, eval_match_ids))
    else:
        train_idx, eval_idx = train_test_split(
            np.arange(len(X_df)),
            test_size=test_size,
            random_state=split_seed,
            shuffle=True,
        )
    train_df = X_df.iloc[train_idx].reset_index(drop=True)
    eval_df = X_df.iloc[eval_idx].reset_index(drop=True)
    return train_df, eval_df, train_idx, eval_idx


def normalize_model_family(model_cfg):
    return str(model_cfg.get("model_family", "bfvae")).lower().replace("-", "_")


def train_structure_model(train_df, eval_df, model_cfg, device, seed):
    model_family = normalize_model_family(model_cfg)
    common = {
        "latent_dim": int(model_cfg.get("latent_dim", 5)),
        "hidden_dims": list(model_cfg.get("hidden_dims", [256, 128, 64])),
        "dropout_rate": float(model_cfg.get("dropout_rate", 0.2)),
        "batch_size": int(model_cfg.get("batch_size", 16)),
        "lr_vae": float(model_cfg.get("lr_vae", 1e-4)),
        "epochs": int(model_cfg.get("epochs", 150)),
        "device": device,
        "seed": seed,
        "print_every": int(model_cfg.get("print_every", 25)),
    }

    if model_family in {"dipvae_i", "dipvae_ii", "dip_vae_i", "dip_vae_ii"}:
        dip_type = model_cfg.get("dip_type", model_family).replace("-", "_")
        dip_type = {"dip_vae_i": "dipvae_i", "dip_vae_ii": "dipvae_ii"}.get(dip_type, dip_type)
        model, metrics = train_dipvae_one_fold(
            train_df=train_df,
            val_df=eval_df,
            dip_type=dip_type,
            beta=float(model_cfg.get("beta", 1.0)),
            lambda_od=float(model_cfg.get("lambda_od", 1.0)),
            lambda_d=float(model_cfg.get("lambda_d", 10.0)),
            **common,
        )
        metrics.update(
            {
                "model_family_used": dip_type,
                "objective": "recon + beta * KL + lambda_od * offdiag_DIP + lambda_d * diag_DIP",
            }
        )
        return model, metrics

    model, discriminator, metrics = train_bfvae_one_fold(
        train_df=train_df,
        val_df=eval_df,
        beta=float(model_cfg.get("beta", 1.0)),
        gamma=float(model_cfg.get("gamma", 0.0)),
        C_max=float(model_cfg.get("C_max", 0.0)),
        warmup_epochs=int(model_cfg.get("warmup_epochs", 0)),
        lr_disc=float(model_cfg.get("lr_disc", 1e-4)),
        **common,
    )
    metrics.update(
        {
            "model_family_used": model_family,
            "objective": "recon + beta * abs(KL - C) + gamma * TC",
        }
    )
    return model, metrics


def extract_posterior(model, X_df, device, batch_size=256):
    model.eval()
    loader = make_loader(X_df, batch_size=batch_size, shuffle=False)
    mus = []
    logvars = []
    with torch.no_grad():
        for batch in loader:
            x = batch["data"].to(device)
            _, mu, logvar, _ = model(x)
            mus.append(mu.detach().cpu().numpy())
            logvars.append(logvar.detach().cpu().numpy())
    return np.vstack(mus), np.vstack(logvars)


def latent_statistics(model, X_df, device):
    mu, logvar = extract_posterior(model, X_df, device)
    sigma2 = np.exp(logvar)
    kl = -0.5 * (1.0 + logvar - mu**2 - sigma2)
    rows = []
    for j in range(mu.shape[1]):
        rows.append(
            {
                "latent_dim": f"LD{j + 1}",
                "mean_mu": float(mu[:, j].mean()),
                "std_mu": float(mu[:, j].std(ddof=0)),
                "mean_sigma2": float(sigma2[:, j].mean()),
                "std_sigma2": float(sigma2[:, j].std(ddof=0)),
                "mean_kl": float(kl[:, j].mean()),
                "std_kl": float(kl[:, j].std(ddof=0)),
                "mean_logvar": float(logvar[:, j].mean()),
            }
        )
    return pd.DataFrame(rows)


def perform_latent_traversal(
    model,
    data_df,
    device,
    n_steps=1000,
    traversal_std_multiplier=15.0,
    traversal_range_mode="posterior_std",
    traversal_fixed_half_width=None,
    batch_size=1,
):
    """
    Compute the FVH-LT matrix by traversing one latent dimension at a time.

    traversal_range_mode:
        "posterior_std" keeps the existing paper-style range
            [mu_ik - c * sigma_ik, mu_ik + c * sigma_ik].
        "posterior_fixed" uses a posterior-mean-centered fixed-width range
            [mu_ik - h, mu_ik + h].
    """
    model.eval()
    model.to(device)
    latent_dim = model.latent_dim
    input_dim = data_df.shape[1]
    cumulative_variance = {i: np.zeros(input_dim) for i in range(latent_dim)}
    latent_vectors = []

    mode = str(traversal_range_mode).lower().replace("-", "_")
    mode_aliases = {
        "std": "posterior_std",
        "sigma": "posterior_std",
        "posterior_sigma": "posterior_std",
        "posterior_mean_std": "posterior_std",
        "fixed": "posterior_fixed",
        "fixed_width": "posterior_fixed",
        "posterior_fixed_width": "posterior_fixed",
        "posterior_mean_fixed": "posterior_fixed",
    }
    mode = mode_aliases.get(mode, mode)
    if mode not in {"posterior_std", "posterior_fixed"}:
        raise ValueError(
            "traversal_range_mode must be 'posterior_std' or 'posterior_fixed', "
            f"got {traversal_range_mode!r}"
        )
    if mode == "posterior_fixed":
        if traversal_fixed_half_width is None:
            raise ValueError(
                "traversal_fixed_half_width must be set when "
                "traversal_range_mode='posterior_fixed'."
            )
        if traversal_fixed_half_width <= 0:
            raise ValueError("traversal_fixed_half_width must be positive.")
    elif traversal_std_multiplier < 0:
        raise ValueError("traversal_std_multiplier must be non-negative.")

    loader = make_loader(data_df, batch_size=batch_size, shuffle=False)
    n_samples = len(data_df)

    for batch in loader:
        x_batch = batch["data"].to(device)
        for row_idx in range(x_batch.size(0)):
            x = x_batch[row_idx : row_idx + 1]
            with torch.no_grad():
                mu, logvar = model.encode(x)
                std = torch.exp(0.5 * logvar)
                z_original = model.reparametrize(mu, logvar)
                latent_vectors.append(z_original.detach().cpu().numpy())

            for latent_idx in range(latent_dim):
                mean_val = mu[0, latent_idx].item()
                std_val = std[0, latent_idx].item()
                if mode == "posterior_std":
                    half_width = traversal_std_multiplier * std_val
                else:
                    half_width = float(traversal_fixed_half_width)
                low = mean_val - half_width
                high = mean_val + half_width
                traversal_range = np.linspace(low, high, n_steps)

                reconstructed_outputs = []
                for value in traversal_range:
                    z_traversed = z_original.clone()
                    z_traversed[0, latent_idx] = float(value)
                    with torch.no_grad():
                        reconstructed = model.decode(z_traversed)
                    reconstructed_outputs.append(
                        reconstructed.squeeze(0).detach().cpu().numpy()
                    )
                cumulative_variance[latent_idx] += np.var(
                    np.asarray(reconstructed_outputs), axis=0
                )

    average_variance = {i: cumulative_variance[i] / n_samples for i in range(latent_dim)}
    latent_vectors_np = np.concatenate(latent_vectors, axis=0)
    return average_variance, latent_vectors_np


def save_matrix_and_heatmap(matrix, csv_path, png_path, row_names, col_names, title, cmap="Oranges", center=None):
    csv_path = Path(csv_path)
    png_path = Path(png_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(matrix, index=row_names, columns=col_names)
    df.to_csv(csv_path)
    plt.figure(figsize=(max(8, len(col_names) * 0.55), max(3, len(row_names) * 0.45)))
    sns.heatmap(df, cmap=cmap, linewidths=0.25, center=center)
    plt.title(title)
    plt.xlabel("feature")
    plt.ylabel("latent dimension")
    plt.tight_layout()
    plt.savefig(png_path, dpi=220)
    plt.close()
    return df


def sanitize_kl(kl_values):
    kl = np.asarray(kl_values, dtype=float)
    kl = np.nan_to_num(kl, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(kl, 0.0, None)


def high_low_dims_from_kl(kl_values, random_state=42):
    kl = sanitize_kl(kl_values)
    if len(kl) < 2:
        return np.arange(len(kl)), np.array([], dtype=int)
    log_kl = np.log(kl + 1e-10)
    if np.allclose(log_kl, log_kl[0]):
        return np.arange(len(kl)), np.array([], dtype=int)
    labels = KMeans(n_clusters=2, n_init=10, random_state=random_state).fit_predict(
        log_kl.reshape(-1, 1)
    )
    means = [log_kl[labels == label].mean() for label in range(2)]
    high_label = int(np.argmax(means))
    high_dims = np.flatnonzero(labels == high_label)
    low_dims = np.flatnonzero(labels != high_label)
    return high_dims.astype(int), low_dims.astype(int)


def row_corr(a, b):
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return -2.0
    corr = np.corrcoef(a, b)[0, 1]
    if not np.isfinite(corr):
        return -2.0
    return float(corr)


def align_and_aggregate_matrices(
    matrices,
    kl_divergences_list,
    output_dir,
    row_names,
    feature_names,
    correlation_threshold=0.5,
):
    output_dir = Path(output_dir)
    aligned_dir = output_dir / "aligned_results"
    aligned_dir.mkdir(parents=True, exist_ok=True)

    clean_kl = [sanitize_kl(v) for v in kl_divergences_list]
    high_counts = [len(high_low_dims_from_kl(v)[0]) for v in clean_kl]
    reference_idx = int(np.argmax(high_counts))
    reference = np.asarray(matrices[reference_idx], dtype=float)
    ref_high, ref_low = high_low_dims_from_kl(clean_kl[reference_idx])

    aligned = [None] * len(matrices)
    aligned[reference_idx] = reference.copy()

    pd.DataFrame(
        {
            "run_id": np.arange(1, len(matrices) + 1),
            "n_high_kl_dims": high_counts,
            "is_reference": [i == reference_idx for i in range(len(matrices))],
        }
    ).to_csv(aligned_dir / "alignment_reference_summary.csv", index=False)

    save_matrix_and_heatmap(
        reference,
        aligned_dir / f"reference_matrix_run_{reference_idx + 1}.csv",
        aligned_dir / f"reference_heatmap_run_{reference_idx + 1}.png",
        row_names,
        feature_names,
        f"Reference run {reference_idx + 1}",
    )

    for run_idx, matrix in enumerate(matrices):
        matrix = np.asarray(matrix, dtype=float)
        if run_idx == reference_idx:
            continue

        cur_high, cur_low = high_low_dims_from_kl(clean_kl[run_idx])
        assignments = {}
        used_current = set()

        # First match high-KL dimensions by row correlation.
        for ref_dim in ref_high:
            best_dim = None
            best_corr = correlation_threshold
            for cur_dim in cur_high:
                if cur_dim in used_current:
                    continue
                corr = row_corr(reference[ref_dim], matrix[cur_dim])
                if corr > best_corr:
                    best_corr = corr
                    best_dim = int(cur_dim)
            if best_dim is not None:
                assignments[int(ref_dim)] = best_dim
                used_current.add(best_dim)

        # Fallback: unmatched high-KL reference dims get remaining high-KL current dims.
        remaining_current_high = [int(i) for i in cur_high if int(i) not in used_current]
        unmatched_ref_high = [int(i) for i in ref_high if int(i) not in assignments]
        for ref_dim, cur_dim in zip(unmatched_ref_high, remaining_current_high):
            assignments[ref_dim] = cur_dim
            used_current.add(cur_dim)

        # Final fallback: assign all remaining dimensions so rows are never zeroed by alignment.
        all_ref = list(range(reference.shape[0]))
        all_cur = list(range(matrix.shape[0]))
        unassigned_ref = [i for i in all_ref if i not in assignments]
        available_cur = [i for i in all_cur if i not in used_current]
        for ref_dim, cur_dim in zip(unassigned_ref, available_cur):
            assignments[ref_dim] = cur_dim
            used_current.add(cur_dim)

        aligned_matrix = np.zeros_like(matrix)
        for ref_dim, cur_dim in assignments.items():
            aligned_matrix[ref_dim] = matrix[cur_dim]

        aligned[run_idx] = aligned_matrix
        save_matrix_and_heatmap(
            aligned_matrix,
            aligned_dir / f"aligned_matrix_run_{run_idx + 1}.csv",
            aligned_dir / f"aligned_heatmap_run_{run_idx + 1}.png",
            row_names,
            feature_names,
            f"Aligned run {run_idx + 1}",
        )

        pd.DataFrame(
            [
                {"reference_dim": row_names[ref], "current_dim": f"LD{cur + 1}"}
                for ref, cur in assignments.items()
            ]
        ).to_csv(aligned_dir / f"assignments_run_{run_idx + 1}.csv", index=False)

    aligned_stack = np.stack(aligned, axis=0)
    average_matrix = aligned_stack.mean(axis=0)
    summed_matrix = aligned_stack.sum(axis=0)

    average_df = save_matrix_and_heatmap(
        average_matrix,
        aligned_dir / "average_correlation_matrix.csv",
        aligned_dir / "average_heatmap.png",
        row_names,
        feature_names,
        "Average aligned latent-feature matrix",
    )
    average_df.to_csv(aligned_dir / "average_correlation_matrix_named.csv")
    save_matrix_and_heatmap(
        summed_matrix,
        aligned_dir / "summed_correlation_matrix.csv",
        aligned_dir / "summed_heatmap.png",
        row_names,
        feature_names,
        "Summed aligned latent-feature matrix",
    )
    return {
        "aligned_dir": str(aligned_dir),
        "reference_run": reference_idx + 1,
        "average_matrix": average_matrix,
        "aligned_matrices": aligned,
        "high_kl_dims": ref_high,
        "low_kl_dims": ref_low,
    }


class DirtyModel:
    def __init__(self, lambda_s=1.0, lambda_b=1.0, max_iter=1000, tol=1e-4):
        self.lambda_s = lambda_s
        self.lambda_b = lambda_b
        self.max_iter = max_iter
        self.tol = tol
        self.B = None
        self.S = None

    def _objective(self, params, X_list, y_list, n_features, n_tasks):
        B = params[: n_features * n_tasks].reshape(n_features, n_tasks)
        S = params[n_features * n_tasks :].reshape(n_features, n_tasks)
        loss = 0.0
        for task_idx in range(n_tasks):
            pred = X_list[task_idx] @ (B[:, task_idx] + S[:, task_idx])
            loss += np.mean((pred - y_list[task_idx]) ** 2) / 2.0
        s_reg = self.lambda_s * np.sum(np.abs(S))
        b_reg = self.lambda_b * np.sum(np.max(np.abs(B), axis=1))
        return loss + s_reg + b_reg

    def fit(self, X, y):
        if not isinstance(X, list):
            X_list = [X.copy() for _ in range(y.shape[1])]
        else:
            X_list = X
        if not isinstance(y, list):
            y_list = [y[:, task_idx].copy() for task_idx in range(y.shape[1])]
        else:
            y_list = y

        n_tasks = len(X_list)
        n_features = X_list[0].shape[1]
        initial_params = np.zeros(2 * n_features * n_tasks)
        result = minimize(
            self._objective,
            initial_params,
            args=(X_list, y_list, n_features, n_tasks),
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "gtol": self.tol},
        )
        params = result.x
        self.B = params[: n_features * n_tasks].reshape(n_features, n_tasks)
        self.S = params[n_features * n_tasks :].reshape(n_features, n_tasks)
        return self

    def get_parameters(self):
        if self.B is None or self.S is None:
            raise ValueError("DirtyModel has not been fitted.")
        return self.B, self.S, self.B + self.S


def run_fvhlt_experiment(
    X_df,
    model_cfg,
    output_root,
    num_runs=10,
    split_seed=42,
    base_run_seed=3000,
    test_size=0.2,
    traversal_n_steps=1000,
    traversal_sample_size=0,
    traversal_std_multiplier=15.0,
    traversal_range_mode="posterior_std",
    traversal_fixed_half_width=None,
    correlation_threshold=0.5,
    split_by_pair=False,
    pair_size=2,
):
    output_root = Path(output_root)
    model_key = model_cfg["model_key"]
    experiment_dir = output_root / model_key
    experiment_dir.mkdir(parents=True, exist_ok=True)
    feature_names = list(X_df.columns)

    train_df, eval_df, train_idx, eval_idx = split_train_eval(
        X_df,
        test_size=test_size,
        split_seed=split_seed,
        split_by_pair=split_by_pair,
        pair_size=pair_size,
    )
    if traversal_sample_size and traversal_sample_size < len(train_df):
        traversal_df = train_df.sample(n=traversal_sample_size, random_state=split_seed).reset_index(drop=True)
    else:
        traversal_df = train_df.copy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    row_names = [f"LD{i + 1}" for i in range(int(model_cfg.get("latent_dim", 5)))]
    matrices = []
    kl_list = []
    run_rows = []

    config = {
        "method": "FVH-LT",
        "model_cfg": model_cfg,
        "num_runs": num_runs,
        "split_seed": split_seed,
        "base_run_seed": base_run_seed,
        "test_size": test_size,
        "split_by_pair": split_by_pair,
        "pair_size": pair_size,
        "traversal_n_steps": traversal_n_steps,
        "traversal_sample_size": traversal_sample_size,
        "traversal_std_multiplier": traversal_std_multiplier,
        "traversal_range_mode": traversal_range_mode,
        "traversal_fixed_half_width": traversal_fixed_half_width,
        "device": str(device),
        "n_train": len(train_df),
        "n_eval": len(eval_df),
        "n_traversal": len(traversal_df),
    }
    (experiment_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for run_id in range(1, num_runs + 1):
        run_seed = base_run_seed + run_id
        set_all_seeds(run_seed)
        run_dir = experiment_dir / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n### FVH-LT {model_key}: run {run_id}/{num_runs}, seed={run_seed} ###")

        model, metrics = train_structure_model(train_df, eval_df, model_cfg, device, run_seed)
        latent_stats = latent_statistics(model, train_df, device)
        latent_stats.to_csv(run_dir / "latent_statistics.csv", index=False)
        kl_values = latent_stats["mean_kl"].to_numpy()
        kl_list.append(kl_values)

        cumulative_variance, latent_vectors = perform_latent_traversal(
            model=model,
            data_df=traversal_df,
            device=device,
            n_steps=traversal_n_steps,
            traversal_std_multiplier=traversal_std_multiplier,
            traversal_range_mode=traversal_range_mode,
            traversal_fixed_half_width=traversal_fixed_half_width,
        )
        matrix = np.vstack([cumulative_variance[i] for i in range(len(cumulative_variance))])
        matrices.append(matrix)
        np.save(run_dir / "latent_vectors.npy", latent_vectors)
        save_matrix_and_heatmap(
            matrix,
            run_dir / "correlation_matrix.csv",
            run_dir / "heatmap.png",
            row_names,
            feature_names,
            f"Run {run_id}: FVH-LT matrix",
        )
        torch.save(
            {"model_state_dict": model.state_dict(), "model_cfg": model_cfg, "run_seed": run_seed},
            run_dir / "trained_model_state.pt",
        )
        run_rows.append({"run_id": run_id, "seed": run_seed, **metrics})

    pd.DataFrame(run_rows).to_csv(experiment_dir / "run_summary.csv", index=False)
    aligned = align_and_aggregate_matrices(
        matrices=matrices,
        kl_divergences_list=kl_list,
        output_dir=experiment_dir,
        row_names=row_names,
        feature_names=feature_names,
        correlation_threshold=correlation_threshold,
    )
    print("FVH-LT experiment dir:", experiment_dir)
    print("FVH-LT aligned dir:", aligned["aligned_dir"])
    return aligned


def run_dbsr_ls_experiment(
    X_df,
    model_cfg,
    output_root,
    num_runs=10,
    split_seed=42,
    base_run_seed=4000,
    test_size=0.2,
    lambda_S=0.01,
    lambda_B=0.01,
    dirty_max_iter=1000,
    dirty_tol=1e-4,
    standardize_latents=False,
    correlation_threshold=0.5,
    split_by_pair=False,
    pair_size=2,
):
    output_root = Path(output_root)
    model_key = model_cfg["model_key"]
    experiment_dir = output_root / model_key
    experiment_dir.mkdir(parents=True, exist_ok=True)
    feature_names = list(X_df.columns)
    train_df, eval_df, train_idx, eval_idx = split_train_eval(
        X_df,
        test_size=test_size,
        split_seed=split_seed,
        split_by_pair=split_by_pair,
        pair_size=pair_size,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    row_names = [f"LD{i + 1}" for i in range(int(model_cfg.get("latent_dim", 5)))]

    matrices = []
    kl_list = []
    run_rows = []
    config = {
        "method": "DBSR-LS",
        "model_cfg": model_cfg,
        "num_runs": num_runs,
        "split_seed": split_seed,
        "base_run_seed": base_run_seed,
        "test_size": test_size,
        "split_by_pair": split_by_pair,
        "pair_size": pair_size,
        "lambda_S": lambda_S,
        "lambda_B": lambda_B,
        "dirty_max_iter": dirty_max_iter,
        "dirty_tol": dirty_tol,
        "standardize_latents": standardize_latents,
        "device": str(device),
        "n_train": len(train_df),
        "n_eval": len(eval_df),
    }
    (experiment_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for run_id in range(1, num_runs + 1):
        run_seed = base_run_seed + run_id
        set_all_seeds(run_seed)
        run_dir = experiment_dir / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n### DBSR-LS {model_key}: run {run_id}/{num_runs}, seed={run_seed} ###")

        model, metrics = train_structure_model(train_df, eval_df, model_cfg, device, run_seed)
        latent_stats = latent_statistics(model, train_df, device)
        latent_stats.to_csv(run_dir / "latent_statistics.csv", index=False)
        kl_values = latent_stats["mean_kl"].to_numpy()
        kl_list.append(kl_values)

        mu, _ = extract_posterior(model, train_df, device)
        target = mu
        if standardize_latents:
            target = StandardScaler().fit_transform(target)

        dirty_model = DirtyModel(
            lambda_s=lambda_S,
            lambda_b=lambda_B,
            max_iter=dirty_max_iter,
            tol=dirty_tol,
        )
        dirty_model.fit(train_df.to_numpy(dtype=float), target)
        B, S, combined = dirty_model.get_parameters()

        B_abs = np.abs(B)
        S_abs = np.abs(S)
        combined_abs = np.abs(combined)

        # Paper DBSR-LS heatmap matrix is the sparse/disentangled component S,
        # saved with the D_abs filename for consistency with the paper notation.
        latent_by_feature = S_abs.T
        matrices.append(latent_by_feature)

        feature_latent_cols = row_names
        pd.DataFrame(B, index=feature_names, columns=feature_latent_cols).to_csv(run_dir / "B_matrix.csv")
        pd.DataFrame(S, index=feature_names, columns=feature_latent_cols).to_csv(run_dir / "S_matrix.csv")
        pd.DataFrame(S_abs, index=feature_names, columns=feature_latent_cols).to_csv(run_dir / "S_abs_matrix.csv")
        pd.DataFrame(combined, index=feature_names, columns=feature_latent_cols).to_csv(run_dir / "combined_matrix.csv")
        save_matrix_and_heatmap(
            latent_by_feature,
            run_dir / "D_abs_matrix_latent_by_feature.csv",
            run_dir / "D_abs_matrix_latent_by_feature.png",
            row_names,
            feature_names,
            f"Run {run_id}: DBSR-LS |S| latent by feature",
        )
        torch.save(
            {"model_state_dict": model.state_dict(), "model_cfg": model_cfg, "run_seed": run_seed},
            run_dir / "trained_model_state.pt",
        )
        run_rows.append({"run_id": run_id, "seed": run_seed, **metrics})

    pd.DataFrame(run_rows).to_csv(experiment_dir / "run_summary.csv", index=False)
    aligned = align_and_aggregate_matrices(
        matrices=matrices,
        kl_divergences_list=kl_list,
        output_dir=experiment_dir,
        row_names=row_names,
        feature_names=feature_names,
        correlation_threshold=correlation_threshold,
    )

    aligned_dir = Path(aligned["aligned_dir"])
    latent_by_feature = pd.read_csv(aligned_dir / "average_correlation_matrix.csv", index_col=0)
    latent_by_feature.to_csv(aligned_dir / "average_D_abs_matrix_latent_by_feature.csv")
    latent_by_feature.T.to_csv(aligned_dir / "average_S_abs_matrix.csv")

    print("DBSR-LS experiment dir:", experiment_dir)
    print("DBSR-LS aligned dir:", aligned["aligned_dir"])
    return aligned
