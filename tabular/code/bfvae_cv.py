import itertools
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

from data import TabularDataset
from discriminator import Discriminator
from mlp_bf_VAE import MLP_bf_VAE
from utils import permute_dims


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(df, batch_size, shuffle, seed):
    dataset = TabularDataset(df)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
    )


def current_capacity(epoch, C_max, warmup_epochs):
    if warmup_epochs > 0:
        return min(C_max, C_max * epoch / warmup_epochs)
    return C_max


def bfvae_components(model, discriminator, x, beta, gamma, C):
    x_recon, mu, logvar, z = model(x)

    # Per-sample total squared reconstruction error, averaged over the batch.
    recon = F.mse_loss(x_recon, x, reduction="none").sum(dim=1).mean()
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()

    logits_real = discriminator(z)
    tc = (logits_real[:, :1] - logits_real[:, 1:]).mean()

    abs_kl_minus_C = torch.abs(kl - C)
    total = recon + beta * abs_kl_minus_C + gamma * tc

    return {
        "total": total,
        "recon": recon,
        "kl": kl,
        "abs_kl_minus_C": abs_kl_minus_C,
        "tc": tc,
        "z": z,
    }


def train_bfvae_one_fold(
    train_df,
    val_df,
    beta,
    gamma,
    C_max,
    warmup_epochs,
    latent_dim,
    hidden_dims,
    dropout_rate,
    batch_size,
    lr_vae,
    lr_disc,
    epochs,
    device,
    seed,
    print_every=0,
):
    set_all_seeds(seed)

    train_loader = make_loader(train_df, batch_size=batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(val_df, batch_size=batch_size, shuffle=False, seed=seed)

    model = MLP_bf_VAE(
        input_dim=train_df.shape[1],
        latent_dim=latent_dim,
        hidden_dims=hidden_dims,
        dropout_rate=dropout_rate,
    ).to(device)
    discriminator = Discriminator(latent_dim).to(device)

    optimizer_vae = torch.optim.Adam(model.parameters(), lr=lr_vae)
    optimizer_disc = torch.optim.Adam(discriminator.parameters(), lr=lr_disc)

    last_train = None
    for epoch in range(epochs):
        C = current_capacity(epoch, C_max=C_max, warmup_epochs=warmup_epochs)
        model.train()
        discriminator.train()

        totals = {
            "train_total": 0.0,
            "train_recon": 0.0,
            "train_kl": 0.0,
            "train_abs_kl_minus_C": 0.0,
            "train_tc": 0.0,
            "train_disc": 0.0,
        }
        n_obs = 0

        for batch in train_loader:
            x = batch["data"].to(device)
            batch_n = x.size(0)

            # VAE step. Freeze discriminator weights but keep gradients through
            # discriminator(z) with respect to z/model parameters.
            for p in discriminator.parameters():
                p.requires_grad_(False)

            comps = bfvae_components(
                model=model,
                discriminator=discriminator,
                x=x,
                beta=beta,
                gamma=gamma,
                C=C,
            )

            optimizer_vae.zero_grad(set_to_none=True)
            comps["total"].backward()
            optimizer_vae.step()

            for p in discriminator.parameters():
                p.requires_grad_(True)

            # Discriminator step.
            z_detached = comps["z"].detach()
            z_perm = permute_dims(z_detached)
            logits_real = discriminator(z_detached)
            logits_perm = discriminator(z_perm)
            disc_loss = 0.5 * (
                F.cross_entropy(
                    logits_real,
                    torch.zeros(logits_real.size(0), dtype=torch.long, device=device),
                )
                + F.cross_entropy(
                    logits_perm,
                    torch.ones(logits_perm.size(0), dtype=torch.long, device=device),
                )
            )

            optimizer_disc.zero_grad(set_to_none=True)
            disc_loss.backward()
            optimizer_disc.step()

            totals["train_total"] += comps["total"].item() * batch_n
            totals["train_recon"] += comps["recon"].item() * batch_n
            totals["train_kl"] += comps["kl"].item() * batch_n
            totals["train_abs_kl_minus_C"] += comps["abs_kl_minus_C"].item() * batch_n
            totals["train_tc"] += comps["tc"].item() * batch_n
            totals["train_disc"] += disc_loss.item() * batch_n
            n_obs += batch_n

        last_train = {key: value / n_obs for key, value in totals.items()}

        if print_every and ((epoch + 1) % print_every == 0 or epoch == epochs - 1):
            current_eval = evaluate_bfvae_components(
                model=model,
                discriminator=discriminator,
                data_loader=val_loader,
                beta=beta,
                gamma=gamma,
                C=C,
                device=device,
            )
            print(
                f"epoch {epoch + 1:03d}/{epochs} | C={C:.4g}\n"
                f"  Train - Total: {last_train['train_total']:.4f} | "
                f"Recon: {last_train['train_recon']:.4f} | "
                f"KL: {last_train['train_kl']:.4f} | "
                f"TC: {last_train['train_tc']:.4f} | "
                f"Disc: {last_train['train_disc']:.4f}\n"
                f"  Eval  - Total: {current_eval['val_total_bfvae']:.4f} | "
                f"Recon: {current_eval['val_recon']:.4f} | "
                f"KL: {current_eval['val_kl']:.4f} | "
                f"TC: {current_eval['val_tc']:.4f}"
            )

    val_metrics = evaluate_bfvae_components(
        model=model,
        discriminator=discriminator,
        data_loader=val_loader,
        beta=beta,
        gamma=gamma,
        C=current_capacity(epochs - 1, C_max=C_max, warmup_epochs=warmup_epochs),
        device=device,
    )

    return model, discriminator, {**last_train, **val_metrics}


def evaluate_bfvae_components(model, discriminator, data_loader, beta, gamma, C, device):
    model.eval()
    discriminator.eval()

    totals = {
        "val_total_bfvae": 0.0,
        "val_recon": 0.0,
        "val_kl": 0.0,
        "val_abs_kl_minus_C": 0.0,
        "val_tc": 0.0,
    }
    n_obs = 0

    with torch.no_grad():
        for batch in data_loader:
            x = batch["data"].to(device)
            batch_n = x.size(0)
            comps = bfvae_components(
                model=model,
                discriminator=discriminator,
                x=x,
                beta=beta,
                gamma=gamma,
                C=C,
            )

            totals["val_total_bfvae"] += comps["total"].item() * batch_n
            totals["val_recon"] += comps["recon"].item() * batch_n
            totals["val_kl"] += comps["kl"].item() * batch_n
            totals["val_abs_kl_minus_C"] += comps["abs_kl_minus_C"].item() * batch_n
            totals["val_tc"] += comps["tc"].item() * batch_n
            n_obs += batch_n

    return {key: value / n_obs for key, value in totals.items()}


def summarize_cv_results(cv_results):
    summary = (
        cv_results.groupby(["beta", "gamma", "C_max"], as_index=False)
        .agg(
            mean_val_recon=("val_recon", "mean"),
            std_val_recon=("val_recon", "std"),
            mean_val_total_bfvae=("val_total_bfvae", "mean"),
            std_val_total_bfvae=("val_total_bfvae", "std"),
            mean_val_kl=("val_kl", "mean"),
            mean_val_abs_kl_minus_C=("val_abs_kl_minus_C", "mean"),
            mean_val_tc=("val_tc", "mean"),
            mean_train_recon_last=("train_recon", "mean"),
            mean_train_total_last=("train_total", "mean"),
        )
        .reset_index(drop=True)
    )

    summary["rank_val_recon"] = summary["mean_val_recon"].rank(method="min")
    summary["rank_val_total_bfvae"] = summary["mean_val_total_bfvae"].rank(method="min")
    summary["mean_two_metric_rank"] = (
        summary["rank_val_recon"] + summary["rank_val_total_bfvae"]
    ) / 2.0

    return summary.sort_values(
        ["mean_two_metric_rank", "mean_val_recon", "mean_val_total_bfvae"]
    ).reset_index(drop=True)


def run_bfvae_grid_cv(
    X_df,
    beta_grid,
    gamma_grid,
    C_grid,
    output_dir,
    n_splits=3,
    epochs=75,
    latent_dim=5,
    hidden_dims=None,
    dropout_rate=0.2,
    batch_size=16,
    lr_vae=1e-4,
    lr_disc=1e-4,
    warmup_epochs=None,
    base_seed=42,
    device=None,
    print_every=0,
):
    if hidden_dims is None:
        hidden_dims = [256, 128, 64]
    if warmup_epochs is None:
        warmup_epochs = epochs
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "beta_grid": [float(v) for v in beta_grid],
        "gamma_grid": [float(v) for v in gamma_grid],
        "C_grid": [float(v) for v in C_grid],
        "n_splits": n_splits,
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "latent_dim": latent_dim,
        "hidden_dims": list(hidden_dims),
        "dropout_rate": dropout_rate,
        "batch_size": batch_size,
        "lr_vae": lr_vae,
        "lr_disc": lr_disc,
        "base_seed": base_seed,
        "device": str(device),
        "input_dim": int(X_df.shape[1]),
        "n_samples": int(X_df.shape[0]),
        "loss_convention": "MSE reconstruction is per-sample feature-sum averaged over batch.",
        "objective": "recon + beta * abs(KL - C) + gamma * TC",
    }
    with open(output_dir / "cv_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=base_seed)
    combos = list(itertools.product(beta_grid, gamma_grid, C_grid))
    rows = []

    for combo_id, (beta, gamma, C_max) in enumerate(combos, start=1):
        print(
            f"\n### Combo {combo_id}/{len(combos)}: "
            f"beta={beta}, gamma={gamma}, C_max={C_max} ###"
        )

        for fold_id, (train_idx, val_idx) in enumerate(kf.split(X_df), start=1):
            fold_seed = base_seed + combo_id * 1000 + fold_id
            train_df = X_df.iloc[train_idx].reset_index(drop=True)
            val_df = X_df.iloc[val_idx].reset_index(drop=True)

            _, _, metrics = train_bfvae_one_fold(
                train_df=train_df,
                val_df=val_df,
                beta=beta,
                gamma=gamma,
                C_max=C_max,
                warmup_epochs=warmup_epochs,
                latent_dim=latent_dim,
                hidden_dims=hidden_dims,
                dropout_rate=dropout_rate,
                batch_size=batch_size,
                lr_vae=lr_vae,
                lr_disc=lr_disc,
                epochs=epochs,
                device=device,
                seed=fold_seed,
                print_every=print_every,
            )

            row = {
                "combo_id": combo_id,
                "fold": fold_id,
                "seed": fold_seed,
                "beta": float(beta),
                "gamma": float(gamma),
                "C_max": float(C_max),
                "epochs": int(epochs),
                "latent_dim": int(latent_dim),
                **metrics,
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(output_dir / "bfvae_cv_fold_results.csv", index=False)

            print(
                f"fold {fold_id}: "
                f"val_recon={row['val_recon']:.4f}, "
                f"val_total_bfvae={row['val_total_bfvae']:.4f}, "
                f"val_kl={row['val_kl']:.4f}, "
                f"val_tc={row['val_tc']:.4f}"
            )

    cv_results = pd.DataFrame(rows)
    cv_summary = summarize_cv_results(cv_results)

    cv_results.to_csv(output_dir / "bfvae_cv_fold_results.csv", index=False)
    cv_summary.to_csv(output_dir / "bfvae_cv_summary.csv", index=False)

    return cv_results, cv_summary


def dip_regularizer(mu, logvar, dip_type, lambda_od, lambda_d):
    batch_size = mu.size(0)
    centered_mu = mu - mu.mean(dim=0, keepdim=True)
    cov_mu = centered_mu.t() @ centered_mu / batch_size

    if dip_type == "dipvae_i":
        cov_z = cov_mu
    elif dip_type == "dipvae_ii":
        var_z = torch.exp(logvar).mean(dim=0)
        cov_z = cov_mu + torch.diag(var_z)
    else:
        raise ValueError(f"Unknown dip_type: {dip_type}")

    cov_diag = torch.diag(cov_z)
    cov_offdiag = cov_z - torch.diag(cov_diag)
    dip_diag = torch.sum((cov_diag - 1.0) ** 2)
    dip_offdiag = torch.sum(cov_offdiag ** 2)
    dip = lambda_od * dip_offdiag + lambda_d * dip_diag

    return dip, dip_diag, dip_offdiag


def dipvae_components(model, x, beta, dip_type, lambda_od, lambda_d):
    x_recon, mu, logvar, _ = model(x)
    recon = F.mse_loss(x_recon, x, reduction="none").sum(dim=1).mean()
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
    dip, dip_diag, dip_offdiag = dip_regularizer(
        mu=mu,
        logvar=logvar,
        dip_type=dip_type,
        lambda_od=lambda_od,
        lambda_d=lambda_d,
    )
    total = recon + beta * kl + dip

    return {
        "total": total,
        "recon": recon,
        "kl": kl,
        "dip": dip,
        "dip_diag": dip_diag,
        "dip_offdiag": dip_offdiag,
    }


def evaluate_dipvae_components(
    model,
    data_loader,
    beta,
    dip_type,
    lambda_od,
    lambda_d,
    device,
):
    model.eval()
    totals = {
        "val_total_dipvae": 0.0,
        "val_recon": 0.0,
        "val_kl": 0.0,
        "val_dip": 0.0,
        "val_dip_diag": 0.0,
        "val_dip_offdiag": 0.0,
    }
    n_obs = 0

    with torch.no_grad():
        for batch in data_loader:
            x = batch["data"].to(device)
            batch_n = x.size(0)
            comps = dipvae_components(
                model=model,
                x=x,
                beta=beta,
                dip_type=dip_type,
                lambda_od=lambda_od,
                lambda_d=lambda_d,
            )
            totals["val_total_dipvae"] += comps["total"].item() * batch_n
            totals["val_recon"] += comps["recon"].item() * batch_n
            totals["val_kl"] += comps["kl"].item() * batch_n
            totals["val_dip"] += comps["dip"].item() * batch_n
            totals["val_dip_diag"] += comps["dip_diag"].item() * batch_n
            totals["val_dip_offdiag"] += comps["dip_offdiag"].item() * batch_n
            n_obs += batch_n

    return {key: value / n_obs for key, value in totals.items()}


def train_dipvae_one_fold(
    train_df,
    val_df,
    dip_type,
    beta,
    lambda_od,
    lambda_d,
    latent_dim,
    hidden_dims,
    dropout_rate,
    batch_size,
    lr_vae,
    epochs,
    device,
    seed,
    print_every=0,
):
    set_all_seeds(seed)

    train_loader = make_loader(train_df, batch_size=batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(val_df, batch_size=batch_size, shuffle=False, seed=seed)

    model = MLP_bf_VAE(
        input_dim=train_df.shape[1],
        latent_dim=latent_dim,
        hidden_dims=hidden_dims,
        dropout_rate=dropout_rate,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr_vae)
    last_train = None

    for epoch in range(epochs):
        model.train()
        totals = {
            "train_total": 0.0,
            "train_recon": 0.0,
            "train_kl": 0.0,
            "train_dip": 0.0,
            "train_dip_diag": 0.0,
            "train_dip_offdiag": 0.0,
        }
        n_obs = 0

        for batch in train_loader:
            x = batch["data"].to(device)
            batch_n = x.size(0)
            comps = dipvae_components(
                model=model,
                x=x,
                beta=beta,
                dip_type=dip_type,
                lambda_od=lambda_od,
                lambda_d=lambda_d,
            )

            optimizer.zero_grad(set_to_none=True)
            comps["total"].backward()
            optimizer.step()

            totals["train_total"] += comps["total"].item() * batch_n
            totals["train_recon"] += comps["recon"].item() * batch_n
            totals["train_kl"] += comps["kl"].item() * batch_n
            totals["train_dip"] += comps["dip"].item() * batch_n
            totals["train_dip_diag"] += comps["dip_diag"].item() * batch_n
            totals["train_dip_offdiag"] += comps["dip_offdiag"].item() * batch_n
            n_obs += batch_n

        last_train = {key: value / n_obs for key, value in totals.items()}
        if print_every and ((epoch + 1) % print_every == 0 or epoch == epochs - 1):
            current_eval = evaluate_dipvae_components(
                model=model,
                data_loader=val_loader,
                beta=beta,
                dip_type=dip_type,
                lambda_od=lambda_od,
                lambda_d=lambda_d,
                device=device,
            )
            print(
                f"epoch {epoch + 1:03d}/{epochs}\n"
                f"  Train - Total: {last_train['train_total']:.4f} | "
                f"Recon: {last_train['train_recon']:.4f} | "
                f"KL: {last_train['train_kl']:.4f} | "
                f"DIP: {last_train['train_dip']:.4f} | "
                f"DIP diag: {last_train['train_dip_diag']:.4f} | "
                f"DIP offdiag: {last_train['train_dip_offdiag']:.4f}\n"
                f"  Eval  - Total: {current_eval['val_total_dipvae']:.4f} | "
                f"Recon: {current_eval['val_recon']:.4f} | "
                f"KL: {current_eval['val_kl']:.4f} | "
                f"DIP: {current_eval['val_dip']:.4f} | "
                f"DIP diag: {current_eval['val_dip_diag']:.4f} | "
                f"DIP offdiag: {current_eval['val_dip_offdiag']:.4f}"
            )

    val_metrics = evaluate_dipvae_components(
        model=model,
        data_loader=val_loader,
        beta=beta,
        dip_type=dip_type,
        lambda_od=lambda_od,
        lambda_d=lambda_d,
        device=device,
    )

    return model, {**last_train, **val_metrics}


def summarize_dipvae_cv_results(cv_results):
    summary = (
        cv_results.groupby(["dip_type", "beta", "lambda_od", "lambda_d"], as_index=False)
        .agg(
            mean_val_recon=("val_recon", "mean"),
            std_val_recon=("val_recon", "std"),
            mean_val_total_dipvae=("val_total_dipvae", "mean"),
            std_val_total_dipvae=("val_total_dipvae", "std"),
            mean_val_kl=("val_kl", "mean"),
            mean_val_dip=("val_dip", "mean"),
            mean_val_dip_diag=("val_dip_diag", "mean"),
            mean_val_dip_offdiag=("val_dip_offdiag", "mean"),
            mean_train_recon_last=("train_recon", "mean"),
            mean_train_total_last=("train_total", "mean"),
        )
        .reset_index(drop=True)
    )
    summary["rank_val_recon"] = summary["mean_val_recon"].rank(method="min")
    summary["rank_val_total_dipvae"] = summary["mean_val_total_dipvae"].rank(
        method="min"
    )
    summary["mean_two_metric_rank"] = (
        summary["rank_val_recon"] + summary["rank_val_total_dipvae"]
    ) / 2.0

    return summary.sort_values(
        ["dip_type", "mean_two_metric_rank", "mean_val_recon"]
    ).reset_index(drop=True)


def run_dipvae_beta_cv(
    X_df,
    dip_types,
    beta_grid,
    output_dir,
    n_splits=3,
    epochs=75,
    latent_dim=5,
    hidden_dims=None,
    dropout_rate=0.2,
    batch_size=16,
    lr_vae=1e-4,
    lambda_od=1.0,
    lambda_d=10.0,
    base_seed=42,
    device=None,
    print_every=0,
):
    if hidden_dims is None:
        hidden_dims = [256, 128, 64]
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "dip_types": list(dip_types),
        "beta_grid": [float(v) for v in beta_grid],
        "n_splits": n_splits,
        "epochs": epochs,
        "latent_dim": latent_dim,
        "hidden_dims": list(hidden_dims),
        "dropout_rate": dropout_rate,
        "batch_size": batch_size,
        "lr_vae": lr_vae,
        "lambda_od": lambda_od,
        "lambda_d": lambda_d,
        "base_seed": base_seed,
        "device": str(device),
        "input_dim": int(X_df.shape[1]),
        "n_samples": int(X_df.shape[0]),
        "loss_convention": "MSE reconstruction is per-sample feature-sum averaged over batch.",
        "objective": "recon + beta * KL + DIP(lambda_od, lambda_d)",
    }
    with open(output_dir / "dipvae_cv_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=base_seed)
    combos = list(itertools.product(dip_types, beta_grid))
    rows = []

    for combo_id, (dip_type, beta) in enumerate(combos, start=1):
        print(
            f"\n### DIP combo {combo_id}/{len(combos)}: "
            f"dip_type={dip_type}, beta={beta}, "
            f"lambda_od={lambda_od}, lambda_d={lambda_d} ###"
        )

        for fold_id, (train_idx, val_idx) in enumerate(kf.split(X_df), start=1):
            fold_seed = base_seed + combo_id * 1000 + fold_id
            train_df = X_df.iloc[train_idx].reset_index(drop=True)
            val_df = X_df.iloc[val_idx].reset_index(drop=True)

            _, metrics = train_dipvae_one_fold(
                train_df=train_df,
                val_df=val_df,
                dip_type=dip_type,
                beta=beta,
                lambda_od=lambda_od,
                lambda_d=lambda_d,
                latent_dim=latent_dim,
                hidden_dims=hidden_dims,
                dropout_rate=dropout_rate,
                batch_size=batch_size,
                lr_vae=lr_vae,
                epochs=epochs,
                device=device,
                seed=fold_seed,
                print_every=print_every,
            )

            row = {
                "combo_id": combo_id,
                "fold": fold_id,
                "seed": fold_seed,
                "dip_type": dip_type,
                "beta": float(beta),
                "lambda_od": float(lambda_od),
                "lambda_d": float(lambda_d),
                "epochs": int(epochs),
                "latent_dim": int(latent_dim),
                **metrics,
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(
                output_dir / "dipvae_cv_fold_results.csv", index=False
            )

            print(
                f"fold {fold_id}: "
                f"val_recon={row['val_recon']:.4f}, "
                f"val_total_dipvae={row['val_total_dipvae']:.4f}, "
                f"val_kl={row['val_kl']:.4f}, "
                f"val_dip={row['val_dip']:.4f}"
            )

    cv_results = pd.DataFrame(rows)
    cv_summary = summarize_dipvae_cv_results(cv_results)

    cv_results.to_csv(output_dir / "dipvae_cv_fold_results.csv", index=False)
    cv_summary.to_csv(output_dir / "dipvae_cv_summary.csv", index=False)

    return cv_results, cv_summary


def run_dipvae_lambda_cv(
    X_df,
    dip_types,
    lambda_od_grid,
    lambda_d_grid,
    output_dir,
    fixed_beta=1.0,
    n_splits=3,
    epochs=75,
    latent_dim=5,
    hidden_dims=None,
    dropout_rate=0.2,
    batch_size=16,
    lr_vae=1e-4,
    base_seed=42,
    device=None,
    print_every=0,
):
    """Tune DIP-VAE lambda_od/lambda_d with beta fixed.

    This matches the paper-style comparison setup we use for DIP-VAE:
    DIP-VAE does not use gamma or C, and beta is kept fixed while the
    DIP covariance penalties are tuned.
    """
    if hidden_dims is None:
        hidden_dims = [256, 128, 64]
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "dip_types": list(dip_types),
        "fixed_beta": float(fixed_beta),
        "lambda_od_grid": [float(v) for v in lambda_od_grid],
        "lambda_d_grid": [float(v) for v in lambda_d_grid],
        "n_splits": n_splits,
        "epochs": epochs,
        "latent_dim": latent_dim,
        "hidden_dims": list(hidden_dims),
        "dropout_rate": dropout_rate,
        "batch_size": batch_size,
        "lr_vae": lr_vae,
        "base_seed": base_seed,
        "device": str(device),
        "input_dim": int(X_df.shape[1]),
        "n_samples": int(X_df.shape[0]),
        "loss_convention": "MSE reconstruction is per-sample feature-sum averaged over batch.",
        "objective": "recon + fixed_beta * KL + DIP(lambda_od, lambda_d)",
    }
    with open(output_dir / "dipvae_lambda_cv_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=base_seed)
    combos = list(itertools.product(dip_types, lambda_od_grid, lambda_d_grid))
    rows = []

    for combo_id, (dip_type, lambda_od, lambda_d) in enumerate(combos, start=1):
        print(
            f"\n### DIP lambda combo {combo_id}/{len(combos)}: "
            f"dip_type={dip_type}, beta={fixed_beta}, "
            f"lambda_od={lambda_od}, lambda_d={lambda_d} ###"
        )

        for fold_id, (train_idx, val_idx) in enumerate(kf.split(X_df), start=1):
            fold_seed = base_seed + combo_id * 1000 + fold_id
            train_df = X_df.iloc[train_idx].reset_index(drop=True)
            val_df = X_df.iloc[val_idx].reset_index(drop=True)

            _, metrics = train_dipvae_one_fold(
                train_df=train_df,
                val_df=val_df,
                dip_type=dip_type,
                beta=fixed_beta,
                lambda_od=lambda_od,
                lambda_d=lambda_d,
                latent_dim=latent_dim,
                hidden_dims=hidden_dims,
                dropout_rate=dropout_rate,
                batch_size=batch_size,
                lr_vae=lr_vae,
                epochs=epochs,
                device=device,
                seed=fold_seed,
                print_every=print_every,
            )

            row = {
                "combo_id": combo_id,
                "fold": fold_id,
                "seed": fold_seed,
                "dip_type": dip_type,
                "beta": float(fixed_beta),
                "lambda_od": float(lambda_od),
                "lambda_d": float(lambda_d),
                "epochs": int(epochs),
                "latent_dim": int(latent_dim),
                **metrics,
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(
                output_dir / "dipvae_lambda_cv_fold_results.csv", index=False
            )

            print(
                f"fold {fold_id}: "
                f"val_recon={row['val_recon']:.4f}, "
                f"val_total_dipvae={row['val_total_dipvae']:.4f}, "
                f"val_kl={row['val_kl']:.4f}, "
                f"val_dip={row['val_dip']:.4f}"
            )

    cv_results = pd.DataFrame(rows)
    cv_summary = summarize_dipvae_cv_results(cv_results)

    cv_results.to_csv(output_dir / "dipvae_lambda_cv_fold_results.csv", index=False)
    cv_summary.to_csv(output_dir / "dipvae_lambda_cv_summary.csv", index=False)

    return cv_results, cv_summary
