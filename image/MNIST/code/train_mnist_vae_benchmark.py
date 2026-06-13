#!/usr/bin/env python3
"""
Train MNIST VAE models with pythae.

Supported model families:
  vanilla_vae, beta_vae, factor_vae, bfvae, dipvae_i, dipvae_ii,
  disentangled_beta_vae

The script saves:
  - pythae final_model and intermediate checkpoints
  - per-run loss_history.csv and loss_curve.png
  - per-run latent_statistics.csv on a fixed random eval subset
  - model_registry.csv with final_model paths
  - eval_sample_indices_1000.npy for downstream FVH-LT / DBSR-LS
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

_tmp_root = Path(os.environ.get("TMPDIR", "/tmp"))
os.environ.setdefault("MPLCONFIGDIR", str(_tmp_root / "mnist_pythae_mpl_cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(_tmp_root / "mnist_pythae_xdg_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.datasets as datasets

from pythae.models import (
    AutoModel,
    BetaVAE,
    BetaVAEConfig,
    DisentangledBetaVAE,
    DisentangledBetaVAEConfig,
    FactorVAE,
    FactorVAEConfig,
    VAE,
    VAEConfig,
)
from pythae.models.base.base_utils import ModelOutput
from pythae.models.nn.benchmarks.mnist import (
    Decoder_ResNet_AE_MNIST,
    Encoder_ResNet_VAE_MNIST,
)
from pythae.pipelines.training import TrainingPipeline
from pythae.trainers import AdversarialTrainerConfig, BaseTrainerConfig
from pythae.trainers.training_callbacks import TrainingCallback


STANDARD_FAMILIES = {"vanilla_vae", "beta_vae", "disentangled_beta_vae", "dipvae_i", "dipvae_ii"}
ADVERSARIAL_FAMILIES = {"factor_vae", "bfvae"}
CANONICAL_SIX = ["vanilla_vae", "beta_vae", "factor_vae", "bfvae", "dipvae_i", "dipvae_ii"]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ReconLossAccumulator:
    """Shared buffer pushed to by model.forward() and read by LossHistoryCallback.on_log().

    pythae does not pass model_output to on_train_step_end / on_eval_step_end,
    so the only reliable way to capture recon_loss is to accumulate it inside
    each forward() call via this shared object.
    """

    def __init__(self) -> None:
        self.train_buf: List[float] = []
        self.eval_buf:  List[float] = []
        self._eval_mode: bool = False

    def set_eval(self, flag: bool) -> None:
        self._eval_mode = flag

    def push(self, value: Any) -> None:
        v = float(value.item()) if hasattr(value, "item") else float(value)
        if self._eval_mode:
            self.eval_buf.append(v)
        else:
            self.train_buf.append(v)

    def flush_train(self) -> Optional[float]:
        if not self.train_buf:
            return None
        mean = float(np.mean(self.train_buf))
        self.train_buf = []
        return mean

    def flush_eval(self) -> Optional[float]:
        if not self.eval_buf:
            return None
        mean = float(np.mean(self.eval_buf))
        self.eval_buf = []
        return mean


class LossHistoryCallback(TrainingCallback):
    """Collect pythae epoch-level logs so they can be saved as CSV.

    Captures:
      - train_epoch_loss / eval_epoch_loss     (total objective, from on_log)
      - train_epoch_recon_loss / eval_epoch_recon_loss  (reconstruction only,
        read from a shared ReconLossAccumulator that models push to each forward)
    """

    def __init__(self, accumulator: ReconLossAccumulator) -> None:
        self.rows: List[Dict[str, float]] = []
        self._acc = accumulator

    @staticmethod
    def _as_float(value: Any) -> float:
        if hasattr(value, "item"):
            return float(value.item())
        return float(value)

    def _flatten_metric(self, row: Dict[str, float], key: str, value: Any) -> None:
        if isinstance(value, (tuple, list)):
            names = ["total", "autoencoder", "discriminator"]
            for idx, item in enumerate(value):
                suffix = names[idx] if idx < len(names) else f"part{idx}"
                row[f"{key}_{suffix}"] = self._as_float(item)
        else:
            row[key] = self._as_float(value)

    def on_train_step_begin(self, training_config, **kwargs) -> None:
        self._acc.set_eval(False)

    def on_eval_step_begin(self, training_config, **kwargs) -> None:
        self._acc.set_eval(True)

    def on_log(self, training_config: BaseTrainerConfig, logs: Dict[str, Any], **kwargs) -> None:
        row: Dict[str, float] = {"epoch": float(kwargs.get("global_step", len(self.rows) + 1))}
        for key, value in logs.items():
            self._flatten_metric(row, key, value)
        # Flush recon loss accumulators
        train_recon = self._acc.flush_train()
        eval_recon  = self._acc.flush_eval()
        if train_recon is not None:
            row["train_epoch_recon_loss"] = train_recon
        if eval_recon is not None:
            row["eval_epoch_recon_loss"] = eval_recon
        self.rows.append(row)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


class DIPVAE(BetaVAE):
    """Pythae-compatible DIP-VAE-I / DIP-VAE-II.

    This keeps pythae's MNIST encoder/decoder and save format, while replacing
    the BetaVAE loss with the DIP covariance penalty.
    """

    def __init__(
        self,
        model_config: BetaVAEConfig,
        dip_type: str = "dipvae_i",
        lambda_od: float = 1.0,
        lambda_d: float = 10.0,
        encoder=None,
        decoder=None,
    ):
        super().__init__(model_config=model_config, encoder=encoder, decoder=decoder)
        if dip_type not in {"dipvae_i", "dipvae_ii"}:
            raise ValueError("dip_type must be 'dipvae_i' or 'dipvae_ii'")
        self.dip_type = dip_type
        self.lambda_od = lambda_od
        self.lambda_d = lambda_d
        self.model_name = "DIPVAE"

    def _dip_penalty(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        batch_size = mu.size(0)
        centered_mu = mu - mu.mean(dim=0, keepdim=True)
        cov_mu = (centered_mu.t() @ centered_mu) / batch_size

        if self.dip_type == "dipvae_i":
            cov_z = cov_mu
        else:
            var_z = torch.exp(log_var).mean(dim=0)
            cov_z = cov_mu + torch.diag(var_z)

        cov_diag = torch.diag(cov_z)
        cov_offdiag = cov_z - torch.diag(cov_diag)
        dip_diag_loss = torch.sum((cov_diag - 1.0) ** 2)
        dip_offdiag_loss = torch.sum(cov_offdiag ** 2)
        return self.lambda_od * dip_offdiag_loss + self.lambda_d * dip_diag_loss

    def loss_function(self, recon_x, x, mu, log_var, z):
        if self.model_config.reconstruction_loss == "mse":
            recon_loss = 0.5 * F.mse_loss(
                recon_x.reshape(x.shape[0], -1),
                x.reshape(x.shape[0], -1),
                reduction="none",
            ).sum(dim=-1)
        elif self.model_config.reconstruction_loss == "bce":
            recon_loss = F.binary_cross_entropy(
                recon_x.reshape(x.shape[0], -1),
                x.reshape(x.shape[0], -1),
                reduction="none",
            ).sum(dim=-1)
        else:
            raise ValueError(f"Unknown reconstruction loss: {self.model_config.reconstruction_loss}")

        kld = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=-1)
        dip_loss = self._dip_penalty(mu, log_var)
        loss = recon_loss + self.beta * kld + dip_loss
        return loss.mean(dim=0), recon_loss.mean(dim=0), kld.mean(dim=0), dip_loss

    def forward(self, inputs, **kwargs):
        x = inputs["data"]
        encoder_output = self.encoder(x)
        mu, log_var = encoder_output.embedding, encoder_output.log_covariance
        std = torch.exp(0.5 * log_var)
        z, _ = self._sample_gauss(mu, std)
        recon_x = self.decoder(z)["reconstruction"]

        loss, recon_loss, kld, dip_loss = self.loss_function(recon_x, x, mu, log_var, z)
        return ModelOutput(
            recon_loss=recon_loss,
            reg_loss=kld,
            dip_loss=dip_loss,
            loss=loss,
            recon_x=recon_x,
            z=z,
        )


class BFFactorVAE(FactorVAE):
    """Full bfVAE: recon + beta * |KL - C(t)| + gamma * TC.

    It inherits pythae's FactorVAE discriminator machinery and remains compatible
    with AdversarialTrainerConfig.
    """

    def __init__(
        self,
        model_config: FactorVAEConfig,
        beta: float = 1.0,
        C: float = 0.0,
        warmup_epoch: int = 25,
        encoder=None,
        decoder=None,
    ):
        super().__init__(model_config=model_config, encoder=encoder, decoder=decoder)
        self.beta = beta
        self.C = C
        self.warmup_epoch = warmup_epoch
        self.model_name = "FactorVAE"

    def loss_function(self, recon_x, x, mu, log_var, z, z_bis_permuted, epoch: int):
        if self.model_config.reconstruction_loss == "mse":
            recon_loss = 0.5 * F.mse_loss(
                recon_x.reshape(x.shape[0], -1),
                x.reshape(x.shape[0], -1),
                reduction="none",
            ).sum(dim=-1)
        elif self.model_config.reconstruction_loss == "bce":
            recon_loss = F.binary_cross_entropy(
                recon_x.reshape(x.shape[0], -1),
                x.reshape(x.shape[0], -1),
                reduction="none",
            ).sum(dim=-1)
        else:
            raise ValueError(f"Unknown reconstruction loss: {self.model_config.reconstruction_loss}")

        kld = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=-1)
        c_factor = min(epoch / (self.warmup_epoch + 1), 1.0)
        kld_capacity = torch.abs(kld - self.C * c_factor)

        latent_adversarial_score = self.discriminator(z)
        tc_loss = (latent_adversarial_score[:, 0] - latent_adversarial_score[:, 1]).mean()
        autoencoder_loss = recon_loss + self.beta * kld_capacity + self.gamma * tc_loss

        permuted_latent_adversarial_score = self.discriminator(z_bis_permuted)
        true_labels = torch.ones(z_bis_permuted.shape[0], dtype=torch.long, device=z.device)
        fake_labels = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
        discriminator_loss = 0.5 * (
            F.cross_entropy(latent_adversarial_score, fake_labels)
            + F.cross_entropy(permuted_latent_adversarial_score, true_labels)
        )

        return (
            recon_loss.mean(dim=0),
            autoencoder_loss.mean(dim=0),
            discriminator_loss.mean(dim=0),
            kld.mean(dim=0),
            kld_capacity.mean(dim=0),
            tc_loss,
            torch.tensor(float(self.C * c_factor), device=z.device),
        )

    def forward(self, inputs, **kwargs):
        x_in = inputs["data"]
        if x_in.shape[0] <= 1:
            raise ArithmeticError("At least 2 samples in a batch are required for FactorVAE-style training")

        epoch = int(kwargs.pop("epoch", self.warmup_epoch))
        idx = torch.randperm(x_in.shape[0], device=x_in.device)
        idx_1 = idx[int(x_in.shape[0] / 2) :]
        idx_2 = idx[: int(x_in.shape[0] / 2)]

        x = x_in[idx_1]
        encoder_output = self.encoder(x)
        mu, log_var = encoder_output.embedding, encoder_output.log_covariance
        std = torch.exp(0.5 * log_var)
        z, _ = self._sample_gauss(mu, std)
        recon_x = self.decoder(z)["reconstruction"]

        x_bis = x_in[idx_2]
        encoder_output_bis = self.encoder(x_bis)
        mu_bis, log_var_bis = encoder_output_bis.embedding, encoder_output_bis.log_covariance
        std_bis = torch.exp(0.5 * log_var_bis)
        z_bis, _ = self._sample_gauss(mu_bis, std_bis)
        z_bis_permuted = self._permute_dims(z_bis).detach()

        (
            recon_loss,
            autoencoder_loss,
            discriminator_loss,
            kld,
            kld_capacity,
            tc_loss,
            current_capacity,
        ) = self.loss_function(recon_x, x, mu, log_var, z, z_bis_permuted, epoch)

        return ModelOutput(
            loss=autoencoder_loss + discriminator_loss,
            recon_loss=recon_loss,
            reg_loss=kld,
            capacity_reg_loss=kld_capacity,
            tc_loss=tc_loss,
            current_capacity=current_capacity,
            autoencoder_loss=autoencoder_loss,
            discriminator_loss=discriminator_loss,
            recon_x=recon_x,
            recon_x_indices=idx_1,
            z=z,
            z_bis_permuted=z_bis_permuted,
        )


def load_mnist_data(data_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    data_dir.mkdir(parents=True, exist_ok=True)
    mnist_trainset = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=None)
    data = mnist_trainset.data.float().reshape(-1, 1, 28, 28) / 255.0
    train_data = data[:-10000]
    eval_data = data[-10000:]
    return train_data, eval_data


def make_model(args: argparse.Namespace):
    input_dim = (1, 28, 28)
    family = args.model_family

    if family == "vanilla_vae":
        config = VAEConfig(input_dim=input_dim, latent_dim=args.latent_dim, reconstruction_loss=args.reconstruction_loss)
        return VAE(config, encoder=Encoder_ResNet_VAE_MNIST(config), decoder=Decoder_ResNet_AE_MNIST(config))

    if family == "beta_vae":
        config = BetaVAEConfig(
            input_dim=input_dim,
            latent_dim=args.latent_dim,
            beta=args.beta,
            reconstruction_loss=args.reconstruction_loss,
        )
        return BetaVAE(config, encoder=Encoder_ResNet_VAE_MNIST(config), decoder=Decoder_ResNet_AE_MNIST(config))

    if family == "disentangled_beta_vae":
        config = DisentangledBetaVAEConfig(
            input_dim=input_dim,
            latent_dim=args.latent_dim,
            beta=args.beta,
            C=args.C,
            warmup_epoch=args.warmup_epochs,
            reconstruction_loss=args.reconstruction_loss,
        )
        return DisentangledBetaVAE(
            config,
            encoder=Encoder_ResNet_VAE_MNIST(config),
            decoder=Decoder_ResNet_AE_MNIST(config),
        )

    if family == "factor_vae":
        config = FactorVAEConfig(
            input_dim=input_dim,
            latent_dim=args.latent_dim,
            gamma=args.gamma,
            reconstruction_loss=args.reconstruction_loss,
        )
        return FactorVAE(config, encoder=Encoder_ResNet_VAE_MNIST(config), decoder=Decoder_ResNet_AE_MNIST(config))

    if family == "bfvae":
        config = FactorVAEConfig(
            input_dim=input_dim,
            latent_dim=args.latent_dim,
            gamma=args.gamma,
            reconstruction_loss=args.reconstruction_loss,
        )
        return BFFactorVAE(
            config,
            beta=args.beta,
            C=args.C,
            warmup_epoch=args.warmup_epochs,
            encoder=Encoder_ResNet_VAE_MNIST(config),
            decoder=Decoder_ResNet_AE_MNIST(config),
        )

    if family in {"dipvae_i", "dipvae_ii"}:
        config = BetaVAEConfig(
            input_dim=input_dim,
            latent_dim=args.latent_dim,
            beta=args.beta,
            reconstruction_loss=args.reconstruction_loss,
        )
        return DIPVAE(
            config,
            dip_type=family,
            lambda_od=args.lambda_od,
            lambda_d=args.lambda_d,
            encoder=Encoder_ResNet_VAE_MNIST(config),
            decoder=Decoder_ResNet_AE_MNIST(config),
        )

    raise ValueError(f"Unsupported model_family: {family}")


def _patch_model_for_recon_accumulator(model, accumulator: ReconLossAccumulator):
    """
    Monkey-patch model.forward() to push recon_loss into accumulator after each call.
    Only needed for native pythae models (VAE, BetaVAE, DisentangledBetaVAE, FactorVAE)
    whose ModelOutput.recon_loss is None. DIPVAE and BFFactorVAE already set recon_loss.
    """
    original_forward = model.forward

    def patched_forward(inputs, **kwargs):
        output = original_forward(inputs, **kwargs)
        if output.recon_loss is not None:
            accumulator.push(output.recon_loss)
        return output

    model.forward = patched_forward
    return model


def make_training_config(args: argparse.Namespace, run_dir: Path, seed: int):
    common = dict(
        output_dir=str(run_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_epochs=args.epochs,
        steps_saving=args.checkpoint_every,
        keep_best_on_train=False,
        seed=seed,
        no_cuda=(args.device == "cpu"),
    )

    if args.model_family in ADVERSARIAL_FAMILIES:
        return AdversarialTrainerConfig(
            **common,
            autoencoder_learning_rate=args.learning_rate,
            discriminator_learning_rate=args.discriminator_learning_rate,
        )

    return BaseTrainerConfig(**common, learning_rate=args.learning_rate)


def latest_training_dir(run_dir: Path) -> Path:
    candidates = [p for p in run_dir.iterdir() if p.is_dir() and "training_" in p.name]
    if not candidates:
        raise FileNotFoundError(f"No pythae training directory found under {run_dir}")
    return sorted(candidates, key=lambda p: p.stat().st_mtime)[-1]


def load_eval_model(final_model_dir: Path):
    return AutoModel.load_from_folder(str(final_model_dir))


def compute_latent_statistics(
    model,
    eval_data: torch.Tensor,
    sample_indices: np.ndarray,
    device: torch.device,
    batch_size: int,
    output_dir: Path,
) -> pd.DataFrame:
    model.eval()
    model.to(device)
    subset = eval_data[sample_indices].to(device)
    mus: List[np.ndarray] = []
    logvars: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, subset.shape[0], batch_size):
            batch = subset[start : start + batch_size]
            encoder_output = model.encoder(batch)
            mus.append(encoder_output.embedding.detach().cpu().numpy())
            logvars.append(encoder_output.log_covariance.detach().cpu().numpy())

    mu_np = np.vstack(mus)
    logvar_np = np.vstack(logvars)
    var_np = np.exp(logvar_np)
    kl_per_dim = 0.5 * (mu_np**2 + var_np - logvar_np - 1.0)

    summary = pd.DataFrame(
        {
            "Latent Dimension": [f"Latent {i + 1}" for i in range(mu_np.shape[1])],
            "Mean (Mu)": mu_np.mean(axis=0),
            "Std of Mean": mu_np.std(axis=0),
            "Variance (Sigma^2)": var_np.mean(axis=0),
            "Std of Variance": var_np.std(axis=0),
            "KL Divergence": kl_per_dim.mean(axis=0),
            "Std of KL": kl_per_dim.std(axis=0),
            "Log Variance": np.log(np.clip(var_np.mean(axis=0), 1e-12, None)),
        }
    )
    summary.to_csv(output_dir / "latent_statistics.csv", index=False)
    np.save(output_dir / "latent_mu_eval_sample.npy", mu_np)
    np.save(output_dir / "latent_logvar_eval_sample.npy", logvar_np)
    return summary


def save_loss_outputs(history: pd.DataFrame, output_dir: Path) -> None:
    if history.empty:
        return

    # Save all columns (total loss + recon loss) to CSV
    history.to_csv(output_dir / "loss_history.csv", index=False)

    x = history["epoch"] if "epoch" in history else np.arange(1, len(history) + 1)

    TOTAL_COLS = {"train_epoch_loss", "eval_epoch_loss",
                  "train_epoch_loss_total", "eval_epoch_loss_total"}
    RECON_COLS = {"train_epoch_recon_loss", "eval_epoch_recon_loss"}

    # ── Plot 1: total objective loss ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for col in history.columns:
        if col in TOTAL_COLS:
            ax.plot(x, history[col], marker="o", linewidth=1.5, label=col)
            plotted = True
    if not plotted:
        for col in history.columns:
            if col != "epoch":
                ax.plot(x, history[col], marker="o", linewidth=1.2, label=col)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Total Objective Loss")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=200)
    plt.close()

    # ── Plot 2: reconstruction loss (only if captured) ────────────────
    recon_cols_present = [c for c in RECON_COLS if c in history.columns]
    if recon_cols_present:
        fig, ax = plt.subplots(figsize=(8, 5))
        for col in recon_cols_present:
            ax.plot(x, history[col], marker="o", linewidth=1.5, label=col)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Reconstruction Loss")
        ax.set_title("Reconstruction Loss")
        ax.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "recon_loss_curve.png", dpi=200)
        plt.close()


def save_reconstruction_grid(model, eval_data: torch.Tensor, sample_indices: np.ndarray, device: torch.device, output_dir: Path) -> None:
    model.eval()
    model.to(device)
    indices = sample_indices[:16]
    images = eval_data[indices].to(device)
    with torch.no_grad():
        encoder_output = model.encoder(images)
        mu = encoder_output.embedding
        recon = model.decoder(mu)["reconstruction"].detach().cpu()

    original = images.detach().cpu()
    fig, axes = plt.subplots(2, len(indices), figsize=(len(indices), 2.2))
    for i in range(len(indices)):
        axes[0, i].imshow(original[i, 0], cmap="gray")
        axes[0, i].axis("off")
        axes[1, i].imshow(recon[i, 0], cmap="gray")
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Original")
    axes[1, 0].set_ylabel("Recon")
    plt.tight_layout()
    plt.savefig(output_dir / "reconstruction_grid.png", dpi=200)
    plt.close()


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train pythae MNIST VAE models.")
    parser.add_argument("--model_family", choices=sorted(STANDARD_FAMILIES | ADVERSARIAL_FAMILIES), required=True)
    parser.add_argument("--output_root", type=Path, default=Path("mnist_pythae_benchmark_results"))
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--data_dir", type=Path, default=Path("./data"))
    parser.add_argument("--num_runs", type=int, default=10)
    parser.add_argument("--base_seed", type=int, default=2026)
    parser.add_argument("--latent_dim", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--discriminator_learning_rate", type=float, default=5e-4)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=3.0)
    parser.add_argument("--C", type=float, default=0.0)
    parser.add_argument("--warmup_epochs", type=int, default=25)
    parser.add_argument("--lambda_od", type=float, default=1.0)
    parser.add_argument("--lambda_d", type=float, default=10.0)
    parser.add_argument("--checkpoint_every", type=int, default=5)
    parser.add_argument("--summary_sample_size", type=int, default=1000)
    parser.add_argument("--summary_seed", type=int, default=42)
    parser.add_argument("--reconstruction_loss", choices=["mse", "bce"], default="mse")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    experiment_name = args.experiment_name
    if experiment_name is None:
        experiment_name = (
            f"{args.model_family}_beta{args.beta}_gamma{args.gamma}_C{args.C}_"
            f"latent{args.latent_dim}_epoch{args.epochs}"
        )

    experiment_dir = args.output_root / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    config_payload = vars(args).copy()
    config_payload["output_root"] = str(args.output_root)
    config_payload["data_dir"] = str(args.data_dir)
    config_payload["experiment_name"] = experiment_name
    config_payload["device_resolved"] = str(device)
    config_payload["canonical_six_models"] = CANONICAL_SIX
    write_json(experiment_dir / "experiment_config.json", config_payload)

    print(f"Output directory: {experiment_dir}")
    print(f"Using device: {device}")
    print("Loading MNIST data...")
    train_data, eval_data = load_mnist_data(args.data_dir)
    print(f"Train data: {tuple(train_data.shape)}")
    print(f"Eval data: {tuple(eval_data.shape)}")

    rng = np.random.default_rng(args.summary_seed)
    sample_size = min(args.summary_sample_size, eval_data.shape[0])
    sample_indices = rng.choice(eval_data.shape[0], size=sample_size, replace=False)
    np.save(experiment_dir / f"eval_sample_indices_{sample_size}.npy", sample_indices)

    registry_rows: List[Dict[str, Any]] = []

    for run_id in range(1, args.num_runs + 1):
        run_seed = args.base_seed + run_id
        set_all_seeds(run_seed)
        run_dir = experiment_dir / f"run_{run_id:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n### Training {args.model_family} run {run_id}/{args.num_runs} seed={run_seed} ###")
        model = make_model(args)
        training_config = make_training_config(args, run_dir, run_seed)
        accumulator = ReconLossAccumulator()
        _patch_model_for_recon_accumulator(model, accumulator)
        history_callback = LossHistoryCallback(accumulator=accumulator)
        pipeline = TrainingPipeline(training_config=training_config, model=model)
        pipeline(train_data=train_data, eval_data=eval_data, callbacks=[history_callback])

        training_dir = latest_training_dir(run_dir)
        final_model_dir = training_dir / "final_model"
        run_summary_dir = run_dir / "summary"
        run_summary_dir.mkdir(parents=True, exist_ok=True)

        history_df = history_callback.to_frame()
        save_loss_outputs(history_df, run_summary_dir)

        eval_model = load_eval_model(final_model_dir)
        latent_stats = compute_latent_statistics(
            eval_model,
            eval_data=eval_data,
            sample_indices=sample_indices,
            device=device,
            batch_size=args.batch_size,
            output_dir=run_summary_dir,
        )
        save_reconstruction_grid(eval_model, eval_data, sample_indices, device, run_summary_dir)

        metadata = {
            "model_family": args.model_family,
            "run_id": run_id,
            "seed": run_seed,
            "training_dir": str(training_dir),
            "final_model_dir": str(final_model_dir),
            "summary_dir": str(run_summary_dir),
            "latent_dim": args.latent_dim,
            "beta": args.beta,
            "gamma": args.gamma,
            "C": args.C,
            "warmup_epochs": args.warmup_epochs,
            "lambda_od": args.lambda_od,
            "lambda_d": args.lambda_d,
            "summary_sample_size": sample_size,
            "total_kl_on_eval_sample": float(latent_stats["KL Divergence"].sum()),
        }
        write_json(run_summary_dir / "run_metadata.json", metadata)
        registry_rows.append(metadata)

    registry = pd.DataFrame(registry_rows)
    registry.to_csv(experiment_dir / "model_registry.csv", index=False)
    print(f"\nSaved model registry to: {experiment_dir / 'model_registry.csv'}")
    print("Done.")


if __name__ == "__main__":
    main()
