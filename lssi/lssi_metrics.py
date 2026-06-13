from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
import ast
import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


@dataclass
class ReferenceInfo:
    """Reference run metadata used by informative-only LSSI variants."""

    reference_run_id: int | None
    informative_rows: list[int]
    k_max: int | None
    source: str


@dataclass
class LSSIResult:
    """One-row result container for the LSSI family."""

    n_latents: int
    n_features: int
    tau: float
    c1_all: float
    c1_info: float
    c1: float
    n_covered_features_all: int
    n_covered_features_info: int
    n_covered_features: int
    k_max: int | None
    k_eff_all: float
    c_eff_all: float
    k_eff_info: float
    c_eff_info: float
    informative_rows: str
    dominant_row_degenerate: bool
    legacy_lssi_all: float
    legacy_lssi_info: float
    lssi1_eff_all: float
    lssi1_eff_info: float
    lssi2_eff_all: float
    lssi2_eff_info: float
    lssi0_known_factor: float | None = None
    lssi0_c_known: float | None = None
    lssi0_pairwise: float | None = None

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(self)])


def _as_abs_array(matrix: pd.DataFrame | np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"LSSI expects a 2D matrix, got shape {arr.shape}")
    return np.abs(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))


def orient_latent_by_feature(df: pd.DataFrame, source_name: str = "") -> pd.DataFrame:
    """
    Return matrix as LD x feature.

    Current aligned outputs already use LD x feature for FVH-LT and
    `average_D_abs_matrix_latent_by_feature.csv` for DBSR-LS. This function is
    a guard for older/raw files such as feature x LD S/D matrices.
    """

    name = source_name.lower()
    index_like_ld = sum(str(x).lower().startswith(("ld", "latent")) for x in df.index[:5])
    col_like_ld = sum(str(x).lower().startswith(("ld", "latent")) for x in df.columns[:5])

    if "latent_by_feature" in name:
        return df
    if "feature_by_latent" in name:
        return df.T
    if "average_s_abs_matrix" in name or "average_d_abs_matrix.csv" == name:
        return df.T
    if col_like_ld > index_like_ld:
        return df.T
    if index_like_ld > col_like_ld:
        return df
    if df.shape[0] > df.shape[1] and df.shape[1] <= 100:
        return df.T
    return df


def pth_largest_tau(A_abs: np.ndarray) -> float:
    """tau is the p-th largest value among all entries, where p = #features."""

    if A_abs.size == 0:
        return 0.0
    p = A_abs.shape[1]
    flat_desc = np.sort(A_abs.reshape(-1))[::-1]
    rank = min(max(int(p), 1), flat_desc.size)
    return float(flat_desc[rank - 1])


def feature_coverage_c1(A_abs: np.ndarray, tau: float, atol: float = 1e-12) -> tuple[float, int]:
    """c1 = fraction of features with at least one entry >= tau."""

    if A_abs.shape[1] == 0:
        return 0.0, 0
    covered = (A_abs >= (tau - atol)).any(axis=0)
    n_covered = int(covered.sum())
    return float(n_covered / A_abs.shape[1]), n_covered


def threshold_matrix(
    A_abs: np.ndarray,
    tau: float,
    atol: float = 1e-12,
    strict: bool = False,
) -> np.ndarray:
    """
    A_tilde_ki = |A_ki| 1{|A_ki| >= tau} by default.

    LSSI uses the inclusive threshold `>= tau`. The `strict=True` option is
    available for sensitivity checks against an exclusive-threshold variant.
    """

    if strict:
        return np.where(A_abs > (tau + atol), A_abs, 0.0)
    return np.where(A_abs >= (tau - atol), A_abs, 0.0)


def has_dominant_row(A_abs: np.ndarray, atol: float = 1e-12) -> bool:
    """Degenerate case: one LD dominates all other LDs feature-wise."""

    if A_abs.size == 0 or float(A_abs.sum()) <= atol:
        return False
    col_max = A_abs.max(axis=0)
    dominates = (A_abs >= (col_max - atol)).all(axis=1) & (A_abs.sum(axis=1) > atol)
    return bool(dominates.any())


def row_masses(A: np.ndarray) -> np.ndarray:
    return A.sum(axis=1).astype(float)


def k_eff_from_masses(masses: np.ndarray, atol: float = 1e-12) -> float:
    total = float(masses.sum())
    if total <= atol:
        return 0.0
    pi = masses / total
    denom = float(np.square(pi).sum())
    return float(1.0 / denom) if denom > atol else 0.0


def c_eff_from_k_eff(k_eff: float, k_max: int | None, atol: float = 1e-12) -> float:
    """
    c_eff = min((K_eff - 1) / (K_max - 1), 1).

    If K_max is unknown, no effective-LD correction is applied. If K_max = 1,
    the paper's special case sets the correction to 0.
    """

    if k_max is None:
        return 1.0
    if int(k_max) <= 1:
        return 0.0
    value = (float(k_eff) - 1.0) / (float(k_max) - 1.0)
    if value <= atol:
        return 0.0
    return float(min(value, 1.0))


def pairwise_separation(
    A_abs: np.ndarray,
    rows: Iterable[int] | None = None,
    denominator_masses: Sequence[float] | None = None,
    atol: float = 1e-12,
) -> float:
    """
    Mass-weighted average pairwise non-overlap:
    sum ||A_k - A_j||_1 / sum (||A_k||_1 + ||A_j||_1).
    """

    if rows is None:
        row_idx = np.arange(A_abs.shape[0], dtype=int)
    else:
        row_idx = np.asarray(list(rows), dtype=int)
    if row_idx.size < 2:
        return 0.0

    sub = A_abs[row_idx]
    masses = np.asarray(denominator_masses, dtype=float) if denominator_masses is not None else row_masses(A_abs)
    sub_masses = masses[row_idx]
    if float(sub_masses.sum()) <= atol:
        return 0.0

    numerator = 0.0
    denominator = 0.0
    for i, j in combinations(range(row_idx.size), 2):
        denom_ij = float(sub_masses[i] + sub_masses[j])
        if denom_ij <= atol:
            continue
        numerator += float(np.abs(sub[i] - sub[j]).sum())
        denominator += denom_ij
    return float(numerator / denominator) if denominator > atol else 0.0


def active_rows_by_threshold(A_abs: np.ndarray, tau: float, atol: float = 1e-12) -> list[int]:
    A_tilde = threshold_matrix(A_abs, tau, atol=atol)
    return np.flatnonzero(row_masses(A_tilde) > atol).astype(int).tolist()


def sanitize_kl(kl_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Match the KL cleanup used by the alignment/GAS code."""

    kl = np.asarray(kl_values, dtype=float)
    kl = np.nan_to_num(kl, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(kl, 0.0, None)


def high_low_dims_from_kl(
    kl_values: Sequence[float] | np.ndarray,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Cluster latent dimensions into high-KL and low-KL groups.

    This intentionally mirrors `fa15_structure_methods.high_low_dims_from_kl`,
    so informative-only LSSI uses the same reference-run definition as the
    alignment procedure.
    """

    kl = sanitize_kl(kl_values)
    if len(kl) < 2:
        return np.arange(len(kl), dtype=int), np.array([], dtype=int)

    log_kl = np.log(kl + 1e-10)
    if np.allclose(log_kl, log_kl[0]):
        return np.arange(len(kl), dtype=int), np.array([], dtype=int)

    labels = KMeans(n_clusters=2, n_init=10, random_state=random_state).fit_predict(
        log_kl.reshape(-1, 1)
    )
    means = [log_kl[labels == label].mean() for label in range(2)]
    high_label = int(np.argmax(means))
    high_dims = np.flatnonzero(labels == high_label).astype(int)
    low_dims = np.flatnonzero(labels != high_label).astype(int)
    return high_dims, low_dims


def parse_int_list(value) -> list[int]:
    """Parse list strings such as '[0, 2, 5]' into Python int lists."""

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return [int(x) for x in value]
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, np.ndarray)):
            return [int(x) for x in parsed]
    except Exception:
        pass
    return [int(x) for x in re.findall(r"-?\d+", text)]


def _bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["true", "1", "yes", "y"])


def reference_info_from_alignment(aligned_dir: Path, matrix_df: pd.DataFrame | None = None) -> ReferenceInfo:
    """
    Recover reference run and informative rows from aligned output folders.

    Priority:
    1. Explicit informative-row columns in summary files.
    2. Reference run ID from summary files, then KL clustering from that run's
       `latent_statistics.csv`.
    3. `reference_matrix_run_N.csv` plus active rows from the reference matrix.
    4. Active rows from the average matrix as a last-resort fallback.
    """

    aligned_dir = Path(aligned_dir)

    def _latent_stats_candidates(run_id: int | None) -> list[Path]:
        if run_id is None:
            return []
        parent = aligned_dir.parent
        run_names = [
            f"run_{run_id}",
            f"run{run_id}",
            f"seed_{run_id}",
            f"seed{run_id}",
        ]
        candidates: list[Path] = []
        for run_name in run_names:
            run_dir = parent / run_name
            candidates.extend(
                [
                    run_dir / "latent_statistics.csv",
                    run_dir / "latent_statistics_train.csv",
                    run_dir / "latent_statistics_full.csv",
                    run_dir / "latent_stats.csv",
                ]
            )
        candidates.extend(sorted(parent.glob(f"run_{run_id}*/latent_statistics*.csv")))
        candidates.extend(sorted(parent.glob(f"run{run_id}*/latent_statistics*.csv")))

        unique: list[Path] = []
        seen = set()
        for path in candidates:
            key = str(path)
            if key not in seen:
                unique.append(path)
                seen.add(key)
        return unique

    def _kl_values_from_latent_stats(stats_df: pd.DataFrame) -> np.ndarray | None:
        kl_columns = [
            "mean_kl",
            "KL Divergence",
            "kl_divergence",
            "kl",
            "mean KL",
            "Mean KL",
        ]
        for col in kl_columns:
            if col in stats_df.columns:
                return stats_df[col].to_numpy(dtype=float)
        lowered = {str(col).strip().lower(): col for col in stats_df.columns}
        for key in ["mean_kl", "kl divergence", "kl_divergence", "kl", "mean kl"]:
            if key in lowered:
                return stats_df[lowered[key]].to_numpy(dtype=float)
        return None

    def _rows_from_reference_latent_statistics(run_id: int | None) -> list[int]:
        for stats_path in _latent_stats_candidates(run_id):
            if not stats_path.exists():
                continue
            stats_df = pd.read_csv(stats_path)
            kl_values = _kl_values_from_latent_stats(stats_df)
            if kl_values is None:
                continue
            high_dims, _ = high_low_dims_from_kl(kl_values)
            return high_dims.astype(int).tolist()
        return []

    def _rows_from_reference_matrix(run_id: int | None, k_limit: int | None = None) -> list[int]:
        candidates = []
        if run_id is not None:
            candidates.append(aligned_dir / f"reference_matrix_run_{run_id}.csv")
        candidates.extend(sorted(aligned_dir.glob("reference_matrix_run_*.csv")))
        for ref_path in candidates:
            if not ref_path.exists():
                continue
            ref_df = pd.read_csv(ref_path, index_col=0)
            ref_df = orient_latent_by_feature(ref_df, ref_path.name)
            A_ref = _as_abs_array(ref_df)
            tau_ref = pth_largest_tau(A_ref)
            A_tilde = threshold_matrix(A_ref, tau_ref)
            rho = row_masses(A_tilde)
            active = np.flatnonzero(rho > 1e-12).astype(int).tolist()
            active = sorted(active, key=lambda i: float(rho[i]), reverse=True)
            if k_limit is not None:
                active = active[: min(int(k_limit), len(active))]
            return active
        return []

    ref_summary = aligned_dir / "alignment_reference_summary.csv"
    if ref_summary.exists():
        df = pd.read_csv(ref_summary)
        ref_df = df
        if "is_reference" in df.columns:
            marked = df[_bool_series(df["is_reference"])]
            if not marked.empty:
                ref_df = marked
        elif "is_reference_run" in df.columns:
            marked = df[_bool_series(df["is_reference_run"])]
            if not marked.empty:
                ref_df = marked

        row = ref_df.iloc[0] if not ref_df.empty else df.iloc[0]
        run_id = None
        for col in ["run_id", "run", "reference_run", "reference_run_id"]:
            if col in row and pd.notna(row[col]):
                run_id = int(row[col])
                break

        info_rows: list[int] = []
        for col in [
            "high_kl_dims_zero_based",
            "reference_high_kl_dims_zero_based",
            "informative_dims_zero_based",
            "reference_informative_dims_zero_based",
        ]:
            if col in row:
                info_rows = parse_int_list(row[col])
                break

        k_max = None
        for col in ["n_high_kl_dims", "reference_n_high_kl_dims", "k_reference", "k_max"]:
            if col in row and pd.notna(row[col]):
                k_max = int(row[col])
                break
        source = "alignment_reference_summary.csv"
        if not info_rows:
            info_rows = _rows_from_reference_latent_statistics(run_id)
            if info_rows:
                source = "alignment_reference_summary.csv + reference latent_statistics.csv"
        if not info_rows:
            info_rows = _rows_from_reference_matrix(run_id, k_limit=k_max)
            if info_rows:
                source = "alignment_reference_summary.csv + reference matrix active rows fallback"
        if info_rows:
            k_max = len(info_rows)

        return ReferenceInfo(run_id, info_rows, k_max, source)

    kl_summary = aligned_dir / "kl_dimension_summary.csv"
    if kl_summary.exists():
        df = pd.read_csv(kl_summary)
        ref_df = df
        if "is_reference_run" in df.columns:
            marked = df[_bool_series(df["is_reference_run"])]
            if not marked.empty:
                ref_df = marked
        row = ref_df.iloc[0] if not ref_df.empty else df.iloc[0]
        run_id = int(row["run_id"]) if "run_id" in row and pd.notna(row["run_id"]) else None
        info_rows = parse_int_list(row["high_kl_dims_zero_based"]) if "high_kl_dims_zero_based" in row else []
        k_max = int(row["n_high_kl_dims"]) if "n_high_kl_dims" in row and pd.notna(row["n_high_kl_dims"]) else len(info_rows)
        source = "kl_dimension_summary.csv"
        if not info_rows:
            info_rows = _rows_from_reference_latent_statistics(run_id)
            if info_rows:
                k_max = len(info_rows)
                source = "kl_dimension_summary.csv + reference latent_statistics.csv"
        if not info_rows:
            info_rows = _rows_from_reference_matrix(run_id, k_limit=k_max)
            if info_rows:
                k_max = len(info_rows)
                source = "kl_dimension_summary.csv + reference matrix active rows fallback"
        return ReferenceInfo(run_id, info_rows, k_max, source)

    ref_mats = sorted(aligned_dir.glob("reference_matrix_run_*.csv"))
    if ref_mats:
        ref_path = ref_mats[0]
        match = re.search(r"run_(\d+)", ref_path.name)
        run_id = int(match.group(1)) if match else None
        info_rows = _rows_from_reference_latent_statistics(run_id)
        source = "reference_matrix_run_* + reference latent_statistics.csv"
        if not info_rows:
            info_rows = _rows_from_reference_matrix(run_id)
            source = "reference_matrix_run_* active rows fallback"
        return ReferenceInfo(run_id, info_rows, len(info_rows), source)

    if matrix_df is not None:
        A = _as_abs_array(matrix_df)
        tau = pth_largest_tau(A)
        info_rows = active_rows_by_threshold(A, tau)
        return ReferenceInfo(None, info_rows, len(info_rows), "average_matrix active rows fallback")

    return ReferenceInfo(None, [], None, "none")


def compute_lssi_scores(
    matrix: pd.DataFrame | np.ndarray,
    informative_rows: Sequence[int] | None = None,
    k_max: int | None = None,
    known_factor_rows: Sequence[int] | None = None,
    k0: int | None = None,
    atol: float = 1e-12,
) -> LSSIResult:
    """
    Compute the LSSI score family and optional LSSI0.

    `informative_rows` should be row indices in the aligned average matrix,
    typically the high-KL rows from the reference run after alignment.
    """

    A_abs = _as_abs_array(matrix)
    n_latents, n_features = A_abs.shape
    tau = pth_largest_tau(A_abs)
    c1_all, n_covered_all = feature_coverage_c1(A_abs, tau, atol=atol)
    dominant = has_dominant_row(A_abs, atol=atol)

    if float(A_abs.sum()) <= atol or dominant:
        return LSSIResult(
            n_latents=n_latents,
            n_features=n_features,
            tau=tau,
            c1_all=0.0,
            c1_info=0.0,
            c1=0.0,
            n_covered_features_all=0,
            n_covered_features_info=0,
            n_covered_features=0,
            k_max=k_max,
            k_eff_all=0.0,
            c_eff_all=0.0,
            k_eff_info=0.0,
            c_eff_info=0.0,
            informative_rows="",
            dominant_row_degenerate=dominant,
            legacy_lssi_all=0.0,
            legacy_lssi_info=0.0,
            lssi1_eff_all=0.0,
            lssi1_eff_info=0.0,
            lssi2_eff_all=0.0,
            lssi2_eff_info=0.0,
            lssi0_known_factor=0.0 if k0 is not None or known_factor_rows is not None else None,
            lssi0_c_known=0.0 if k0 is not None or known_factor_rows is not None else None,
            lssi0_pairwise=0.0 if k0 is not None or known_factor_rows is not None else None,
        )

    A_tilde = threshold_matrix(A_abs, tau, atol=atol)
    rho_all = row_masses(A_tilde)
    k_eff_all = k_eff_from_masses(rho_all, atol=atol)
    c_eff_all = c_eff_from_k_eff(k_eff_all, k_max, atol=atol)

    if informative_rows is None:
        info_rows = active_rows_by_threshold(A_abs, tau, atol=atol)
    else:
        info_rows = [int(i) for i in informative_rows if 0 <= int(i) < n_latents]
    info_rows = sorted(dict.fromkeys(info_rows))

    if info_rows:
        c1_info, n_covered_info = feature_coverage_c1(A_abs[info_rows], tau, atol=atol)
        rho_info = row_masses(A_tilde[info_rows])
        k_eff_info = k_eff_from_masses(rho_info, atol=atol)
    else:
        c1_info, n_covered_info = 0.0, 0
        k_eff_info = 0.0
    c_eff_info = c_eff_from_k_eff(k_eff_info, k_max, atol=atol)

    legacy_pair_all = pairwise_separation(A_abs, atol=atol)
    legacy_pair_info = pairwise_separation(A_abs, rows=info_rows, atol=atol)
    lssi1_pair_all = pairwise_separation(A_tilde, denominator_masses=rho_all, atol=atol)
    lssi1_pair_info = pairwise_separation(A_tilde, rows=info_rows, denominator_masses=rho_all, atol=atol)
    lssi2_pair_all = legacy_pair_all
    lssi2_pair_info = legacy_pair_info

    lssi0_value = None
    lssi0_c_known = None
    lssi0_pair = None
    if known_factor_rows is not None or k0 is not None:
        if known_factor_rows is None:
            rows0 = active_rows_by_threshold(A_abs, tau, atol=atol)
            if k0 is not None and len(rows0) > int(k0):
                rows0 = sorted(rows0, key=lambda i: float(rho_all[i]), reverse=True)[: int(k0)]
        else:
            rows0 = [int(i) for i in known_factor_rows if 0 <= int(i) < n_latents]
        rows0 = sorted(dict.fromkeys(rows0))
        k0_eff = int(k0) if k0 is not None else len(rows0)
        active0 = [i for i in rows0 if (A_abs[i] >= (tau - atol)).any()]
        lssi0_c_known = float(len(active0) / k0_eff) if k0_eff > 0 else 0.0
        lssi0_pair = pairwise_separation(A_abs, rows=rows0, atol=atol)
        # Eq. 8 uses the global c1 coverage defined above, not rows0-only coverage.
        lssi0_value = float(c1_all * lssi0_c_known * lssi0_pair)

    return LSSIResult(
        n_latents=n_latents,
        n_features=n_features,
        tau=float(tau),
        c1_all=float(c1_all),
        c1_info=float(c1_info),
        c1=float(c1_all),
        n_covered_features_all=int(n_covered_all),
        n_covered_features_info=int(n_covered_info),
        n_covered_features=int(n_covered_all),
        k_max=None if k_max is None else int(k_max),
        k_eff_all=float(k_eff_all),
        c_eff_all=float(c_eff_all),
        k_eff_info=float(k_eff_info),
        c_eff_info=float(c_eff_info),
        informative_rows=";".join(f"LD{i + 1}" for i in info_rows),
        dominant_row_degenerate=bool(dominant),
        legacy_lssi_all=float(c1_all * legacy_pair_all),
        legacy_lssi_info=float(c1_info * legacy_pair_info),
        lssi1_eff_all=float(c1_all * c_eff_all * lssi1_pair_all),
        lssi1_eff_info=float(c1_info * c_eff_info * lssi1_pair_info),
        lssi2_eff_all=float(c1_all * c_eff_all * lssi2_pair_all),
        lssi2_eff_info=float(c1_info * c_eff_info * lssi2_pair_info),
        lssi0_known_factor=lssi0_value,
        lssi0_c_known=lssi0_c_known,
        lssi0_pairwise=lssi0_pair,
    )


def choose_average_matrix(aligned_dir: Path, method: str) -> Path | None:
    """Choose the paper-aligned average matrix file for a result folder."""

    aligned_dir = Path(aligned_dir)
    method_l = method.lower()
    if method_l.startswith("dbsr"):
        candidates = [
            "average_D_abs_matrix_latent_by_feature.csv",
            "average_D_abs_matrix.csv",
            "average_correlation_matrix_named.csv",
            "average_correlation_matrix.csv",
        ]
    else:
        candidates = [
            "average_correlation_matrix_named.csv",
            "average_correlation_matrix.csv",
        ]
    for name in candidates:
        path = aligned_dir / name
        if path.exists():
            return path
    return None


def summarize_aligned_result(
    aligned_dir: Path,
    dataset: str,
    method: str,
    model_name: str | None = None,
    k0: int | None = None,
    known_factor_rows: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Summarize one aligned_results folder into one LSSI row."""

    aligned_dir = Path(aligned_dir)
    matrix_path = choose_average_matrix(aligned_dir, method)
    if matrix_path is None:
        raise FileNotFoundError(f"No average matrix found in {aligned_dir}")
    matrix_df = pd.read_csv(matrix_path, index_col=0)
    matrix_df = orient_latent_by_feature(matrix_df, matrix_path.name)

    ref = reference_info_from_alignment(aligned_dir, matrix_df=matrix_df)
    result = compute_lssi_scores(
        matrix_df,
        informative_rows=ref.informative_rows,
        k_max=ref.k_max,
        known_factor_rows=known_factor_rows,
        k0=k0,
    )
    row = result.to_frame().iloc[0].to_dict()
    row.update(
        {
            "dataset": dataset,
            "method": method,
            "model_name": model_name or aligned_dir.parent.name,
            "matrix_file": matrix_path.name,
            "matrix_path": str(matrix_path),
            "aligned_dir": str(aligned_dir),
            "matrix_shape": f"{matrix_df.shape[0]}x{matrix_df.shape[1]}",
            "reference_run_id": ref.reference_run_id,
            "reference_source": ref.source,
        }
    )
    front = [
        "dataset",
        "method",
        "model_name",
        "matrix_file",
        "matrix_shape",
        "reference_run_id",
        "reference_source",
        "informative_rows",
        "k_max",
        "tau",
        "c1_all",
        "c1_info",
        "c1",
        "n_covered_features_all",
        "n_covered_features_info",
        "k_eff_all",
        "c_eff_all",
        "k_eff_info",
        "c_eff_info",
        "legacy_lssi_all",
        "legacy_lssi_info",
        "lssi1_eff_all",
        "lssi1_eff_info",
        "lssi2_eff_all",
        "lssi2_eff_info",
        "lssi0_known_factor",
    ]
    df = pd.DataFrame([row])
    return df[[c for c in front if c in df.columns] + [c for c in df.columns if c not in front]]


def find_aligned_dirs(root: Path) -> list[Path]:
    """Find both standard and white-wine DBSR aligned output folders."""

    root = Path(root)
    dirs = list(root.glob("**/aligned_results")) + list(root.glob("**/aligned_results_dbsr_ls"))
    return sorted(set(dirs))


def infer_dataset_method_from_path(aligned_dir: Path) -> tuple[str, str]:
    text = str(aligned_dir).lower()
    dataset = "unknown"
    for key in ["fa15", "fa100", "football", "soccer", "white-wine", "white_wine", "uci_rnaseq", "rnaseq"]:
        if key in text:
            dataset = key
            break

    if "dbsr" in text or aligned_dir.name == "aligned_results_dbsr_ls":
        method = "DBSR-LS"
    else:
        method = "FVH-LT"
    if ("white-wine/fvhlt" in text or "white_wine/fvhlt" in text) and aligned_dir.name == "aligned_results":
        method = "FVH-LT"
    return dataset, method


def summarize_all_aligned_results(root: Path) -> pd.DataFrame:
    """Scan a project/data folder and compute LSSI summaries where possible."""

    rows = []
    for aligned_dir in find_aligned_dirs(root):
        dataset, method = infer_dataset_method_from_path(aligned_dir)
        k0 = 4 if dataset == "fa15" else 6 if dataset == "fa100" else None
        try:
            summary = summarize_aligned_result(
                aligned_dir=aligned_dir,
                dataset=dataset,
                method=method,
                model_name=aligned_dir.parent.name,
                k0=k0,
            )
            rows.append(summary)
        except FileNotFoundError:
            continue
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)
