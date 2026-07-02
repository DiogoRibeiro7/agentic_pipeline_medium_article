from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PipelineStage:
    """Configuration for one stage of an agentic data pipeline.

    Attributes:
        name: Human-readable stage name.
        drift: Expected error introduced by this stage.
        volatility: Random error scale introduced by this stage.
        amplification: Multiplicative factor applied to the previous stage's error.
    """

    name: str
    drift: float
    volatility: float
    amplification: float


def validate_positive_int(value: int, name: str, allow_zero: bool = False) -> None:
    """Validate that an integer is within accepted bounds.

    Args:
        value: Value to validate.
        name: Variable name used in the exception message.

    Raises:
        TypeError: If value is not an integer.
        ValueError: If value is outside the accepted range.
    """
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    min_value = 0 if allow_zero else 1
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}.")


def validate_pipeline_stages(stages: list[PipelineStage]) -> None:
    """Validate a list of pipeline stages.

    Args:
        stages: Ordered list of pipeline stages.

    Raises:
        TypeError: If stages is not a list or contains invalid items.
        ValueError: If stages is empty or contains invalid numerical values.
    """
    if not isinstance(stages, list):
        raise TypeError("stages must be a list of PipelineStage objects.")
    if not stages:
        raise ValueError("stages must contain at least one PipelineStage.")

    for index, stage in enumerate(stages):
        if not isinstance(stage, PipelineStage):
            raise TypeError(f"stages[{index}] must be a PipelineStage instance.")
        if not isinstance(stage.name, str) or not stage.name.strip():
            raise ValueError(f"stages[{index}].name must be a non-empty string.")
        for field_name in ("drift", "volatility", "amplification"):
            value = getattr(stage, field_name)
            if not isinstance(value, (int, float)):
                raise TypeError(f"stages[{index}].{field_name} must be numeric.")
        if stage.volatility < 0:
            raise ValueError(f"stages[{index}].volatility must be non-negative.")


def default_stages() -> list[PipelineStage]:
    """Return the default stages used in the Medium article simulation."""
    return [
        PipelineStage("1. User request / specification", 0.010, 0.030, 1.00),
        PipelineStage("2. Context retrieval", 0.015, 0.040, 1.05),
        PipelineStage("3. Tool selection", 0.020, 0.050, 1.10),
        PipelineStage("4. Data extraction", 0.025, 0.060, 1.15),
        PipelineStage("5. Transformation / feature logic", 0.030, 0.075, 1.20),
        PipelineStage("6. Modelling / reasoning", 0.035, 0.090, 1.25),
        PipelineStage("7. Evaluation / validation", -0.020, 0.055, 0.80),
        PipelineStage("8. Report / business action", 0.025, 0.070, 1.15),
    ]


def simulate_downstream_error(
    stages: list[PipelineStage],
    n_paths: int,
    random_seed: int,
) -> pd.DataFrame:
    """Simulate downstream error accumulation in an agentic pipeline.

    The model is a stage-indexed Brownian-like process:

        E_t = amplification_t * E_{t-1} + drift_t + volatility_t * Z_t

    where Z_t is a standard normal shock. The amplification term represents
    how an upstream error becomes harder to remove after it has been transformed,
    summarized, modelled, or used for action.

    Args:
        stages: Ordered pipeline stages.
        n_paths: Number of Monte Carlo paths.
        random_seed: Seed for reproducible simulations.

    Returns:
        A tidy DataFrame with one row per path and pipeline stage.
    """
    validate_pipeline_stages(stages)
    validate_positive_int(n_paths, "n_paths")
    validate_positive_int(random_seed, "random_seed", allow_zero=True)

    generator = np.random.default_rng(random_seed)
    current_error = np.zeros(n_paths, dtype=float)
    records: list[dict[str, float | int | str]] = []

    for stage_index, stage in enumerate(stages, start=1):
        shock = generator.normal(loc=0.0, scale=1.0, size=n_paths)

        # Brownian-like random walk with downstream amplification.
        current_error = (
            stage.amplification * current_error
            + stage.drift
            + stage.volatility * shock
        )

        for path_id, error in enumerate(current_error):
            records.append(
                {
                    "path_id": path_id,
                    "stage_index": stage_index,
                    "stage": stage.name,
                    "error": float(error),
                    "absolute_error": float(abs(error)),
                }
            )

    return pd.DataFrame.from_records(records)


def summarize_error(simulation: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Summarize simulated errors by pipeline stage.

    Args:
        simulation: Output from simulate_downstream_error.
        threshold: Absolute error threshold used to compute breach probability.

    Returns:
        Stage-level summary statistics.
    """
    if not isinstance(simulation, pd.DataFrame):
        raise TypeError("simulation must be a pandas DataFrame.")
    if not isinstance(threshold, (int, float)):
        raise TypeError("threshold must be numeric.")
    if threshold <= 0:
        raise ValueError("threshold must be positive.")

    required_columns: Final[set[str]] = {"stage_index", "stage", "absolute_error"}
    missing_columns = required_columns.difference(simulation.columns)
    if missing_columns:
        raise ValueError(f"simulation is missing columns: {sorted(missing_columns)}")

    return (
        simulation.groupby(["stage_index", "stage"], as_index=False)
        .agg(
            mean_abs_error=("absolute_error", "mean"),
            median_abs_error=("absolute_error", "median"),
            p90_abs_error=("absolute_error", lambda values: values.quantile(0.90)),
            p95_abs_error=("absolute_error", lambda values: values.quantile(0.95)),
            breach_probability=(
                "absolute_error",
                lambda values: float((values > threshold).mean()),
            ),
        )
        .sort_values("stage_index")
    )


def export_plots(
    simulation: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
    error_threshold: float,
) -> None:
    """Export article-ready simulation plots.

    Args:
        simulation: Path-level simulation output.
        summary: Stage-level error summary.
        output_dir: Directory where PNG files should be written.
        error_threshold: Absolute error threshold shown in the charts.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_paths = simulation[simulation["path_id"].isin(range(60))]
    plt.figure(figsize=(11, 6))
    for _, path_frame in sample_paths.groupby("path_id"):
        plt.plot(path_frame["stage_index"], path_frame["error"], linewidth=0.8, alpha=0.45)
    plt.axhline(error_threshold, linestyle="--", linewidth=1)
    plt.axhline(-error_threshold, linestyle="--", linewidth=1)
    plt.xticks(summary["stage_index"], summary["stage"], rotation=35, ha="right")
    plt.title("Brownian-like downstream error paths in an agentic pipeline")
    plt.xlabel("Pipeline stage")
    plt.ylabel("Signed error")
    plt.tight_layout()
    plt.savefig(output_dir / "brownian_error_paths.png", dpi=180)
    plt.close()

    plt.figure(figsize=(11, 6))
    plt.plot(summary["stage_index"], summary["mean_abs_error"], marker="o", label="Mean absolute error")
    plt.plot(summary["stage_index"], summary["p90_abs_error"], marker="o", label="90th percentile")
    plt.plot(summary["stage_index"], summary["p95_abs_error"], marker="o", label="95th percentile")
    plt.xticks(summary["stage_index"], summary["stage"], rotation=35, ha="right")
    plt.title("Downstream error increases when validation is weak")
    plt.xlabel("Pipeline stage")
    plt.ylabel("Absolute error")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "downstream_error_summary.png", dpi=180)
    plt.close()

    plt.figure(figsize=(11, 6))
    plt.plot(summary["stage_index"], summary["breach_probability"], marker="o")
    plt.xticks(summary["stage_index"], summary["stage"], rotation=35, ha="right")
    plt.title(f"Probability that absolute error exceeds {error_threshold:.2f}")
    plt.xlabel("Pipeline stage")
    plt.ylabel("Breach probability")
    plt.ylim(0, min(1.0, max(0.10, float(summary["breach_probability"].max()) + 0.10)))
    plt.tight_layout()
    plt.savefig(output_dir / "error_breach_probability.png", dpi=180)
    plt.close()


def run_simulation(
    output_dir: Path,
    n_paths: int = 10_000,
    random_seed: int = 42,
    error_threshold: float = 0.35,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full simulation and export CSV files and plots.

    Args:
        output_dir: Base directory where outputs should be written.
        n_paths: Number of Monte Carlo paths.
        random_seed: Random seed for reproducibility.
        error_threshold: Absolute error threshold for breach probability.

    Returns:
        Tuple containing the full path-level simulation and stage-level summary.
    """
    validate_positive_int(n_paths, "n_paths")
    validate_positive_int(random_seed, "random_seed", allow_zero=True)

    csv_dir = output_dir / "csv"
    figure_dir = output_dir / "figures"
    csv_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    simulation = simulate_downstream_error(
        stages=default_stages(),
        n_paths=n_paths,
        random_seed=random_seed,
    )
    summary = summarize_error(simulation, threshold=error_threshold)

    simulation.to_csv(csv_dir / "brownian_downstream_error_paths.csv", index=False)
    summary.to_csv(csv_dir / "brownian_downstream_error_summary.csv", index=False)
    export_plots(simulation, summary, figure_dir, error_threshold)

    return simulation, summary
