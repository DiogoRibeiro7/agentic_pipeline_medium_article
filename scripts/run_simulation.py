from __future__ import annotations

from pathlib import Path

from agentic_pipeline_errors import run_simulation


def main() -> None:
    """Run the article simulation and write outputs to the outputs directory."""
    output_dir = Path("outputs")
    _, summary = run_simulation(output_dir=output_dir)
    print(summary.round(4).to_string(index=False))
    print(f"\nWrote simulation outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
