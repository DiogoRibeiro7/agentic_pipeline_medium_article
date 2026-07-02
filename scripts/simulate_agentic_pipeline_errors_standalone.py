from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap_local_imports() -> None:
    """Allow running directly from source without prior editable installation."""
    project_root = Path(__file__).resolve().parents[1]
    src_root = project_root / "src"
    src_root_str = str(src_root)
    if src_root_str not in sys.path:
        sys.path.insert(0, src_root_str)


_bootstrap_local_imports()

from agentic_pipeline_errors import run_simulation


def main() -> None:
    """Run the article simulation and write outputs to the outputs directory."""
    output_dir = Path("outputs")
    _, summary = run_simulation(output_dir=output_dir)
    print(summary.round(4).to_string(index=False))
    print(f"\nWrote simulation outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

