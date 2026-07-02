# Agentic Pipelines and Downstream Error Simulation

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Packaging: Poetry](https://img.shields.io/badge/packaging-poetry-60A5FA.svg)](https://python-poetry.org/)

Python code and figures for simulating how small upstream errors accumulate
downstream in an agentic pipeline. The model treats stage-to-stage error as a
Brownian-like process and uses Monte Carlo simulation to estimate how error
grows and how often it breaches a tolerance threshold.

This repository accompanies a Medium article on agentic pipeline architecture.

## Structure

```text
images/
  schemas/                   # Schematic diagrams of the pipeline architecture
  simulation/                # Simulation plots used in the article
outputs/
  csv/                       # Monte Carlo simulation outputs (CSV)
  figures/                   # Matplotlib simulation figures
src/
  agentic_pipeline_errors/   # Reusable simulation package
scripts/
  run_simulation.py          # Run from the installed package
  simulate_agentic_pipeline_errors_standalone.py
pyproject.toml               # Poetry project definition
```

## Requirements

- Python 3.10+
- [Poetry](https://python-poetry.org/docs/#installation)

## Setup

```bash
poetry install
```

## Run the simulation

```bash
poetry run python scripts/run_simulation.py
```

The script writes CSV files into `outputs/csv` and figures into `outputs/figures`.

## Model

The simulation uses a Brownian-like, stage-indexed process:

```text
E_t = a_t E_{t-1} + μ_t + σ_t Z_t
```

where the current error depends on the previous stage's error, a stage-specific
bias, and a random shock.

This is a teaching model. It is not a claim that all agentic pipelines literally
follow Brownian motion. The goal is to make downstream error propagation concrete.

## License

Released under the [MIT License](LICENSE).
