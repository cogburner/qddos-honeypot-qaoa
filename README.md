# Hardware-Aware QAOA for Honeypot Traffic Partitioning

This repository contains code, benchmark data, hardware-result JSON files,
simulator-result JSON files, routing metrics, and figure/table generation
scripts for:

**Hardware-Aware QAOA for Honeypot Traffic Partitioning on 100+ Qubit IBM Quantum Processors**

The paper studies a reproducible pipeline that maps labeled honeypot traffic
events to weighted MaxCut benchmark graphs and executes shallow QAOA on IBM
quantum hardware.

## What is included

- `quantum_ddos/`: Python package and CLI used for graph construction,
  MaxCut/QUBO formulation, classical baselines, QAOA execution, and analysis.
- `quantum_ddos/data/honeypot/`: frozen benchmark event and graph JSON files.
- `outputs/*_repeats/`: per-seed QAOA hardware result JSON files.
- `outputs/simulator_p1_repeats/`: noiseless finite-shot Aer/MPS QAOA baseline results.
- `outputs/paper_build/`: derived summaries, routing metrics, tables, and figures.
- `scripts/`: scripts used to regenerate paper assets.
- `paper_build_config.json`: figure titles, colors, labels, and output configuration.

IBM Quantum API tokens and account configuration files are not included.

## Quick reproduction: regenerate paper figures and tables

Install dependencies, then run:

```bash
python scripts/build_paper_assets.py --config paper_build_config.json
python scripts/build_mps_vs_hardware_assets.py
