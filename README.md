This repository is a curated reproducibility package for the arXiv v1 paper. 
It is not a full hardware re-execution archive. 
IBM Quantum credentials, Runtime account files, raw workbooks, exploratory runs, and stale intermediate outputs are not included.

## What is included

- `scripts/build_paper_assets.py`: regenerates the main manuscript tables and figures from released summary JSON files.
- `scripts/build_mps_vs_hardware_assets.py`: regenerates the MPS-vs-hardware table and figure.
- `scripts/freeze_graphs_from_xlsx.py`: optional provenance script for regenerating sanitized event JSONs and frozen graph JSONs from local Excel workbooks.
- `data/benchmark_graphs/`: frozen temporal-bipartite graph JSON files for H16, H32, H66, and H110.
- `data/sanitized_events/`: sanitized event lists containing event ID, time, label, and pseudonymized source IDs.
- `outputs/paper_build/summaries/`: derived hardware-result summaries used by the plotting scripts.
- `outputs/paper_build/baselines/`: classical baseline result JSON files.
- `outputs/paper_build/routing/`: routing-overhead metric JSON files.
- `outputs/simulator_p1_repeats/qaoa_p1_mps_summary.json`: noiseless finite-shot MPS QAOA summary.
- `paper_build_config.json`: figure titles, colors, seed windows, and output configuration.