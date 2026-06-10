#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_json(path: str | Path):
    return json.loads(Path(path).read_text())


def save_tex(df: pd.DataFrame, path: Path, column_format: str | None = None):
    tex = df.to_latex(
        index=False,
        escape=False,
        column_format=column_format,
    )
    path.write_text(tex)


def normalize_dataset(name: str) -> str:
    if str(name).startswith("H66"):
        return "H66"
    if str(name).startswith("H110"):
        return "H110"
    return str(name)


def fmt_pm(m, s, digits=3):
    return f"{float(m):.{digits}f} $\\pm$ {float(s):.{digits}f}"


def apply_style(cfg):
    fig_cfg = cfg["figure"]
    plt.rcParams.update({
        "font.size": fig_cfg["font_size"],
        "axes.titlesize": fig_cfg["title_size"],
        "axes.labelsize": fig_cfg["font_size"],
        "legend.fontsize": fig_cfg["legend_size"],
        "xtick.labelsize": fig_cfg["font_size"],
        "ytick.labelsize": fig_cfg["font_size"],
        "figure.dpi": fig_cfg["dpi"],
        "savefig.dpi": fig_cfg["dpi"],
    })


#
def _parse_seed_spec(spec) -> list[int]:
    """Parse a seed spec such as [124, 128], [124,125,126], or '124:128'."""
    if isinstance(spec, str):
        spec = spec.strip()
        if ":" in spec:
            lo, hi = spec.split(":", 1)
            return list(range(int(lo), int(hi) + 1))
        return [int(x.strip()) for x in spec.split(",") if x.strip()]

    vals = [int(x) for x in spec]
    if len(vals) == 2 and vals[0] <= vals[1]:
        return list(range(vals[0], vals[1] + 1))
    return vals


def _scaling_seed_map(cfg: dict) -> dict[str, list[int]]:
    """Return dataset-specific seed lists for the Boston scaling ladder."""
    dataset_order = [str(x) for x in cfg["dataset_order"]]

    ranges = cfg.get("scaling_seed_ranges")
    if ranges is None:
        # Backward-compatible fallback.
        lo, hi = cfg.get("scaling_seed_range", [124, 128])
        ranges = {ds: [lo, hi] for ds in dataset_order}

    seed_map = {}
    for ds in dataset_order:
        if ds not in ranges:
            raise RuntimeError(f"Missing scaling_seed_ranges entry for {ds}.")
        seed_map[ds] = _parse_seed_spec(ranges[ds])

    return seed_map


def load_boston_summary(outdir: Path, cfg: dict) -> pd.DataFrame:
    path = outdir / "summaries" / "boston_all_seed_summary.json"
    df = pd.DataFrame(load_json(path))

    df["dataset"] = df["dataset_name"].map(normalize_dataset)
    df["seed"] = pd.to_numeric(df["seed"], errors="raise").astype(int)
    df["beats_random_best"] = df["beats_random_best"].fillna(False).astype(bool)

    seed_map = _scaling_seed_map(cfg)

    pieces = []
    for ds in cfg["dataset_order"]:
        ds = str(ds)
        wanted = seed_map[ds]
        wanted_set = set(wanted)

        sub_all = df[df["dataset"].astype(str).eq(ds)].copy()
        sub = sub_all[sub_all["seed"].isin(wanted_set)].copy()

        available = sorted(sub_all["seed"].unique().tolist())
        observed = sorted(sub["seed"].unique().tolist())
        missing = sorted(wanted_set - set(observed))

        if missing:
            raise RuntimeError(
                f"Missing Boston scaling seeds for {ds}: {missing}. "
                f"Available seeds for {ds}: {available}."
            )

        duplicate_counts = sub["seed"].value_counts()
        duplicates = sorted(duplicate_counts[duplicate_counts > 1].index.tolist())
        if duplicates:
            raise RuntimeError(
                f"Duplicate Boston scaling seeds for {ds}: {duplicates}. "
                "Remove duplicate JSONs or tighten the file list used to build "
                "boston_all_seed_summary.json."
            )

        if len(sub) != len(wanted):
            raise RuntimeError(
                f"Expected {len(wanted)} {ds} rows in Boston scaling summary "
                f"for seeds {wanted}, found {len(sub)}."
            )

        pieces.append(sub)

    df = pd.concat(pieces, ignore_index=True)

    df["dataset"] = pd.Categorical(
        df["dataset"],
        categories=cfg["dataset_order"],
        ordered=True,
    )

    # Safety: H32 must be the corrected timestamped H32 graph.
    h32 = df[df["dataset"].astype(str).eq("H32")]
    if not h32["num_graph_edges"].eq(43).all():
        raise RuntimeError("Stale H32 detected in Boston summary: expected H32 graph edges = 43.")
    if not (h32["reference_objective_value"] > 100).all():
        raise RuntimeError("Stale H32 detected in Boston summary: expected reference objective > 100.")

    return df.sort_values(["dataset", "seed"])


def aggregate_boston(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    agg = df.groupby("dataset", observed=True).agg(
        nodes=("num_nodes", "first"),
        edges=("num_graph_edges", "first"),
        runs=("seed", "count"),
        reference=("reference_objective_value", "first"),

        cost_ratio_mean=("cost_ratio", "mean"),
        cost_ratio_std=("cost_ratio", "std"),

        attack_recall_mean=("attack_recall", "mean"),
        attack_recall_std=("attack_recall", "std"),

        benign_preservation_mean=("benign_preservation", "mean"),
        benign_preservation_std=("benign_preservation", "std"),

        balanced_security_mean=("balanced_security_score", "mean"),
        balanced_security_std=("balanced_security_score", "std"),

        beats_random_best_count=("beats_random_best", "sum"),

        time_per_eval_mean=("wall_clock_time_per_eval_s", "mean"),
        time_per_eval_std=("wall_clock_time_per_eval_s", "std"),
    ).reset_index()

    agg["dataset"] = pd.Categorical(agg["dataset"], categories=cfg["dataset_order"], ordered=True)
    agg = agg.sort_values("dataset")
    agg["beats_random_best"] = agg["beats_random_best_count"].astype(int).astype(str) + "/" + agg["runs"].astype(int).astype(str)
    return agg


def build_tables(outdir: Path, cfg: dict, df: pd.DataFrame, agg: pd.DataFrame):
    tdir = outdir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    # Table I: dataset summary.
    attack_counts = {
        "H16": (12, 4),
        "H32": (20, 12),
        "H66": (43, 23),
        "H110": (90, 20),
    }

    table1 = pd.DataFrame({
        "Dataset": agg["dataset"].astype(str),
        "Event nodes / qubits": agg["nodes"].astype(int),
        "Attack events": [attack_counts[str(d)][0] for d in agg["dataset"]],
        "Benign events": [attack_counts[str(d)][1] for d in agg["dataset"]],
        "Graph edges": agg["edges"].astype(int),
        "Class-defined reference objective": agg["reference"].map(lambda x: f"{x:.3f}"),
    })
    table1.to_csv(tdir / "table1_dataset_summary.csv", index=False)
    save_tex(table1, tdir / "table1_dataset_summary.tex", "lrrrrr")

    # Table II: Boston QAOA scaling.
    table2 = pd.DataFrame({
        "Dataset": agg["dataset"].astype(str),
        "Nodes": agg["nodes"].astype(int),
        "Edges": agg["edges"].astype(int),
        "Runs": agg["runs"].astype(int),
        "Cost ratio": [fmt_pm(m, s) for m, s in zip(agg["cost_ratio_mean"], agg["cost_ratio_std"])],
        "Attack recall": [fmt_pm(m, s) for m, s in zip(agg["attack_recall_mean"], agg["attack_recall_std"])],
        "Benign preservation": [fmt_pm(m, s) for m, s in zip(agg["benign_preservation_mean"], agg["benign_preservation_std"])],
        "Balanced security": [fmt_pm(m, s) for m, s in zip(agg["balanced_security_mean"], agg["balanced_security_std"])],
        "Beats random best": agg["beats_random_best"],
        "Time/eval (s)": [fmt_pm(m, s, digits=1) for m, s in zip(agg["time_per_eval_mean"], agg["time_per_eval_std"])],
    })
    table2.to_csv(tdir / "table2_boston_qaoa_scaling.csv", index=False)
    save_tex(table2, tdir / "table2_boston_qaoa_scaling.tex", "lrrrllllll")

    # Table III: QAOA vs classical.
    baseline_files = {
        "H16": outdir / "baselines" / "H16_temporal_classical.json",
        "H32": outdir / "baselines" / "H32_temporal_classical.json",
        "H66": outdir / "baselines" / "H66_temporal_classical.json",
        "H110": outdir / "baselines" / "H110_temporal_classical.json",
    }

    baseline_rows = []
    for ds, path in baseline_files.items():
        records = load_json(path)
        ref = float(agg.loc[agg["dataset"].astype(str).eq(ds), "reference"].iloc[0])
        for r in records:
            baseline_rows.append({
                "dataset": ds,
                "method": r["method"],
                "objective": r["objective_value"],
                "cost_ratio": r["objective_value"] / ref,
                "balanced_security": r["balanced_security_score"],
            })

    baselines = pd.DataFrame(baseline_rows)
    h32_base = baselines[baselines["dataset"].eq("H32")]
    if h32_base["objective"].max() < 100:
        raise RuntimeError("Stale H32 baseline detected: expected timestamped H32 objective around 145.")

    comp_rows = []
    for ds in cfg["dataset_order"]:
        q = agg[agg["dataset"].astype(str).eq(ds)].iloc[0]
        b = baselines[baselines["dataset"].eq(ds)]

        def get(method, col):
            return b.loc[b["method"].eq(method), col].iloc[0]

        comp_rows.append({
            "Dataset": ds,
            "Nodes": int(q["nodes"]),
            "Random best cost ratio": get("best_of_random", "cost_ratio"),
            "Random best balanced security": get("best_of_random", "balanced_security"),
            "Greedy cost ratio": get("greedy_local_search", "cost_ratio"),
            "Greedy balanced security": get("greedy_local_search", "balanced_security"),
            "SA cost ratio": get("simulated_annealing", "cost_ratio"),
            "SA balanced security": get("simulated_annealing", "balanced_security"),
            "QAOA mean cost ratio": q["cost_ratio_mean"],
            "QAOA std cost ratio": q["cost_ratio_std"],
            "QAOA mean balanced security": q["balanced_security_mean"],
            "QAOA std balanced security": q["balanced_security_std"],
            "QAOA beats random best": q["beats_random_best"],
        })

    comp = pd.DataFrame(comp_rows)
    comp_raw = comp.copy()
    comp_raw.to_csv(tdir / "table3_qaoa_vs_classical_raw.csv", index=False)

    table3 = pd.DataFrame({
        "Dataset": comp["Dataset"],
        "Nodes": comp["Nodes"],
        "Random best cost ratio": comp["Random best cost ratio"].map(lambda x: f"{x:.3f}"),
        "Random best balanced security": comp["Random best balanced security"].map(lambda x: f"{x:.3f}"),
        "Greedy cost ratio": comp["Greedy cost ratio"].map(lambda x: f"{x:.3f}"),
        "Greedy balanced security": comp["Greedy balanced security"].map(lambda x: f"{x:.3f}"),
        "SA cost ratio": comp["SA cost ratio"].map(lambda x: f"{x:.3f}"),
        "SA balanced security": comp["SA balanced security"].map(lambda x: f"{x:.3f}"),
        "QAOA mean cost ratio": [fmt_pm(m, s) for m, s in zip(comp["QAOA mean cost ratio"], comp["QAOA std cost ratio"])],
        "QAOA mean balanced security": [fmt_pm(m, s) for m, s in zip(comp["QAOA mean balanced security"], comp["QAOA std balanced security"])],
        "QAOA beats random best": comp["QAOA beats random best"],
    })
    table3.to_csv(tdir / "table3_qaoa_vs_classical.csv", index=False)
    save_tex(table3, tdir / "table3_qaoa_vs_classical.tex", "lrlllllllll")

    # Table IV: H110 architecture aggregate.
    arch = pd.DataFrame(load_json(outdir / "summaries" / "H110_architecture_aggregates.json"))
    arch["beats_random_best"] = arch["beats_random_best_count"].astype(int).astype(str) + "/" + arch["runs"].astype(int).astype(str)
    table4 = pd.DataFrame({
        "Backend": arch["backend_name"],
        "Runs": arch["runs"].astype(int),
        "Mean cost ratio": arch["mean_cost_ratio"].map(lambda x: f"{x:.3f}"),
        "Std cost ratio": arch["std_cost_ratio"].map(lambda x: f"{x:.3f}"),
        "Mean attack recall": arch["mean_attack_recall"].map(lambda x: f"{x:.3f}"),
        "Mean benign preservation": arch["mean_benign_preservation"].map(lambda x: f"{x:.3f}"),
        "Mean balanced security": arch["mean_balanced_security_score"].map(lambda x: f"{x:.3f}"),
        "Beats random best": arch["beats_random_best"],
        "Mean time/eval (s)": arch["mean_wall_clock_time_per_eval_s"].map(lambda x: f"{x:.1f}"),
    })
    table4.to_csv(tdir / "table4_h110_architecture.csv", index=False)
    save_tex(table4, tdir / "table4_h110_architecture.tex", "lrlllllll")

    # Table V: Boston routing metrics.
    route_rows = []
    for ds in cfg["dataset_order"]:
        path = outdir / "routing" / f"{ds}_routing_metrics_boston.json"
        records = load_json(path)
        records = records if isinstance(records, list) else [records]
        r = [x for x in records if x["backend_name"] == "ibm_boston"][0]
        route_rows.append({
            "Dataset": ds,
            "Qubits": r["logical_qubits"],
            "Logical edges": r["logical_edges"],
            "Depth": r["transpiled_depth"],
            "2q count": r["transpiled_two_qubit_count"],
            "Extra 2q": r["extra_two_qubit_over_logical_interactions"],
            "Estimated SWAP equivalents": r["estimated_swap_equivalents"],
            "2q/logical edge": r["two_qubit_over_logical_interaction_ratio"],
        })

    route_boston = pd.DataFrame(route_rows)
    if int(route_boston.loc[route_boston["Dataset"].eq("H32"), "Logical edges"].iloc[0]) != 43:
        raise RuntimeError("Stale H32 routing metrics detected: expected H32 logical edges = 43.")

    table5 = route_boston.copy()
    table5["Estimated SWAP equivalents"] = table5["Estimated SWAP equivalents"].map(lambda x: f"{x:.1f}")
    table5["2q/logical edge"] = table5["2q/logical edge"].map(lambda x: f"{x:.3f}")
    table5.to_csv(tdir / "table5_boston_routing_metrics.csv", index=False)
    save_tex(table5, tdir / "table5_boston_routing_metrics.tex", "lrrrrrll")

    # Table VI: H110 routing metrics by backend.
    premium = load_json(outdir / "routing" / "H110_routing_metrics_premium.json")
    rens = load_json(outdir / "routing" / "H110_routing_metrics_rensselaer.json")
    recs = []
    for item in premium + rens:
        recs.append(item)

    order = ["ibm_miami", "ibm_boston", "ibm_rensselaer"]
    recs = sorted(recs, key=lambda r: order.index(r["backend_name"]))
    table6 = pd.DataFrame({
        "Backend": [r["backend_name"] for r in recs],
        "Physical qubits": [r["backend_num_qubits"] for r in recs],
        "Coupling edges": [r["backend_coupling_edges"] for r in recs],
        "Depth": [r["transpiled_depth"] for r in recs],
        "2q count": [r["transpiled_two_qubit_count"] for r in recs],
        "Estimated SWAP equivalents": [f"{r['estimated_swap_equivalents']:.1f}" for r in recs],
        "2q/logical edge": [f"{r['two_qubit_over_logical_interaction_ratio']:.3f}" for r in recs],
    })
    table6.to_csv(tdir / "table6_h110_routing_metrics.csv", index=False)
    save_tex(table6, tdir / "table6_h110_routing_metrics.tex", "lrrrrll")

    return comp_raw, arch, route_boston, pd.DataFrame(recs)


def fig2_cost_scaling(outdir: Path, cfg: dict, agg: pd.DataFrame):
    c = cfg["colors"]
    l = cfg["labels"]
    t = cfg["titles"]
    f = cfg["figure"]
    fig, ax = plt.subplots(figsize=(f["single_width"], f["single_height"]))

    ax.errorbar(
        agg["nodes"], agg["cost_ratio_mean"], yerr=agg["cost_ratio_std"],
        marker="o", capsize=3, linewidth=1.4, color=c["cost_ratio"]
    )
    ax.set_title(t["fig2"])
    ax.set_xlabel(l["nodes"])
    ax.set_ylabel(l["cost_ratio"])
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=f["grid_alpha"])
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "fig2_boston_cost_scaling.png")
    plt.close(fig)


def fig3_security_scaling(outdir: Path, cfg: dict, agg: pd.DataFrame):
    c = cfg["colors"]
    l = cfg["labels"]
    t = cfg["titles"]
    f = cfg["figure"]
    fig, ax = plt.subplots(figsize=(f["single_width"], f["single_height"]))

    ax.errorbar(
        agg["nodes"], agg["balanced_security_mean"], yerr=agg["balanced_security_std"],
        marker="o", capsize=3, linewidth=1.4, color=c["balanced_security"]
    )
    ax.set_title(t["fig3"])
    ax.set_xlabel(l["nodes"])
    ax.set_ylabel(l["balanced_security"])
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=f["grid_alpha"])
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "fig3_boston_balanced_security_scaling.png")
    plt.close(fig)


def fig4_classical(outdir: Path, cfg: dict, comp: pd.DataFrame):
    c = cfg["colors"]
    t = cfg["titles"]
    f = cfg["figure"]
    x = np.arange(len(comp))
    w = 0.18

    fig, ax = plt.subplots(figsize=(cfg["figure"]["wide_width"], cfg["figure"]["wide_height"]))

    ax.bar(x - 1.5*w, comp["Random best cost ratio"], width=w, color=c["random"], label="best of random")
    ax.bar(x - 0.5*w, comp["Greedy cost ratio"], width=w, color=c["greedy"], label="greedy")
    ax.bar(x + 0.5*w, comp["SA cost ratio"], width=w, color=c["sa"], label="simulated annealing")
    ax.bar(
        x + 1.5*w,
        comp["QAOA mean cost ratio"],
        yerr=comp["QAOA std cost ratio"],
        width=w,
        capsize=3,
        color=c["qaoa"],
        label="QAOA hardware"
    )

    ax.axhline(1.0, linestyle="--", linewidth=1.0, color="black", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(comp["Dataset"])
    ax.set_ylabel("cost ratio")
    ax.set_title(t["fig4"])
    ax.set_ylim(0, 1.12)
    ax.legend(ncols=2)
    ax.grid(True, axis="y", alpha=f["grid_alpha"])
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "fig4_qaoa_vs_classical_cost_ratio.png")
    plt.close(fig)


def fig5_arch_quality_old(outdir: Path, cfg: dict, arch: pd.DataFrame):
    c = cfg["colors"]
    t = cfg["titles"]
    f = cfg["figure"]

    order = cfg["architecture_backends"]
    arch = arch.set_index("backend_name").loc[order].reset_index()
    x = np.arange(len(arch))
    w = 0.22

    fig, ax = plt.subplots(figsize=(cfg["figure"]["wide_width"], cfg["figure"]["wide_height"]))

    ax.bar(x - 1.5*w, arch["mean_cost_ratio"], width=w, color=c["cost_ratio"], label="cost ratio")
    ax.bar(x - 0.5*w, arch["mean_attack_recall"], width=w, color=c["attack_recall"], label="attack recall")
    ax.bar(x + 0.5*w, arch["mean_benign_preservation"], width=w, color=c["benign_preservation"], label="benign preservation")
    ax.bar(x + 1.5*w, arch["mean_balanced_security_score"], width=w, color=c["balanced_security"], label="balanced security")

    ax.set_xticks(x)
    ax.set_xticklabels(arch["backend_name"], rotation=15, ha="right")
    ax.set_ylim(0.45, 0.78)
    ax.set_ylabel("score")
    ax.set_title(t["fig5"])
    ax.legend(ncols=2)
    ax.grid(True, axis="y", alpha=f["grid_alpha"])
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "fig5_h110_architecture_quality.png")
    plt.close(fig)

def fig5_arch_quality(outdir: Path, cfg: dict, arch: pd.DataFrame):
    c = cfg["colors"]
    t = cfg["titles"]
    f = cfg["figure"]

    order = cfg["architecture_backends"]
    arch = arch.set_index("backend_name").loc[order].reset_index()

    x = np.arange(len(arch))
    w = 0.20

    fig, ax = plt.subplots(
        figsize=(cfg["figure"]["wide_width"], cfg["figure"]["wide_height"])
    )

    err_kw = {
        "ecolor": "black",
        "elinewidth": 0.8,
        "capsize": 3,
        "capthick": 0.8,
    }

    ax.bar(
        x - 1.5 * w,
        arch["mean_cost_ratio"],
        yerr=arch["std_cost_ratio"],
        width=w,
        color=c["cost_ratio"],
        label="cost ratio",
        error_kw=err_kw,
    )

    ax.bar(
        x - 0.5 * w,
        arch["mean_attack_recall"],
        yerr=arch["std_attack_recall"],
        width=w,
        color=c["attack_recall"],
        label="attack recall",
        error_kw=err_kw,
    )

    ax.bar(
        x + 0.5 * w,
        arch["mean_benign_preservation"],
        yerr=arch["std_benign_preservation"],
        width=w,
        color=c["benign_preservation"],
        label="benign preservation",
        error_kw=err_kw,
    )

    ax.bar(
        x + 1.5 * w,
        arch["mean_balanced_security_score"],
        yerr=arch["std_balanced_security_score"],
        width=w,
        color=c["balanced_security"],
        label="balanced security",
        error_kw=err_kw,
    )

    # Include room for error bars, especially Miami benign preservation.
    ax.set_ylim(0.30, 1.02)

    ax.set_xticks(x)
    ax.set_xticklabels(arch["backend_name"], rotation=15, ha="right")
    ax.set_ylabel("score")
    ax.set_title(t["fig5"])
    ax.legend(ncols=2)
    ax.grid(True, axis="y", alpha=f["grid_alpha"])

    fig.tight_layout()
    fig.savefig(outdir / "figures" / "fig5_h110_architecture_quality.png")
    plt.close(fig)
    
    
def fig6_arch_timing(outdir: Path, cfg: dict, arch: pd.DataFrame):
    c = cfg["colors"]
    t = cfg["titles"]
    f = cfg["figure"]

    order = cfg["architecture_backends"]
    arch = arch.set_index("backend_name").loc[order].reset_index()

    fig, ax = plt.subplots(figsize=(cfg["figure"]["single_width"], cfg["figure"]["single_height"]))

    ax.bar(arch["backend_name"], arch["mean_wall_clock_time_per_eval_s"], color=c["time"] if "time" in c else c["cost_ratio"])
    ax.set_title(t["fig6"])
    ax.set_ylabel("time/eval (s)")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, axis="y", alpha=f["grid_alpha"])
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "fig6_h110_architecture_timing.png")
    plt.close(fig)


def fig7_boston_routing(outdir: Path, cfg: dict, route: pd.DataFrame):
    c = cfg["colors"]
    t = cfg["titles"]
    f = cfg["figure"]

    fig, ax1 = plt.subplots(figsize=(cfg["figure"]["single_width"], cfg["figure"]["single_height"]))

    ax1.plot(route["Qubits"], route["Depth"], marker="o", color=c["depth"], label="depth")
    ax1.plot(route["Qubits"], route["2q count"], marker="s", color=c["two_qubit"], label="2q count")
    ax1.set_xlabel("event nodes / qubits")
    ax1.set_ylabel("count")
    ax1.set_title(t["fig7"])
    ax1.grid(True, alpha=f["grid_alpha"])

    ax2 = ax1.twinx()
    ax2.plot(route["Qubits"], route["2q/logical edge"], marker="^", linestyle="--", color=c["ratio"], label="2q/logical edge")
    ax2.set_ylabel("2q/logical edge")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    fig.savefig(outdir / "figures" / "fig7_boston_routing_overhead_scaling.png")
    plt.close(fig)


def fig8_h110_routing(outdir: Path, cfg: dict, route_arch: pd.DataFrame):
    c = cfg["colors"]
    t = cfg["titles"]
    f = cfg["figure"]

    order = cfg["architecture_backends"]
    route_arch = route_arch.set_index("backend_name").loc[order].reset_index()

    x = np.arange(len(route_arch))
    w = 0.28
    fig, ax = plt.subplots(figsize=(cfg["figure"]["single_width"], cfg["figure"]["single_height"]))

    ax.bar(x - w/2, route_arch["transpiled_depth"], width=w, color=c["depth"], label="depth")
    ax.bar(x + w/2, route_arch["transpiled_two_qubit_count"], width=w, color=c["two_qubit"], label="2q count")

    ax.set_xticks(x)
    ax.set_xticklabels(route_arch["backend_name"], rotation=20, ha="right")
    ax.set_ylabel("count")
    ax.set_title(t["fig8"])
    ax.grid(True, axis="y", alpha=f["grid_alpha"])
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "fig8_h110_routing_overhead_comparison.png")
    plt.close(fig)


def fig9_objective_security(outdir: Path, cfg: dict, df: pd.DataFrame):
    c = cfg["colors"]
    t = cfg["titles"]
    f = cfg["figure"]

    fig, ax = plt.subplots(figsize=(cfg["figure"]["single_width"], cfg["figure"]["single_height"]))

    for ds in cfg["dataset_order"]:
        sub = df[df["dataset"].astype(str).eq(ds)]
        ax.scatter(
            sub["cost_ratio"],
            sub["balanced_security_score"],
            label=ds,
            color=c[ds],
            s=22,
            alpha=0.9,
        )

    ax.set_xlabel("cost ratio")
    ax.set_ylabel("balanced security")
    ax.set_title(t["fig9"])
    ax.set_xlim(0.60, 1.00)
    ax.set_ylim(0.40, 1.00)
    ax.legend(ncols=2)
    ax.grid(True, alpha=f["grid_alpha"])
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "fig9_objective_vs_security.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="paper_build_config.json")
    args = parser.parse_args()

    cfg = load_json(args.config)
    outdir = Path(cfg["output_dir"])
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)

    apply_style(cfg)

    df = load_boston_summary(outdir, cfg)
    agg = aggregate_boston(df, cfg)
    comp, arch, route_boston, route_arch = build_tables(outdir, cfg, df, agg)

    fig2_cost_scaling(outdir, cfg, agg)
    fig3_security_scaling(outdir, cfg, agg)
    fig4_classical(outdir, cfg, comp)
    fig5_arch_quality(outdir, cfg, arch)
    fig6_arch_timing(outdir, cfg, arch)
    fig7_boston_routing(outdir, cfg, route_boston)
    fig8_h110_routing(outdir, cfg, route_arch)
    fig9_objective_security(outdir, cfg, df)

    print(f"Wrote paper tables to {outdir / 'tables'}")
    print(f"Wrote paper figures to {outdir / 'figures'}")

    print("\nKey sanity values:")
    print(agg[["dataset", "nodes", "edges", "cost_ratio_mean", "balanced_security_mean", "beats_random_best", "time_per_eval_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
