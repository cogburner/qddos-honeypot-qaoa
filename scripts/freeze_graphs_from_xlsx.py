#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


def excel_col_to_index(value: Any) -> int | None:
    """Return zero-indexed column index from 1-indexed int or Excel letter."""
    if value is None:
        return None
    if isinstance(value, int):
        return value - 1
    s = str(value).strip()
    if not s:
        return None
    if s.isdigit():
        return int(s) - 1
    s = s.upper()
    acc = 0
    for ch in s:
        if not ("A" <= ch <= "Z"):
            raise ValueError(f"Invalid Excel column specifier: {value!r}")
        acc = acc * 26 + (ord(ch) - ord("A") + 1)
    return acc - 1


def get_cell(row: tuple[Any, ...], col_spec: Any) -> Any:
    idx = excel_col_to_index(col_spec)
    if idx is None or idx < 0 or idx >= len(row):
        return None
    return row[idx]


def normalize_label(value: Any) -> str:
    """
    Convert workbook label to attack/benign.

    Blank labels are treated as benign because several honeypot workbooks mark
    attack rows explicitly and leave normal/benign rows blank.
    """
    if value is None:
        return "benign"

    s = str(value).strip().lower()
    if not s:
        return "benign"

    attack_tokens = ["attack", "malicious", "bot", "ddos", "dos", "bad"]
    benign_tokens = ["normal", "benign", "regular", "legitimate", "not attack", "not_attack"]

    if any(tok in s for tok in attack_tokens):
        return "attack"
    if any(tok in s for tok in benign_tokens):
        return "benign"

    # Conservative default for unlabeled/non-attack strings.
    return "benign"


def parse_time(value: Any, fallback: float) -> float:
    if value is None:
        return fallback

    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        if isinstance(value, dt.datetime):
            return float(value.timestamp())
        if isinstance(value, dt.date):
            return float(dt.datetime.combine(value, dt.time()).timestamp())
        if isinstance(value, dt.time):
            return (
                value.hour * 3600.0
                + value.minute * 60.0
                + value.second
                + value.microsecond / 1e6
            )

    s = str(value).strip()
    if not s:
        return fallback

    # Try plain float string.
    try:
        return float(s)
    except ValueError:
        pass

    # Try ISO datetime.
    try:
        return float(dt.datetime.fromisoformat(s).timestamp())
    except ValueError:
        pass

    # Try extracting first number from a messy string.
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if m:
        return float(m.group(0))

    return fallback


def pseudonymizer(prefix: str):
    mapping: dict[str, str] = {}

    def f(value: Any) -> str | None:
        if value is None:
            return None
        s = str(value).strip()
        if not s:
            return None
        if s not in mapping:
            mapping[s] = f"{prefix}_{len(mapping) + 1:03d}"
        return mapping[s]

    return f


def row_looks_like_event(row: tuple[Any, ...], cfg: dict[str, Any]) -> bool:
    index_val = get_cell(row, cfg.get("index_col"))
    source_val = get_cell(row, cfg.get("source_col"))
    label_val = get_cell(row, cfg.get("label_col"))
    time_val = get_cell(row, cfg.get("time_col"))

    # Any of these being present is enough to consider it a possible event row.
    vals = [index_val, source_val, label_val, time_val]
    return any(v is not None and str(v).strip() != "" for v in vals)


def parse_events_from_xlsx(cfg: dict[str, Any], defaults: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    path = Path(cfg["xlsx"])
    if not path.exists():
        raise FileNotFoundError(f"Workbook not found: {path}")

    wb = load_workbook(path, data_only=True, read_only=True)
    sheet_name = cfg.get("sheet") or wb.sheetnames[0]
    ws = wb[sheet_name]

    limit_events = int(cfg["limit_events"])
    parse_limit_events = int(cfg.get("parse_limit_events", limit_events))

    pseudonymize_sources = bool(
        cfg.get("pseudonymize_sources", defaults.get("pseudonymize_sources", True))
    )
    pseudo_source = pseudonymizer("source")

    events: list[dict[str, Any]] = []
    notes: list[str] = []

    time_col = cfg.get("time_col")
    if time_col is None:
        notes.append("No time column configured; event order was used as pseudo-time.")

    label_mode = cfg.get("label_mode", "column")

    def label_for_event(
        event_index: int,
        row: tuple[Any, ...],
        section_label: str | None = None,
    ) -> str:
        if section_label is not None:
            return normalize_label(section_label)

        if label_mode == "attack_then_benign":
            attack_count = int(cfg["attack_count"])
            return "attack" if event_index < attack_count else "benign"

        if label_mode == "benign_then_attack":
            benign_count = int(cfg["benign_count"])
            return "benign" if event_index < benign_count else "attack"

        raw_label = get_cell(row, cfg.get("label_col"))
        return normalize_label(raw_label)

    def add_event_from_row(row: tuple[Any, ...], section_label: str | None = None) -> bool:
        if len(events) >= parse_limit_events:
            return False

        if not row_looks_like_event(row, cfg):
            return False

        event_index = len(events)
        raw_time = get_cell(row, time_col)
        time_value = parse_time(raw_time, fallback=float(event_index))

        raw_source = get_cell(row, cfg.get("source_col"))
        source_id = (
            pseudo_source(raw_source)
            if pseudonymize_sources
            else (None if raw_source is None else str(raw_source))
        )

        label = label_for_event(event_index, row, section_label=section_label)

        event = {
            "event_id": event_index,
            "time": time_value,
            "label": label,
        }

        if source_id is not None:
            event["source_id"] = source_id

        events.append(event)
        return True

    # Case 1: section-labeled workbooks with fixed event counts per section.
    # Used for H110: first 90 attack rows and first 20 normal rows.
    if cfg.get("event_sections"):
        for section in cfg["event_sections"]:
            section_label = section["label"]
            start_row = int(section["start_row"])
            end_row = int(section.get("end_row", ws.max_row))
            max_events = int(section["max_events"])

            count = 0
            for row in ws.iter_rows(min_row=start_row, max_row=end_row, values_only=True):
                if count >= max_events:
                    break

                if add_event_from_row(row, section_label=section_label):
                    count += 1

            if count != max_events:
                raise RuntimeError(
                    f"{cfg['name']}: section {section_label!r} parsed {count} events, "
                    f"expected {max_events}. Check start_row/end_row/time_col/source_col."
                )

        notes.append("Parsed events from explicit labeled Excel sections.")

    # Case 2: explicit row ranges, with one label per section.
    # Used for H16: rows 9--20 are attack, rows 24--27 are benign.
    elif cfg.get("event_row_ranges"):
        row_ranges = cfg["event_row_ranges"]
        section_labels = cfg.get("section_labels", [None] * len(row_ranges))

        if len(section_labels) != len(row_ranges):
            raise RuntimeError(
                f"{cfg['name']}: section_labels must have the same length as event_row_ranges."
            )

        for (start_row, end_row), section_label in zip(row_ranges, section_labels):
            for row in ws.iter_rows(min_row=int(start_row), max_row=int(end_row), values_only=True):
                add_event_from_row(row, section_label=section_label)

        notes.append("Parsed events from explicit Excel row ranges.")

    # Case 3: row-labeled or blank-normal table.
    # Used for H32/H66.
    else:
        data_start_row = int(cfg.get("data_start_row", 1))

        for row in ws.iter_rows(min_row=data_start_row, values_only=True):
            if len(events) >= parse_limit_events:
                break

            if not row_looks_like_event(row, cfg):
                continue

            add_event_from_row(row)

    # Optional: parse more rows, then drop specific parsed indices to reproduce
    # a frozen benchmark subset.
    drop_event_indices = set(int(i) for i in cfg.get("drop_event_indices", []))
    if drop_event_indices:
        old_events = events
        events = []
        for old_idx, event in enumerate(old_events):
            if old_idx in drop_event_indices:
                continue

            e = dict(event)
            e["event_id"] = len(events)
            events.append(e)

        notes.append(
            "Dropped parsed event indices "
            + ",".join(str(i) for i in sorted(drop_event_indices))
            + " to reproduce the frozen benchmark subset."
        )

    if len(events) != limit_events:
        raise RuntimeError(
            f"{cfg['name']}: parsed {len(events)} events, expected limit_events={limit_events}."
        )

    num_attack = sum(1 for e in events if e["label"] == "attack")
    num_benign = sum(1 for e in events if e["label"] == "benign")

    if num_attack == 0 or num_benign == 0:
        print(f"{cfg['name']}: parsed events but only one class was found.")
        print(f"  attack={num_attack}, benign={num_benign}")
        print("  First parsed events:")
        for e in events[:20]:
            print("   ", e)
        raise RuntimeError(
            f"{cfg['name']}: temporal_bipartite graph requires both attack and benign events. "
            "Check label_col, data_start_row, event_row_ranges, event_sections, or section_labels."
        )

    if time_col is not None:
        notes.append("Parsed event times from configured time column.")

    return events, notes

def build_temporal_bipartite_graph(
    events: list[dict[str, Any]],
    *,
    k_nearest: int,
    time_scale: float,
    separation_weight: float,
) -> tuple[list[list[float]], float]:
    """
    For each event, connect it to k nearest events of the opposite class,
    then symmetrize edges. Weight = Wsep * exp(-|dt| / tau).
    """
    edges: dict[tuple[int, int], float] = {}

    for i, event_i in enumerate(events):
        label_i = event_i["label"]
        time_i = float(event_i["time"])

        candidates = []
        for j, event_j in enumerate(events):
            if i == j:
                continue
            if event_j["label"] == label_i:
                continue
            dt_abs = abs(time_i - float(event_j["time"]))
            candidates.append((dt_abs, j))

        candidates.sort(key=lambda x: (x[0], x[1]))

        for dt_abs, j in candidates[:k_nearest]:
            u, v = sorted((i, j))
            weight = separation_weight * math.exp(-dt_abs / time_scale)
            edges[(u, v)] = weight

    edge_list = [[int(u), int(v), float(w)] for (u, v), w in sorted(edges.items())]
    reference = float(sum(w for _, _, w in edge_list))
    return edge_list, reference


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")


def check_expected(name: str, graph_payload: dict[str, Any], expected: dict[str, Any] | None) -> None:
    if not expected:
        return

    nodes = graph_payload["graph"]["num_nodes"]
    edges = len(graph_payload["graph"]["edges"])
    ref = graph_payload["graph"]["metadata"]["reference_objective_value"]

    if "nodes" in expected and nodes != int(expected["nodes"]):
        raise RuntimeError(f"{name}: nodes={nodes}, expected {expected['nodes']}")

    if "edges" in expected and edges != int(expected["edges"]):
        raise RuntimeError(f"{name}: edges={edges}, expected {expected['edges']}")

    if "reference_objective_value" in expected:
        expected_ref = float(expected["reference_objective_value"])
        if not math.isclose(ref, expected_ref, rel_tol=1e-9, abs_tol=1e-6):
            raise RuntimeError(f"{name}: reference={ref}, expected {expected_ref}")


def freeze_dataset(cfg: dict[str, Any], defaults: dict[str, Any], out_events: Path, out_graphs: Path) -> None:
    name = cfg["name"]
    graph_model = cfg.get("graph_model", defaults.get("graph_model", "temporal_bipartite"))

    if graph_model != "temporal_bipartite":
        raise ValueError(f"Only temporal_bipartite is supported by this release script; got {graph_model!r}")

    k_nearest = int(cfg.get("k_nearest", defaults.get("k_nearest", 2)))
    time_scale = float(cfg.get("time_scale", defaults.get("time_scale", 2.0)))
    separation_weight = float(cfg.get("separation_weight", defaults.get("separation_weight", 5.0)))

    events, notes = parse_events_from_xlsx(cfg, defaults)

    num_attack = sum(1 for e in events if e["label"] == "attack")
    num_benign = sum(1 for e in events if e["label"] == "benign")

    edge_list, reference = build_temporal_bipartite_graph(
        events,
        k_nearest=k_nearest,
        time_scale=time_scale,
        separation_weight=separation_weight,
    )

    event_payload = {
        "dataset": name,
        "source_workbook": Path(cfg["xlsx"]).name,
        "sheet": cfg.get("sheet"),
        "num_events": len(events),
        "num_attack_events": num_attack,
        "num_benign_events": num_benign,
        "notes": notes,
        "events": events,
    }

    graph_payload = {
        "honeypot_dataset": {
            "name": name,
            "source_path": Path(cfg["xlsx"]).name,
            "sheet_name": cfg.get("sheet"),
            "num_events": len(events),
            "num_attack_events": num_attack,
            "num_normal_events": num_benign,
            "notes": notes,
        },
        "graph": {
            "num_nodes": len(events),
            "edges": edge_list,
            "metadata": {
                "graph_model": graph_model,
                "num_attack_events": num_attack,
                "num_normal_events": num_benign,
                "k_nearest": k_nearest,
                "time_scale": time_scale,
                "separation_weight": separation_weight,
                "reference_objective_value": reference,
                "known_global_optimum_for_graph_model": True,
                "edge_rule": "For each event, connect to k nearest opposite-label events; symmetrize; weight=Wsep*exp(-abs(dt)/tau)."
            },
        },
    }

    check_expected(name, graph_payload, cfg.get("expected"))

    event_path = out_events / f"{name}_events_sanitized.json"
    graph_path = out_graphs / f"{name}_temporal_bipartite_k{k_nearest}_graph.json"

    write_json(event_path, event_payload)
    write_json(graph_path, graph_payload)

    print(
        f"{name}: events={len(events)}, attack={num_attack}, benign={num_benign}, "
        f"edges={len(edge_list)}, reference={reference:.12f}"
    )
    print(f"  wrote {event_path}")
    print(f"  wrote {graph_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate sanitized event JSONs and frozen temporal-bipartite graph JSONs from local Excel workbooks."
    )
    parser.add_argument("--config", default="data/freeze_graphs_config.example.json")
    parser.add_argument("--out-events", default="data/sanitized_events")
    parser.add_argument("--out-graphs", default="data/benchmark_graphs")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = json.loads(config_path.read_text())

    defaults = config.get("defaults", {})
    datasets = config.get("datasets", [])

    if not datasets:
        raise RuntimeError(f"No datasets configured in {config_path}")

    out_events = Path(args.out_events)
    out_graphs = Path(args.out_graphs)

    for cfg in datasets:
        freeze_dataset(cfg, defaults, out_events, out_graphs)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
