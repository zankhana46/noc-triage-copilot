#!/usr/bin/env python3
"""Phase 3: a trivial, non-LLM baseline for root-node localization, run on
the exact same test-split sample as scripts/03_evaluate.py's main eval
(same seed, same --limit) so the two are directly comparable.

A skeptical reviewer's first reaction to "root-node exact match: 100%" is
"maybe the task is just easy" — this baseline answers that: it's the
simplest topology-aware rule that doesn't use the LLM, alarm correlation,
or runbook retrieval at all, so the full system's score can be read
against it rather than in isolation.

Writes: results/baseline_root_node.json

Usage: uv run --extra dev scripts/03c_baseline_eval.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from neo4j import Driver

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from noc_copilot.eval.retrieval_eval import load_bundles  # noqa: E402
from noc_copilot.graph.loader import get_driver  # noqa: E402
from noc_copilot.graph.tools import are_adjacent, depth_from_core  # noqa: E402
from noc_copilot.simulator.schema import IncidentBundle  # noqa: E402


def predict_most_upstream_alarming_node(driver: Driver, bundle: IncidentBundle) -> str:
    """Of every node that raised an alarm in this incident's window
    (including background noise — the same raw input the full pipeline
    sees), predict the one with the fewest hops from a core node. Ties
    broken by earliest alarm timestamp, then node_id, for determinism.
    No alarm correlation, no diagnostician, no retrieval, no LLM calls."""
    earliest_timestamp: dict[str, str] = {}
    for alarm in bundle.alarms:
        prior = earliest_timestamp.get(alarm.node_id)
        if prior is None or alarm.timestamp < prior:
            earliest_timestamp[alarm.node_id] = alarm.timestamp
    depths = {node_id: depth_from_core(driver, node_id) for node_id in earliest_timestamp}
    min_depth = min(depths.values())
    candidates = [node_id for node_id, d in depths.items() if d == min_depth]
    candidates.sort(key=lambda node_id: (earliest_timestamp[node_id], node_id))
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=40,
        help="match the --limit used for the main eval (default 40, as in results/eval_*.json)",
    )
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    eval_cfg = yaml.safe_load((REPO_ROOT / "configs" / "eval.yaml").read_text())
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    bundles = load_bundles(REPO_ROOT / "data" / "incidents" / "test.jsonl")
    if args.limit is not None:
        rng = random.Random(eval_cfg["seed"])
        bundles = rng.sample(bundles, k=min(args.limit, len(bundles)))
    print(f"Evaluating baseline heuristic on {len(bundles)} test-split incidents")

    driver = get_driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        os.environ.get("NEO4J_USER", "neo4j"),
        os.environ["NEO4J_PASSWORD"],
    )

    exact_matches = 0
    within_one_hop = 0
    for bundle in bundles:
        predicted = predict_most_upstream_alarming_node(driver, bundle)
        if predicted == bundle.root_cause_node:
            exact_matches += 1
        if are_adjacent(driver, predicted, bundle.root_cause_node):
            within_one_hop += 1

    driver.close()

    n = len(bundles)
    result = {
        "heuristic": "most_upstream_alarming_node",
        "description": (
            "Topology-only baseline, zero LLM calls: among every node raising an alarm "
            "in the incident window (including background noise, same raw input the "
            "full pipeline sees), predicts the one with the fewest hops from a core "
            "node. No alarm correlation, no diagnostician, no retrieval."
        ),
        "n_incidents": n,
        "root_node_exact_match": exact_matches / n,
        "root_node_within_one_hop": within_one_hop / n,
    }
    (results_dir / "baseline_root_node.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
