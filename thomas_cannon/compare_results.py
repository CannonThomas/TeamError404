"""Compare two completed runs on identical ordered questions and settings."""

import argparse
import json
from math import comb
from pathlib import Path

from runner import summarize, write_json

SETTINGS = (
    "model", "model_revision", "dataset", "dataset_revision",
    "question_ids", "max_tokens", "precision", "question_batch_size",
)


def load_run(folder):
    manifest = json.loads((folder / "run.json").read_text())
    rows = []
    for path in sorted(folder.glob("batch-*.json")):
        rows.extend(json.loads(path.read_text()))
    if not rows:
        rows = [json.loads(p.read_text()) for p in sorted(folder.glob("gsm8k-*.json"))]
    by_id = {row["question_id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(manifest["question_ids"]):
        raise ValueError(f"{folder} has missing or duplicate question checkpoints.")
    return manifest, [by_id[q] for q in manifest["question_ids"]]


def compare(first_folder, second_folder):
    first_config, first = load_run(first_folder)
    second_config, second = load_run(second_folder)
    scoring_files = [folder / "scoring.json" for folder in (first_folder, second_folder)]
    if any(path.exists() for path in scoring_files):
        if not all(path.exists() for path in scoring_files):
            raise ValueError("Rescore both conditions with the same parser.")
        versions = [json.loads(path.read_text())["runner_sha256"] for path in scoring_files]
        if versions[0] != versions[1]:
            raise ValueError("Scoring parser versions differ.")
    for setting in SETTINGS:
        if first_config[setting] != second_config[setting]:
            raise ValueError(f"Run settings differ for {setting}.")
    if any(a["expected"] != b["expected"] for a, b in zip(first, second)):
        raise ValueError("Gold answer keys differ.")
    baseline_changes = sum(a["baseline_answer"] != b["baseline_answer"]
                           for a, b in zip(first, second))
    if baseline_changes:
        raise ValueError("Baseline answers differ. Rerun both conditions in the same environment.")
    report = {
        "questions": len(first),
        "interim": summarize(first),
        "final": summarize(second),
        "interim_only_correct_ids": [a["question_id"] for a, b in zip(first, second)
                                     if a["debate_correct"] and not b["debate_correct"]],
        "final_only_correct_ids": [a["question_id"] for a, b in zip(first, second)
                                   if b["debate_correct"] and not a["debate_correct"]],
        "interim_changed_correct_baseline_to_wrong": sum(
            r["baseline_correct"] and not r["debate_correct"] for r in first),
        "final_changed_correct_baseline_to_wrong": sum(
            r["baseline_correct"] and not r["debate_correct"] for r in second),
    }
    losses = len(report["interim_only_correct_ids"])
    gains = len(report["final_only_correct_ids"])
    discordant = losses + gains
    tail = sum(comb(discordant, k) for k in range(min(losses, gains) + 1))
    report["protocol_mcnemar_exact"] = {
        "interim_only_correct": losses,
        "final_only_correct": gains,
        "two_sided_p": min(1.0, 2 * tail / 2 ** discordant),
    }
    development_ids = set(json.loads(
        Path(__file__).with_name("question_ids.json").read_text())[:25])
    for name, selected in (
        ("development", development_ids),
        ("holdout", set(first_config["question_ids"]) - development_ids),
    ):
        old = [r for r in first if r["question_id"] in selected]
        new = [r for r in second if r["question_id"] in selected]
        if old:
            report[name] = {"interim": summarize(old), "final": summarize(new)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interim", type=Path)
    parser.add_argument("final", type=Path)
    parser.add_argument("--output", type=Path, default=Path("comparison.json"))
    args = parser.parse_args()
    report = compare(args.interim, args.final)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
