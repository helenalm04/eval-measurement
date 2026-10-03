"""Build the files in data/ from the raw output of my Catalan harness.

The harness code isn't public yet, so this script is here to show how the data was
made rather than for anyone else to run. It reads the harness's JSON results and writes:

- catalan.csv: one row per (system, item) with every scorer value, the harness score
  and my 1-5 rating where I gave one
- items.jsonl: the benchmark questions
- responses.jsonl: what each model actually wrote, plus my notes where I wrote some

I recompute the harness score here instead of trusting a stored number, so the CSV
only depends on the raw scorer values and the weights below. Then I check it against
the figures I reported at the time. If they disagree the script stops.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

# Results on the 165-item set. results-v3-salamandra/ has older copies of two runs,
# scored before I fixed three scorers, so I skip it.
RESULT_DIRS = ("results-v3", "results-v3-05b")
EVAL_VERSION = "catalan_eval_v3@61c6d58fe327"

# I leave out the LLM judge columns. The judge was never switched on, so they always
# abstain and carry nothing.
SCORERS = (
    "language",
    "lexical_purity",
    "lexicon",
    "agreement",
    "complete",
    "no_loop",
    "constraints",
    "contains_answer",
    "chrf",
    "json_valid",
    "non_empty",
)

# Scorer weights and the gate, copied from the harness. A scorer missing from this
# table gets weight 1.
WEIGHTS = {s: 2.0 for s in SCORERS} | {
    "language": 3.0,
    "non_empty": 0.5,
    "judge_fluency": 2.0,
    "judge_task_completion": 2.0,
    "judge_faithfulness": 2.0,
}
GATE = 0.5

# Harness mean on the 50 rated items, as I reported it when I did the ratings.
README_CHECK = {
    "base05-zeroshot": 25.1,
    "sft05-all": 40.3,
    "base-fewshot": 47.2,
    "sala-mixed": 73.2,
    "salamandra-2b": 74.9,
    "gpt-oss-120b": 89.8,
}


def harness(scores: list[dict[str, object]], *, gated: bool = True) -> float:
    """Weighted mean of the scorers that judged, capped by the worst one if it is under 0.5.

    With gated=False there is no cap, which gives the harness_ungated column.
    """
    judged = [s for s in scores if not s["abstained"]]
    # If every scorer abstained there is nothing to average, so the answer gets a
    # neutral 0.5. No scorers at all counts as 0.
    if not judged:
        return 0.5 if scores else 0.0
    total = sum(WEIGHTS.get(str(s["scorer"]), 1.0) for s in judged)
    mean = sum(float(s["value"]) * WEIGHTS.get(str(s["scorer"]), 1.0) for s in judged) / total  # type: ignore[arg-type]
    worst = min(float(s["value"]) for s in judged)  # type: ignore[arg-type]
    return min(mean, worst) if gated and worst < GATE else mean


def write_text_files(src: Path, rows: list[dict[str, object]], out_dir: Path) -> None:
    """Write the questions and the responses next to the score table."""
    keep = ("id", "bucket", "prompt", "source_text", "reference", "accept", "constraints")
    items = [
        json.loads(line)
        for line in (src / "data/eval/catalan_eval_v3.jsonl").read_text().splitlines()
        if line.strip()
    ]
    with (out_dir / "items.jsonl").open("w") as f:
        for it in items:
            f.write(json.dumps({k: it[k] for k in keep}, ensure_ascii=False) + "\n")

    # My error notes, keyed by system and then by item.
    notes = json.loads((src / "results" / "human_error_notes.json").read_text())
    wanted = {(str(r["system"]), str(r["item"])) for r in rows}
    with (out_dir / "responses.jsonl").open("w") as f:
        for d in RESULT_DIRS:
            for path in sorted((src / d).glob("*.json")):
                run = json.loads(path.read_text())
                for r in run["results"]:
                    key = (run["system"], r["item_id"])
                    if key not in wanted:
                        continue
                    note = notes.get(run["system"], {}).get(r["item_id"])
                    rec = {"system": key[0], "item": key[1], "response": r["response"]}
                    if note:
                        rec["errors"] = note["errors"]
                        rec["note"] = note["note"]
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(src: Path, out: Path) -> int:
    """Build the score table from the harness repo at src, check it, and write it to out."""
    ratings: dict[str, dict[str, float]] = json.loads(
        (src / "results" / "human_ratings.json").read_text()
    )
    v1_ids = {
        json.loads(line)["id"]
        for line in (src / "data/eval/catalan_eval_v1.jsonl").read_text().splitlines()
        if line.strip()
    }

    rows: list[dict[str, object]] = []
    for d in RESULT_DIRS:
        for path in sorted((src / d).glob("*.json")):
            run = json.loads(path.read_text())
            if run["eval_set_version"] != EVAL_VERSION:
                raise SystemExit(f"{path}: wrong eval set {run['eval_set_version']}")
            # Two runs through an API mostly failed, so their "responses" are error
            # messages and scoring them means nothing. I leave those runs out.
            failed = run["generation_params"].get("n_generation_failures", 0)
            if failed > len(run["results"]) // 10:
                print(f"skipping {run['system']}: {failed} of {len(run['results'])} failed")
                continue
            human = ratings.get(run["system"], {})
            for r in run["results"]:
                by = {s["scorer"]: s for s in r["scores"]}
                row: dict[str, object] = {
                    "system": run["system"],
                    "model_id": run["model_id"],
                    "item": r["item_id"],
                    "bucket": r["bucket"],
                    "in_v1": int(r["item_id"] in v1_ids),
                    "human": human.get(r["item_id"], ""),
                    "harness": round(harness(r["scores"]), 6),
                    "harness_ungated": round(harness(r["scores"], gated=False), 6),
                }
                # An empty cell means the scorer abstained or doesn't apply to this item.
                for s in SCORERS:
                    sc = by.get(s)
                    row[s] = "" if sc is None or sc["abstained"] else round(sc["value"], 6)
                rows.append(row)

    systems = {str(r["system"]) for r in rows}
    if len(rows) != 165 * len(systems):
        raise SystemExit(f"expected 165 items per system, got {len(rows)} rows")

    # I reported the means to one decimal place, so I round before comparing.
    for system, expected in README_CHECK.items():
        rated = [r for r in rows if r["system"] == system and r["human"] != ""]
        got = 100 * sum(float(r["harness"]) for r in rated) / len(rated)  # type: ignore[arg-type]
        if len(rated) != 50 or not math.isclose(round(got, 1), expected):
            raise SystemExit(f"{system}: {len(rated)} rated, harness {got:.2f} != {expected}")

    out.parent.mkdir(parents=True, exist_ok=True)
    write_text_files(src, rows, out.parent)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    commit = subprocess.run(
        ["git", "-C", str(src), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    print(f"{len(rows)} rows, {len(systems)} systems -> {out} (source commit {commit})")
    print("harness means on the rated items match what I reported")
    return 0


# Run it from the repo root, with the harness repo checked out next to this one.
if __name__ == "__main__":
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "../catalan-posttraining")
    raise SystemExit(main(source, Path("data/catalan.csv")))
