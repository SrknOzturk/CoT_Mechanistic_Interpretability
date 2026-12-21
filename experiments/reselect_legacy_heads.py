"""Reselect heads from old JSD/MRR heatmaps without rerunning the sweep.

The outputs contain head selections for ablation, not recomputed joint-patch
scores. They are written separately and never overwrite source results.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.legacy_head_selection import select_legacy_heads


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON array")
    result = {}
    for row in data:
        key = str(row["example_id"])
        if key in result:
            raise ValueError(f"Duplicate example ID: {key}")
        result[key] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsd", type=Path, required=True)
    parser.add_argument("--margin", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--heads-per-pos", type=int, default=3)
    parser.add_argument("--answer-trigger", default="The answer is")
    args = parser.parse_args()
    if args.heads_per_pos < 1:
        parser.error("--heads-per-pos must be positive")
    sources = {"jsd": load(args.jsd), "margin": load(args.margin)}
    if sources["jsd"].keys() != sources["margin"].keys():
        raise ValueError("JSD and MRR example IDs differ")
    outputs = {"jsd": [], "margin": []}
    for qid in sources["jsd"]:
        jsd, margin = sources["jsd"][qid], sources["margin"][qid]
        if bool(jsd.get("skipped")) != bool(margin.get("skipped")):
            raise ValueError(f"{qid}: JSD and MRR skipped status differs")
        if jsd.get("skipped"):
            continue
        maps = [[(int(x["step"]), int(x["token_id"]), x["token_str"], x["pos_tag"])
                 for x in rec["patching_results"]["token_level"]] for rec in (jsd, margin)]
        if maps[0] != maps[1]:
            raise ValueError(f"{qid}: JSD and MRR token maps differ")
        for metric in outputs:
            try:
                outputs[metric].append(select_legacy_heads(sources[metric][qid],
                                                           args.answer_trigger, metric,
                                                           args.heads_per_pos))
            except (KeyError, ValueError, IndexError, TypeError) as exc:
                raise ValueError(f"{qid} ({metric}): {exc}") from exc
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {metric: args.output_dir / f"reselected_{metric}.json" for metric in outputs}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Output already exists; choose a new output directory")
    for metric, path in paths.items():
        with path.open("x", encoding="utf-8") as f:
            json.dump(outputs[metric], f, ensure_ascii=False, indent=2, allow_nan=False)
        print(f"{metric}: {path} ({len(outputs[metric])} examples)")


if __name__ == "__main__":
    main()
