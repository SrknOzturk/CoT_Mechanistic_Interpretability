"""Replace selected CoT head activations with cross-question No-CoT means."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.tasks import get_task
from src.templates import get_template, make_nocot_prompt_from_row
from src.utils import load_model
from experiments.activation_helpers import capture_vectors, generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("murat1_best",), required=True)
    parser.add_argument("--heads", type=Path, required=True, help="Murat1 Best token-head JSON")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--task", default="svamp")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    clean = {str(row["example_id"]): row for row in reference if row["condition"] == "clean"}
    limits = {row["max_new_tokens"] for row in reference}
    if len(limits) != 1:
        raise ValueError("Reference must use one token limit")
    limit = limits.pop()
    selected_by_metric = {"JSD": {}, "MRR": {}}
    payload = json.loads(args.heads.read_text(encoding="utf-8"))
    for row in payload["questions"]:
        selected_by_metric[row["selection_metric"]][str(row["example_id"])] = [
            {"layer": int(head["layer"]), "head": int(head["head"])} for head in row["heads"]
        ]
    if any(set(mapping) != set(clean) for mapping in selected_by_metric.values()):
        raise ValueError("Selected heads and reference question IDs differ")

    task, template = get_task(args.task), get_template("step_by_step")
    if not clean or (task.default_target_n and len(clean) != task.default_target_n):
        raise ValueError(f"Unexpected clean reference size for {args.task}: {len(clean)}")
    frame = pd.read_json(REPO / "data/processed" / task.dataset_file)
    frame[task.id_column] = frame[task.id_column].astype(str)
    frame = frame.set_index(task.id_column, verify_integrity=True)
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = "" if args.task == "svamp" else f"{args.task}_"
    stem = f"{prefix}{args.method}_mean_head_ablation_nocot{len(clean)}_{limit}"
    checkpoint = args.output / f"{stem}.jsonl"
    done = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["metric"], row["example_id"]] = row
    ids = list(clean)
    if any((metric, qid) not in done for metric in selected_by_metric for qid in ids):
        model = load_model("qwen2.5-0.5b", device=args.device)
        nocot_prompts = [make_nocot_prompt_from_row(frame.loc[qid], template, task) for qid in ids]
        union = sorted({(head["layer"], head["head"])
                        for mapping in selected_by_metric.values()
                        for heads in mapping.values() for head in heads})
        head_records = [{"layer": layer, "head": head} for layer, head in union]
        samples = capture_vectors(model, nocot_prompts, [head_records] * len(ids),
                                  first_token_position=True)
        means = {head: torch.stack([sample[head] for sample in samples]).mean(dim=0)
                 for head in union}
        print(f"Computed {len(means)} head means from {len(samples)} No-CoT prompts each", flush=True)
    for metric in ("JSD", "MRR"):
        pending = [qid for qid in ids if (metric, qid) not in done]
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            replacements = [{(head["layer"], head["head"]): means[head["layer"], head["head"]]
                             for head in selected_by_metric[metric][qid]} for qid in batch]
            prompts = [str(frame.loc[qid, template.cot_col]) for qid in batch]
            outputs = generate(model, task, prompts, replacements, 1.0, limit, replace=True)
            with checkpoint.open("a", encoding="utf-8") as stream:
                for qid, output, chosen in zip(batch, outputs, replacements):
                    gold = clean[qid]["gold_answer"]
                    row = {"metric": metric, "example_id": qid, "n_heads": len(chosen),
                           "mean_vector_counts": {f"{layer}:{head}": len(samples)
                                                  for layer, head in chosen}, **output,
                           "correct": task.answers_equal(output["prediction"], gold),
                           "clean_correct": clean[qid]["correct"],
                           "same_clean_answer": task.answers_equal(output["prediction"], clean[qid]["prediction"])}
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    done[metric, qid] = row
            print(f"{args.method} {metric}: {min(start + args.batch_size, len(pending))}/{len(pending)}", flush=True)

    result = pd.DataFrame([done[(metric, qid)] for metric in ("JSD", "MRR") for qid in ids])
    result.to_csv(args.output / f"{stem}.csv", index=False)
    summary = result.groupby("metric", sort=False).agg(
        n=("correct", "size"), clean_correct=("clean_correct", "sum"),
        mean_ablation_correct=("correct", "sum"), mean_heads=("n_heads", "mean"),
        same_clean_answer=("same_clean_answer", "sum"), hit_limit=("hit_token_limit", "sum"),
        missing_trigger=("answer_trigger_reached", lambda x: (~x).sum()),
    )
    summary.to_csv(args.output / f"{stem}_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
