"""Compare joint No-CoT patches for Murat1 Best heads and random controls."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from experiments.activation_helpers import capture_vectors, load_cot_traces, steering_hooks
from src.metrics import make_jsd_metric, margin_recovery_ratio
from src.tasks import get_task
from src.templates import get_template, make_nocot_prompt_from_row
from src.utils import last_position_logits, load_model


def cot_reference_logits(model, task, prompt, trace):
    prefix = model.to_tokens(prompt, prepend_bos=True)
    if int(prefix[0, -1]) != trace[0]:
        raise ValueError("The saved CoT trace does not match the prompt")
    tokens = torch.cat((prefix, prefix.new_tensor([trace[1:]])), dim=1)
    if not task.ends_reasoning(model.to_string(tokens)[0]):
        raise ValueError("The saved CoT trace does not end at the answer cue")
    for _ in range(9):
        logits = last_position_logits(model, tokens[:, -2048:])
        next_token = logits.argmax().reshape(1, 1)
        if model.to_string(next_token)[0].strip(" "):
            return logits
        tokens = torch.cat((tokens, next_token), dim=1)
    raise ValueError("No non-whitespace CoT answer token found")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    control = parser.add_mutually_exclusive_group(required=True)
    control.add_argument("--controls", type=Path)
    control.add_argument("--random-vector-seed", type=int)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--cot-traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.heads.read_text(encoding="utf-8"))
    originals = {(row["selection_metric"], str(row["example_id"])): row["heads"]
                 for row in source["questions"]}
    ids = list(dict.fromkeys(qid for _, qid in originals))
    if len(ids) != 64 or set(originals) != {(m, q) for m in ("JSD", "MRR") for q in ids}:
        raise ValueError("Expected 64 paired SVAMP questions per metric")
    controls = {}
    if args.controls is not None:
        control_rows = [json.loads(line) for line in args.controls.read_text(encoding="utf-8").splitlines()]
        controls = {(row["metric"], row["example_id"]): row["selected_heads"] for row in control_rows}
        seed, = {row["seed"] for row in control_rows}
        if len(control_rows) != len(controls) or controls.keys() != originals.keys():
            raise ValueError("Saved control keys differ from the Murat1 Best selections")
        control_name = "Layer-matched random"
        stem = f"svamp_murat1_best_layer_matched_random_seed{seed}_multi_head_patching"
    else:
        seed = args.random_vector_seed
        rng = torch.Generator(device="cpu").manual_seed(seed)
        control_name = "Norm-matched random vectors"
        stem = f"svamp_murat1_best_norm_matched_random_vectors_seed{seed}_multi_head_patching"
    for key, random_heads in controls.items():
        chosen = originals[key]
        if sorted((h["layer"], h["step"], h["matched_head"]) for h in random_heads) != sorted(
            (h["layer"], h["step"], h["head"]) for h in chosen
        ) or {(h["layer"], h["head"]) for h in random_heads} & {(h["layer"], h["head"]) for h in chosen}:
            raise ValueError(f"Head or source position mismatch for {key}")

    task, template = get_task("svamp"), get_template("step_by_step")
    data = pd.read_json(REPO / "data" / "processed" / task.dataset_file)
    data = data.set_index(task.id_column, verify_integrity=True)
    traces = load_cot_traces(args.cot_traces, set(ids))
    model = load_model(source["model"], device="cuda")
    records = []
    for index, qid in enumerate(ids, 1):
        row = data.loc[qid]
        cot_prompt = str(row[template.cot_col])
        nocot = model.to_tokens(make_nocot_prompt_from_row(row, template, task))[:, -2048:]
        clean_logits = cot_reference_logits(model, task, cot_prompt, traces[qid])
        nocot_logits = last_position_logits(model, nocot)
        jsd = make_jsd_metric(nocot_logits)(clean_logits)
        for metric in ("JSD", "MRR"):
            key = (metric, qid)
            conditions = {"Murat1 Best": originals[key], control_name: controls.get(key, originals[key])}
            original_vectors, = capture_vectors(model, [cot_prompt], [originals[key]], [traces[qid]])
            for condition, heads in conditions.items():
                if condition == "Murat1 Best":
                    vectors = original_vectors
                elif controls:
                    vectors, = capture_vectors(model, [cot_prompt], [heads], [traces[qid]])
                else:
                    vectors = {}
                    for head, original in original_vectors.items():
                        noise = torch.randn(original.shape, generator=rng, dtype=original.dtype)
                        vectors[head] = noise * (original.norm() / noise.norm())
                with model.hooks(fwd_hooks=steering_hooks([vectors], 1.0, replace=True)):
                    patched = last_position_logits(model, nocot)
                records.append({
                    "example_id": qid, "selection_metric": metric, "condition": condition,
                    "n_heads": len(heads), "selected_heads": heads,
                    "nocot_jsd": jsd(nocot_logits).item(), "patched_jsd": jsd(patched).item(),
                    "patched_mrr": margin_recovery_ratio(clean_logits, nocot_logits, patched).item(),
                    "matches_cot_top_token": bool(patched.argmax() == clean_logits.argmax()),
                    "nocot_matches_cot_top_token": bool(nocot_logits.argmax() == clean_logits.argmax()),
                    **({"max_head_norm_difference": max(
                        abs(vectors[head].norm().item() - original.norm().item())
                        for head, original in original_vectors.items()
                    )} if not controls else {}),
                })
        if index % 8 == 0:
            print(f"Completed {index}/{len(ids)} questions", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    frame.to_csv(args.output / f"{stem}.csv", index=False)
    summary = frame.groupby(["selection_metric", "condition"], sort=False).agg(
        n=("example_id", "size"), mean_heads=("n_heads", "mean"), nocot_jsd=("nocot_jsd", "mean"),
        patched_jsd=("patched_jsd", "mean"), patched_mrr=("patched_mrr", "mean"),
        cot_top_token_matches=("matches_cot_top_token", "sum"),
        nocot_cot_top_token_matches=("nocot_matches_cot_top_token", "sum"),
    )
    summary.to_csv(args.output / f"{stem}_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
