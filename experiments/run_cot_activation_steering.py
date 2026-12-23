"""Steer selected CoT heads toward their question-specific No-CoT activations.

The direction is z_NoCoT(first generated token) - z_CoT(selected source token).
Steering uses alpha=0.5 only during CoT generation. Both normal and reselected
patching JSON files are accepted; their token maps must match the regenerated CoT.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from experiments.activation_helpers import capture_vectors, generate
from src.models import MODELS
from src.tasks import TASKS, AnswerTriggerNotFound, get_task
from src.templates import TEMPLATES, get_template, make_nocot_prompt_from_row
from src.utils import generate_full_answer_and_get_logits, load_model

ALPHA = 0.5
MAX_NEW_TOKENS = 256
CTX = 2048


def load_records(path):
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON array")
    result = {}
    for row in rows:
        if row.get("skipped"):
            continue
        key = str(row["example_id"])
        if key in result:
            raise ValueError(f"{path}: duplicate example {key}")
        result[key] = row
    return result


def selected_sources(record):
    result = record["patching_results"]
    tokens = result.get("token_level", [])
    by_step = {int(row["step"]): row for row in tokens}
    if len(by_step) != len(tokens):
        raise ValueError("Duplicate token steps")
    selected = []
    for head in result["final_multi_head"]["selected_heads"]:
        layer, index = int(head["layer"]), int(head["head"])
        if "step" in head:
            step = int(head["step"])
            if step not in by_step:
                raise ValueError(f"Missing source step {step}")
        else:
            label = head.get("pos_label", head.get("label"))
            score = head.get("patch_score", head.get("score"))
            if label is None or score is None:
                raise ValueError("Selected head lacks POS label or patch score")
            candidates = [int(row["step"]) for row in tokens
                          if row["pos_tag"] == label
                          and abs(float(row["hm_matrix"][layer][index]) - float(score)) <= 1e-7]
            if not candidates:
                raise ValueError(f"Cannot identify source token for L{layer}H{index}")
            step = min(candidates)
        selected.append({"layer": layer, "head": index, "step": step})
    if not selected or len({(h["layer"], h["head"]) for h in selected}) != len(selected):
        raise ValueError("Head selections must be nonempty and unique")
    return selected


@torch.inference_mode()
def capture_nocot_first_token(model, prompt, heads):
    device = next(model.parameters()).device
    prefix = model.to_tokens(prompt, prepend_bos=True)[:, -CTX:].to(device)
    logits = model(prefix, return_type="logits")
    token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    tokens = torch.cat((prefix, token), dim=1)[:, -CTX:]
    names = {f"blocks.{head['layer']}.attn.hook_z" for head in heads}
    _, cache = model.run_with_cache(tokens, names_filter=names.__contains__, return_type=None)
    vectors = {(h["layer"], h["head"]): cache["z", h["layer"]][0, -1, h["head"]].float().cpu()
               for h in heads}
    return vectors, int(token.item())


def run_steering(jsd_path, margin_path, model_name, dataset_name, template_name,
                 device, output_dir, data_path=None, model=None, fresh=False,
                 trace_jsd_path=None, trace_margin_path=None):
    """Run the fixed-vector steering conditions for paired JSD/MRR selections."""
    experiment_t0 = time.perf_counter()
    jsd_path, margin_path = Path(jsd_path), Path(margin_path)
    output_dir = Path(output_dir)
    sources = {"JSD": load_records(jsd_path), "MRR": load_records(margin_path)}
    traces = {"JSD": load_records(trace_jsd_path or jsd_path),
              "MRR": load_records(trace_margin_path or margin_path)}
    if not sources["JSD"] or sources["JSD"].keys() != sources["MRR"].keys():
        raise ValueError("JSD and MRR must have the same nonempty question IDs")
    if traces["JSD"].keys() != traces["MRR"].keys() or sources["JSD"].keys() != traces["JSD"].keys():
        raise ValueError("Selection and CoT trace files must have matching question IDs")
    task, template = get_task(dataset_name), get_template(template_name)
    frame = pd.read_json(data_path or (REPO / "data" / "processed" / task.dataset_file))
    frame[task.id_column] = frame[task.id_column].astype(str)
    frame = frame.set_index(task.id_column, verify_integrity=True)
    ids = list(sources["JSD"])
    if any(qid not in frame.index for qid in ids):
        raise ValueError("Some selected examples are absent from the dataset")
    identity = hashlib.sha256()
    for path in (jsd_path, margin_path, Path(trace_jsd_path or jsd_path),
                 Path(trace_margin_path or margin_path)):
        identity.update(path.read_bytes())
    identity.update(json.dumps([model_name, dataset_name, template_name, ALPHA, MAX_NEW_TOKENS],
                               ensure_ascii=False).encode())
    for qid in ids:
        row = frame.loc[qid]
        identity.update(str(row[template.cot_col]).encode())
        identity.update(make_nocot_prompt_from_row(row, template, task).encode())
    stem = f"{model_name}__{dataset_name}__{template_name}__cot_steering_a0.5_{identity.hexdigest()[:12]}"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / f"{stem}.jsonl"
    if fresh and checkpoint.exists():
        checkpoint.unlink()
    done = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                done[str(entry["example_id"])] = entry
    if model is None:
        model = load_model(model_name, device=device)
    model.eval()
    for n, qid in enumerate(ids, 1):
        if qid in done:
            continue
        row = frame.loc[qid]
        cot_prompt = str(row[template.cot_col])
        nocot_prompt = make_nocot_prompt_from_row(row, template, task)
        records = {m: sources[m][qid] for m in sources}
        heads = {m: selected_sources(rec) for m, rec in records.items()}
        try:
            _, _, generated_ids = generate_full_answer_and_get_logits(
                model, cot_prompt, max_new_tokens=MAX_NEW_TOKENS, task=task,
                return_generation_trace=True)
        except AnswerTriggerNotFound as exc:
            entry = {"example_id": qid, "skipped": True, "skip_reason": str(exc)}
        else:
            prefix = model.to_tokens(cot_prompt, prepend_bos=True)
            trace = [int(prefix[0, -1])] + list(generated_ids)
            for metric, trace_records in traces.items():
                rec = trace_records[qid]
                for token in rec["patching_results"]["token_level"]:
                    step = int(token["step"])
                    if step >= len(trace) or int(token["token_id"]) != trace[step]:
                        raise ValueError(f"{qid} {metric}: saved CoT trace differs at step {step}")
            directions, nocot_tokens = {}, {}
            for metric in sources:
                cot_vectors, = capture_vectors(model, [cot_prompt], [heads[metric]], [trace])
                nocot_vectors, nocot_token = capture_nocot_first_token(model, nocot_prompt, heads[metric])
                directions[metric] = {head: nocot_vectors[head] - cot_vectors[head]
                                      for head in cot_vectors}
                nocot_tokens[metric] = nocot_token
            outputs = generate(model, task, [cot_prompt] * 3,
                               [{}, directions["JSD"], directions["MRR"]],
                               ALPHA, MAX_NEW_TOKENS)
            gold = task.gold_from_row(row)
            entry = {"example_id": qid, "skipped": False, "alpha": ALPHA,
                     "direction": "nocot_first_generated_minus_cot_selected",
                     "max_new_tokens": MAX_NEW_TOKENS, "gold_answer": gold,
                     "nocot_first_token_id": nocot_tokens["JSD"], "conditions": {}}
            for label, output in zip(("baseline", "JSD", "MRR"), outputs):
                entry["conditions"][label] = {**output,
                    "correct": bool(task.answers_equal(output["prediction"], gold)),
                    "n_heads": 0 if label == "baseline" else len(heads[label])}
        with checkpoint.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str, allow_nan=False) + "\n")
        done[qid] = entry
        status = f"SKIPPED: {entry['skip_reason']}" if entry["skipped"] else "completed"
        print(f"{n}/{len(ids)}: {qid} — {status}", flush=True)
    elapsed = round(time.perf_counter() - experiment_t0, 3)
    results = [{**done[qid], "experiment_elapsed_seconds": elapsed} for qid in ids]
    output_path = output_dir / f"{stem}.json"
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str,
                                     allow_nan=False), encoding="utf-8")
    print(f"Saved {len(results)} examples to {output_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jsd", type=Path, required=True)
    ap.add_argument("--margin", type=Path, required=True)
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--dataset", choices=sorted(TASKS), required=True)
    ap.add_argument("--template", choices=sorted(TEMPLATES), default="step_by_step")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    run_steering(args.jsd, args.margin, args.model, args.dataset, args.template,
                 args.device, args.output_dir)


if __name__ == "__main__":
    main()
