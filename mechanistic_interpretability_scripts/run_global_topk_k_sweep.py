"""Sweep fixed global top-k head counts on SVAMP and two BIG-bench tasks."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(r"C:\Users\Murat\OneDrive\Belgeler\ChatGPT\CoT_Mechanistic_Interpretability")
sys.path.insert(0, str(REPO))

from src.metrics import make_jsd_metric, margin_recovery_ratio
from src.tasks import AnswerTriggerNotFound, get_task
from src.templates import get_template
from src.utils import generate_full_answer_and_get_logits, load_model

K_VALUES = (5, 10, 15, 20)
DATASETS = (
    ("svamp", "svamp"),
    ("bigbench_boolean_expressions", "boolean_expressions"),
    ("bigbench_web_of_lies", "web_of_lies"),
)


def rank_global_heads(record):
    """Rank each distinct head by its best (lowest) per-position JSD."""
    best = {}
    for token in record["patching_results"]["token_level"]:
        step = int(token["step"])
        for layer, row in enumerate(token["hm_matrix"]):
            for head, raw_score in enumerate(row):
                key = (layer, head)
                score = float(raw_score)
                if key not in best or score < best[key]["score"]:
                    best[key] = {
                        "layer": layer,
                        "head": head,
                        "score": score,
                        "best_step": step,
                    }
    return sorted(best.values(), key=lambda x: (x["score"], x["layer"], x["head"]))


def joint_patch_hooks(selected):
    by_layer = defaultdict(list)
    for item in selected:
        by_layer[item["layer"]].append(item)
    hooks = []
    for layer, items in by_layer.items():
        def hook_fn(value, hook, items=items):
            patched = value.clone()
            for item in items:
                patched[:, -1, item["head"], :] = item["vector"].to(
                    device=patched.device, dtype=patched.dtype
                )
            return patched
        hooks.append((f"blocks.{layer}.attn.hook_z", hook_fn))
    return hooks


def load_checkpoint(path):
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                done[(str(item["example_id"]), int(item["k"]))] = item
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return done


def run_dataset(task_key, short_name, model):
    source = REPO / f"qwen2.5-0.5b__{task_key}__step_by_step__normal__jsd.json"
    data_path = REPO / "data" / "processed" / f"{task_key}_candidates.json"
    out_dir = Path(__file__).resolve().parent / f"global_topk_k_sweep_{short_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"qwen2.5-0.5b_{short_name}_global_topk_k_sweep"
    checkpoint_path = out_dir / f"{stem}.checkpoint.jsonl"
    if not source.exists() or not data_path.exists():
        raise FileNotFoundError(f"Missing input files for {task_key}: {source} or {data_path}")

    reference_rows = json.loads(source.read_text(encoding="utf-8"))
    refs = {str(x["example_id"]): x for x in reference_rows if not x.get("skipped")}
    task = get_task(task_key)
    template = get_template("step_by_step")
    frame = pd.read_json(data_path)
    frame[task.id_column] = frame[task.id_column].astype(str)
    available_ids = set(frame[task.id_column])
    missing = [qid for qid in refs if qid not in available_ids]
    if missing:
        raise ValueError(f"{task_key}: IDs missing from candidate data: {missing[:5]}")
    frame = frame.set_index(task.id_column).loc[list(refs)].reset_index()

    done = load_checkpoint(checkpoint_path)
    device = next(model.parameters()).device
    outputs = []

    for index, row in frame.iterrows():
        qid = str(row[task.id_column])
        ref = refs[qid]
        ranked_heads = rank_global_heads(ref)
        if len(ranked_heads) < max(K_VALUES):
            raise RuntimeError(f"{qid}: only {len(ranked_heads)} ranked heads; need {max(K_VALUES)}")

        missing_ks = [k for k in K_VALUES if (qid, k) not in done]
        if not missing_ks:
            outputs.extend(done[(qid, k)] for k in K_VALUES)
            print(f"[{short_name} {index + 1}/{len(frame)}] {qid}: checkpoint loaded", flush=True)
            continue

        cot_prompt = row[template.cot_col]
        nocot_prompt = row[template.nocot_col] + template.corrupt_suffix
        try:
            _, clean_logits, trace = generate_full_answer_and_get_logits(
                model,
                cot_prompt,
                max_new_tokens=1024,
                task=task,
                return_generation_trace=True,
            )
        except AnswerTriggerNotFound as exc:
            for k in missing_ks:
                record = {"example_id": qid, "k": k, "skipped": True, "skip_reason": str(exc)}
                with checkpoint_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                done[(qid, k)] = record
                outputs.append(record)
            print(f"[{short_name} {index + 1}/{len(frame)}] {qid}: skipped ({exc})", flush=True)
            continue

        token_rows = ref["patching_results"]["token_level"]
        expected_ids = [int(x["token_id"]) for x in token_rows]
        clean_prefix = model.to_tokens(cot_prompt, prepend_bos=True).to(device)
        prompt_last_id = int(clean_prefix[0, -1].item())
        if len(trace) == len(expected_ids):
            aligned_ids = [prompt_last_id] + [int(x) for x in trace[:-1]]
        elif len(trace) + 1 == len(expected_ids):
            aligned_ids = [prompt_last_id] + [int(x) for x in trace]
        else:
            raise RuntimeError(
                f"{qid}: fresh trace has {len(trace)} tokens; saved map has "
                f"{len(expected_ids)} positions; refusing unsafe alignment"
            )
        if aligned_ids != expected_ids:
            mismatch = next(i for i, (a, b) in enumerate(zip(aligned_ids, expected_ids)) if a != b)
            raise RuntimeError(f"{qid}: token trace differs from saved heatmap at position {mismatch}")

        corrupted = model.to_tokens(nocot_prompt)[:, -2048:].to(device)
        with torch.no_grad():
            nocot_logits = model(corrupted)[0, -1, :]

        top_heads = [dict(x) for x in ranked_heads[:max(K_VALUES)]]
        for step in sorted({int(x["best_step"]) for x in top_heads}):
            prefix = clean_prefix
            if step:
                generated = torch.tensor([trace[:step]], dtype=prefix.dtype, device=device)
                prefix = torch.cat([prefix, generated], dim=1)
            with torch.no_grad():
                _, cache = model.run_with_cache(prefix[:, -2048:])
            for item in top_heads:
                if int(item["best_step"]) == step:
                    item["vector"] = cache["z", item["layer"]][0, -1, item["head"], :].detach().clone()
            del cache

        target_token = int(ref["t_true_token_id"])
        normal_k = int(ref["patching_results"]["final_multi_head"]["num_heads_patched"])
        for k in missing_ks:
            selected = top_heads[:k]
            with torch.no_grad():
                patched_logits = model.run_with_hooks(
                    corrupted,
                    fwd_hooks=joint_patch_hooks(selected),
                    return_type="logits",
                )[0, -1, :]
            record = {
                "example_id": qid,
                "skipped": False,
                "k": k,
                "normal_selected_k": normal_k,
                "generation_steps": len(trace),
                "normal_jsd": float(ref["metrics"]["final_jsd_score"]),
                "global_jsd": float(make_jsd_metric(nocot_logits)(clean_logits)(patched_logits).item()),
                "global_mrr": float(margin_recovery_ratio(clean_logits, nocot_logits, patched_logits).item()),
                "target_token_id": target_token,
                "global_target_prob": float(F.softmax(patched_logits, dim=-1)[target_token].item()),
                "selected_heads": [
                    {key: value for key, value in x.items() if key != "vector"}
                    for x in selected
                ],
            }
            with checkpoint_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            done[(qid, k)] = record
            outputs.append(record)
            print(
                f"[{short_name} {index + 1}/{len(frame)}] {qid} K={k}: "
                f"JSD={record['global_jsd']:.4f}, MRR={record['global_mrr']:.4f}, "
                f"P(target)={record['global_target_prob']:.4f}",
                flush=True,
            )

    # Save in the original example order and ascending K order, including
    # checkpoint entries from any earlier partial run.
    final_rows = [done[(qid, k)] for qid in refs for k in K_VALUES if (qid, k) in done]
    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"
    json_path.write_text(json.dumps(final_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame([{key: value for key, value in x.items() if key != "selected_heads"} for x in final_rows]).to_csv(
        csv_path, index=False
    )
    print(f"Saved {json_path}\nSaved {csv_path}", flush=True)


def main():
    model = load_model("qwen2.5-0.5b", device="cuda")
    for task_key, short_name in DATASETS:
        run_dataset(task_key, short_name, model)


if __name__ == "__main__":
    main()
