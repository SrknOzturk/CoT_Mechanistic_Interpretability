"""Run matched-head-count POS-free global-top-k patching on SVAMP and BIG-bench."""

import json
import argparse
import gc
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


def rank_global_heads(record, metric):
    """Rank each head by its best score over positions for one metric."""
    best = {}
    for token in record["patching_results"]["token_level"]:
        step = int(token["step"])
        for layer, row in enumerate(token["hm_matrix"]):
            for head, raw_score in enumerate(row):
                key = (layer, head)
                score = float(raw_score)
                is_better = (
                    key not in best
                    or (score < best[key]["score"] if metric == "jsd" else score > best[key]["score"])
                )
                if is_better:
                    best[key] = {
                        "layer": layer,
                        "head": head,
                        "score": score,
                        "best_step": step,
                    }
    return sorted(
        best.values(),
        key=lambda x: (
            x["score"] if metric == "jsd" else -x["score"],
            x["layer"],
            x["head"],
        ),
    )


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
                done[str(item["example_id"])] = item
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def run_dataset(model_key, task_key, dataset_key, output_dir, metric, model):
    source = REPO / f"{model_key}__{task_key}__step_by_step__normal__{metric}.json"
    data_path = REPO / "data" / "processed" / f"{task_key}_candidates.json"
    out_dir = Path(__file__).resolve().parent / output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_key}_{dataset_key}_normal_global_topk_{metric}"
    checkpoint_path = out_dir / f"{stem}.checkpoint.jsonl"

    if not source.exists() or not data_path.exists():
        raise FileNotFoundError(f"Missing input for {dataset_key}: {source} or {data_path}")
    normal = json.loads(source.read_text(encoding="utf-8"))
    refs = {str(x["example_id"]): x for x in normal if not x.get("skipped")}
    task = get_task(task_key)
    template = get_template("step_by_step")
    frame = pd.read_json(data_path)
    frame[task.id_column] = frame[task.id_column].astype(str)
    missing = [qid for qid in refs if qid not in set(frame[task.id_column])]
    if missing:
        raise ValueError(f"{dataset_key}: IDs absent from candidate data: {missing[:5]}")
    frame = frame.set_index(task.id_column).loc[list(refs)].reset_index()

    done = load_checkpoint(checkpoint_path)
    device = next(model.parameters()).device
    ctx = 2048
    outputs = []
    for index, row in frame.iterrows():
        qid = str(row[task.id_column])
        if qid in done:
            outputs.append(done[qid])
            print(f"[{dataset_key} {index + 1}/{len(frame)}] {qid}: checkpoint loaded", flush=True)
            continue

        ref = refs[qid]
        token_rows = ref["patching_results"]["token_level"]
        expected_ids = [int(x["token_id"]) for x in token_rows]
        k = int(ref["patching_results"]["final_multi_head"]["num_heads_patched"])
        selected = rank_global_heads(ref, metric)[:k]
        if len(selected) != k:
            raise RuntimeError(f"{qid}: requested {k} distinct heads, found {len(selected)}")

        cot_prompt = row[template.cot_col]
        nocot_prompt = row[template.nocot_col] + template.corrupt_suffix
        try:
            _, clean_logits, trace = generate_full_answer_and_get_logits(
                model, cot_prompt, max_new_tokens=1024, task=task,
                return_generation_trace=True,
            )
        except AnswerTriggerNotFound as exc:
            record = {"example_id": qid, "skipped": True, "skip_reason": str(exc), "n_heads_normal": k}
            with checkpoint_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            outputs.append(record)
            print(f"[{dataset_key} {index + 1}/{len(frame)}] {qid}: skipped ({exc})", flush=True)
            continue

        clean_prefix = model.to_tokens(cot_prompt, prepend_bos=True).to(device)
        prompt_last_id = int(clean_prefix[0, -1].item())
        if len(trace) == len(expected_ids):
            aligned_ids = [prompt_last_id] + [int(x) for x in trace[:-1]]
        elif len(trace) + 1 == len(expected_ids):
            aligned_ids = [prompt_last_id] + [int(x) for x in trace]
        else:
            raise RuntimeError(
                f"{qid}: fresh trace has {len(trace)} tokens; saved maps have "
                f"{len(expected_ids)} positions; refusing unsafe alignment"
            )
        if aligned_ids != expected_ids:
            mismatch = next(i for i, (a, b) in enumerate(zip(aligned_ids, expected_ids)) if a != b)
            raise RuntimeError(f"{qid}: saved heatmap/fresh trace token mismatch at step {mismatch}")

        corrupted = model.to_tokens(nocot_prompt)[:, -ctx:].to(device)
        with torch.no_grad():
            nocot_logits = model(corrupted)[0, -1, :]
        for step in sorted({int(x["best_step"]) for x in selected}):
            prefix = clean_prefix
            if step:
                generated = torch.tensor([trace[:step]], dtype=prefix.dtype, device=device)
                prefix = torch.cat([prefix, generated], dim=1)
            with torch.no_grad():
                _, cache = model.run_with_cache(prefix[:, -ctx:])
            for item in selected:
                if int(item["best_step"]) == step:
                    item["vector"] = cache["z", item["layer"]][0, -1, item["head"], :].detach().clone()
            del cache

        with torch.no_grad():
            patched_logits = model.run_with_hooks(
                corrupted, fwd_hooks=joint_patch_hooks(selected), return_type="logits"
            )[0, -1, :]
        global_jsd = make_jsd_metric(nocot_logits)(clean_logits)(patched_logits).item()
        global_mrr = margin_recovery_ratio(clean_logits, nocot_logits, patched_logits).item()
        gold_token = int(clean_logits.argmax(dim=-1).item())
        if metric == "jsd":
            normal_score = float(ref["metrics"]["final_jsd_score"])
            global_score = global_jsd
        else:
            normal_score = float(ref["metrics"]["recovery_score"])
            global_score = global_mrr
        record = {
            "example_id": qid,
            "skipped": False,
            "selection_metric": metric,
            "n_heads_normal": k,
            "n_heads_global": len(selected),
            "generation_steps": len(trace),
            "normal_score": normal_score,
            "global_score": global_score,
            "global_jsd": global_jsd,
            "global_mrr": global_mrr,
            "normal_patched_prob": float(ref["metrics"]["patched_prob"]),
            "global_patched_prob": float(F.softmax(patched_logits, dim=-1)[gold_token].item()),
            "selected_heads": [{key: val for key, val in x.items() if key != "vector"} for x in selected],
        }
        with checkpoint_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        outputs.append(record)
        print(
            f"[{dataset_key} {index + 1}/{len(frame)}] {qid}: k={k}, "
            f"{metric.upper()} selection; normal={normal_score:.4f}, global={global_score:.4f}",
            flush=True,
        )

    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"
    json_path.write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in x.items() if k != "selected_heads"} for x in outputs]).to_csv(csv_path, index=False)
    print(f"Saved {json_path}\nSaved {csv_path}", flush=True)


def main():
    model_keys = ("qwen2.5-0.5b", "llama3.2-1b", "olmo2-1b")
    parser = argparse.ArgumentParser(
        description="Matched per-question-K POS-free global top-k patching across SVAMP and BIG-bench."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=model_keys,
        default=list(model_keys),
        help="One or more models. Defaults to Qwen, Llama, and OLMo.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=("jsd", "margin"),
        default=("jsd", "margin"),
        help="Select heads separately by JSD and/or Margin Recovery Ratio. Defaults to both.",
    )
    args = parser.parse_args()
    datasets = (
        ("svamp", "svamp", "svamp_global_topk_all64_results"),
        (
            "bigbench_boolean_expressions",
            "boolean_expressions",
            "boolean_expressions_global_topk_results",
        ),
        (
            "bigbench_web_of_lies",
            "web_of_lies",
            "web_of_lies_global_topk_results",
        ),
    )
    for model_key in args.models:
        print(f"\n========== MODEL: {model_key} ==========", flush=True)
        model = load_model(model_key, device="cuda")
        for task_key, dataset_key, output_dir in datasets:
            for metric in args.metrics:
                print(
                    f"\n=== {dataset_key}: {metric.upper()}-ranked heads, matched per-question K ===",
                    flush=True,
                )
                run_dataset(model_key, task_key, dataset_key, output_dir, metric, model)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
