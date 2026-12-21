"""Per-position joint activation patching for BIG-bench Web of Lies.

For each CoT position, this selects that position's metric-specific top-K
attention heads, copies their clean z activations into the final No-CoT token,
and scores the joint patch with JSD and MRR. K is taken from the matching
normal patching result for the question.

Models: Qwen2.5-0.5B (default), Llama 3.2-1B, or OLMo 2-1B.
The JSONL checkpoint is resumable; the model is not regenerated for completed
questions when the script is restarted.
"""

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

REPO = Path(r"C:\Users\Murat\OneDrive\Belgeler\ChatGPT\CoT_Mechanistic_Interpretability")
sys.path.insert(0, str(REPO))

from src.metrics import make_jsd_metric, margin_recovery_ratio
from src.tasks import AnswerTriggerNotFound, get_task
from src.templates import get_template
from src.utils import generate_full_answer_and_get_logits, load_model


MODEL_CHOICES = ("qwen2.5-0.5b", "llama3.2-1b", "olmo2-1b")
TASK_KEY = "bigbench_web_of_lies"
N_EXAMPLES = 64
SEED = 42
CTX = 2048
TRACE_MAX_NEW_TOKENS = 1024


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def top_k_at_position(hm_matrix, k, metric):
    """Return the metric's top K (layer, head) entries at one CoT position."""
    scores = torch.as_tensor(hm_matrix, dtype=torch.float32)
    n_heads = int(scores.shape[1])
    flat = scores.flatten()
    k = min(int(k), int(flat.numel()))
    values, indices = torch.topk(flat, k, largest=(metric == "margin"))
    return [
        {
            "layer": int(index.item()) // n_heads,
            "head": int(index.item()) % n_heads,
            "score": float(value.item()),
        }
        for value, index in zip(values, indices)
    ]


def joint_patch_hooks(selected):
    by_layer = defaultdict(list)
    for item in selected:
        by_layer[int(item["layer"])].append(item)

    hooks = []
    for layer, items in by_layer.items():
        def hook_fn(z, hook, items=items):
            patched = z.clone()
            for item in items:
                patched[:, -1, int(item["head"]), :] = item["vector"].to(
                    device=patched.device, dtype=patched.dtype
                )
            return patched

        hooks.append((f"blocks.{layer}.attn.hook_z", hook_fn))
    return hooks


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_checkpoint(path):
    done = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    done[str(row["example_id"])] = row
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def stable_random_step(example_id, valid_steps):
    digest = hashlib.sha256(str(example_id).encode("utf-8")).digest()
    seed = SEED + int.from_bytes(digest[:4], "big")
    return random.Random(seed).choice(valid_steps)


def align_and_find_cot_steps(model, prompt, trace, token_rows, task, device):
    """Validate the saved token map against a fresh greedy CoT trace."""
    clean_prefix = model.to_tokens(prompt, prepend_bos=True).to(device)
    prompt_last_id = int(clean_prefix[0, -1].item())
    expected_ids = [int(row["token_id"]) for row in token_rows]

    if len(trace) == len(expected_ids):
        aligned_ids = [prompt_last_id] + [int(token_id) for token_id in trace[:-1]]
    elif len(trace) + 1 == len(expected_ids):
        aligned_ids = [prompt_last_id] + [int(token_id) for token_id in trace]
    else:
        raise RuntimeError(
            f"Trace/map length mismatch: {len(trace)} generated tokens vs "
            f"{len(expected_ids)} saved positions"
        )
    if aligned_ids != expected_ids:
        mismatch = next(
            i for i, (actual, expected) in enumerate(zip(aligned_ids, expected_ids))
            if actual != expected
        )
        raise RuntimeError(f"Saved Web of Lies token map is misaligned at position {mismatch}")

    # Locate the last generated answer-trigger start from token-level text.
    pieces, spans = [], []
    cursor = 0
    for row in token_rows:
        step = int(row["step"])
        if step < 1:  # step zero is the prompt's final token
            continue
        token_text = str(row.get("token_str", "")).strip()
        if not token_text:
            continue
        if pieces:
            cursor += 1
        start = cursor
        cursor += len(token_text)
        spans.append((start, cursor, step))
        pieces.append(token_text)

    joined = " ".join(pieces)
    trigger = task.answer_trigger.strip()
    trigger_start = joined.rfind(trigger)
    if trigger_start < 0:
        # Some saved Web of Lies token maps stop partway through the trigger
        # (for example, at "The answer") because the next clean token is
        # already the answer token. Find the longest trigger prefix at the
        # very end of the map so those final trigger tokens are not treated
        # as CoT source positions.
        for end in range(len(trigger) - 1, 2, -1):
            prefix = trigger[:end].rstrip()
            if prefix and joined.endswith(prefix):
                trigger_start = len(joined) - len(prefix)
                break
    if trigger_start < 0:
        raise RuntimeError(
            f"Could not locate the full or partial answer trigger {trigger!r}; "
            f"token tail={joined[-120:]!r}"
        )
    trigger_step = next(
        (step for start, end, step in spans if start <= trigger_start < end), None
    )
    if trigger_step is None:
        raise RuntimeError(f"Could not map answer trigger at character {trigger_start}")

    cot_steps = [
        int(row["step"])
        for row in token_rows
        if 1 <= int(row["step"]) < trigger_step
    ]
    if not cot_steps:
        raise RuntimeError("No generated CoT positions found before the answer trigger")
    return clean_prefix, cot_steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_CHOICES, default="qwen2.5-0.5b")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--max-examples", type=int, default=None,
        help="Optional prefix run for a smoke check; omit to run all 64 questions",
    )
    args = parser.parse_args()

    jsd_path = REPO / f"{args.model}__{TASK_KEY}__step_by_step__normal__jsd.json"
    mrr_path = REPO / f"{args.model}__{TASK_KEY}__step_by_step__normal__margin.json"
    data_path = REPO / "data" / "processed" / f"{TASK_KEY}_candidates.json"
    out_dir = Path(__file__).resolve().parent / "web_of_lies_position_sweep_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model}_web_of_lies_position_sweep"
    checkpoint = out_dir / f"{stem}.checkpoint.jsonl"

    for path in (jsd_path, mrr_path, data_path):
        if not path.exists():
            raise FileNotFoundError(f"Required input is missing: {path}")

    jsd_rows = load_json(jsd_path)
    mrr_rows = load_json(mrr_path)
    jsd_by_id = {str(row["example_id"]): row for row in jsd_rows if not row.get("skipped")}
    mrr_by_id = {str(row["example_id"]): row for row in mrr_rows if not row.get("skipped")}
    example_ids = list(jsd_by_id)
    if len(example_ids) != N_EXAMPLES:
        raise ValueError(f"Expected {N_EXAMPLES} usable JSD records, got {len(example_ids)}")
    if set(example_ids) != set(mrr_by_id):
        raise ValueError("Normal JSD and MRR results have different question IDs")

    task = get_task(TASK_KEY)
    template = get_template("step_by_step")
    frame = pd.read_json(data_path)
    frame[task.id_column] = frame[task.id_column].astype(str)
    data_ids = set(frame[task.id_column])
    missing = [qid for qid in example_ids if qid not in data_ids]
    if missing:
        raise ValueError(f"Web of Lies candidate data is missing IDs: {missing[:5]}")
    frame = frame.set_index(task.id_column).loc[example_ids].reset_index()

    if args.max_examples is not None:
        if args.max_examples < 1:
            parser.error("--max-examples must be positive")
        frame = frame.iloc[: min(args.max_examples, N_EXAMPLES)].reset_index(drop=True)

    done = load_checkpoint(checkpoint)
    model = load_model(args.model, device=args.device)
    device = next(model.parameters()).device
    outputs = []
    print(
        f"Loaded {args.model}; Web of Lies Expressions; {len(frame)} questions; "
        f"device={device}", flush=True
    )

    for index, row in frame.iterrows():
        qid = str(row[task.id_column])
        if qid in done:
            outputs.append(done[qid])
            print(f"[{index + 1}/{len(frame)}] {qid}: checkpoint loaded", flush=True)
            continue

        jref, mref = jsd_by_id[qid], mrr_by_id[qid]
        jtoken_rows = jref["patching_results"]["token_level"]
        mtoken_rows = mref["patching_results"]["token_level"]
        jrows = {int(item["step"]): item for item in jtoken_rows}
        mrows = {int(item["step"]): item for item in mtoken_rows}
        if set(jrows) != set(mrows):
            raise RuntimeError(f"{qid}: JSD and MRR token maps have different steps")

        cot_prompt = str(row[template.cot_col])
        nocot_prompt = str(row[template.nocot_col]) + template.corrupt_suffix
        try:
            _, clean_logits, trace = generate_full_answer_and_get_logits(
                model,
                cot_prompt,
                max_new_tokens=TRACE_MAX_NEW_TOKENS,
                task=task,
                return_generation_trace=True,
            )
        except AnswerTriggerNotFound as exc:
            record = {
                "example_id": qid,
                "skipped": True,
                "skip_reason": str(exc),
            }
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, default=json_default) + "\n")
            done[qid] = record
            outputs.append(record)
            print(f"[{index + 1}/{len(frame)}] {qid}: skipped ({exc})", flush=True)
            continue

        clean_prefix, valid_steps = align_and_find_cot_steps(
            model, cot_prompt, trace, jtoken_rows, task, device
        )
        random_step = stable_random_step(qid, valid_steps)
        selected_baseline_steps = {
            "first_cot_token": valid_steps[0],
            "last_cot_before_trigger": valid_steps[-1],
            "random_position": random_step,
        }

        corrupted = model.to_tokens(nocot_prompt, prepend_bos=True)[:, -CTX:].to(device)
        with torch.no_grad():
            nocot_logits = model(corrupted)[0, -1, :]

        k_jsd = int(jref["patching_results"]["final_multi_head"]["num_heads_patched"])
        k_mrr = int(mref["patching_results"]["final_multi_head"]["num_heads_patched"])
        per_position = []
        position_by_step = {}

        for position_index, step in enumerate(valid_steps, 1):
            jsd_selected = top_k_at_position(jrows[step]["hm_matrix"], k_jsd, "jsd")
            mrr_selected = top_k_at_position(mrows[step]["hm_matrix"], k_mrr, "margin")
            all_heads = {
                (item["layer"], item["head"]) for item in jsd_selected + mrr_selected
            }

            prefix = clean_prefix
            if step:
                generated = torch.tensor([trace[:step]], dtype=prefix.dtype, device=device)
                prefix = torch.cat([prefix, generated], dim=1)
            with torch.no_grad():
                _, cache = model.run_with_cache(prefix[:, -CTX:])
            vectors = {
                (layer, head): cache["z", layer][0, -1, head, :].detach().clone()
                for layer, head in all_heads
            }
            del cache
            for item in jsd_selected:
                item["vector"] = vectors[(item["layer"], item["head"])]
            for item in mrr_selected:
                item["vector"] = vectors[(item["layer"], item["head"])]

            with torch.no_grad():
                jsd_patched = model.run_with_hooks(
                    corrupted,
                    fwd_hooks=joint_patch_hooks(jsd_selected),
                    return_type="logits",
                )[0, -1, :]
                mrr_patched = model.run_with_hooks(
                    corrupted,
                    fwd_hooks=joint_patch_hooks(mrr_selected),
                    return_type="logits",
                )[0, -1, :]

            jsd_score = float(make_jsd_metric(nocot_logits)(clean_logits)(jsd_patched).item())
            mrr_score = float(margin_recovery_ratio(clean_logits, nocot_logits, mrr_patched).item())
            item = {
                "step": int(step),
                "relative_position": (position_index - 1) / max(1, len(valid_steps) - 1),
                "token_str": jrows[step].get("token_str", ""),
                "pos_tag": jrows[step].get("pos_tag", "UNK"),
                "jsd_k": k_jsd,
                "jsd_score": jsd_score,
                "jsd_heads": [
                    {key: value for key, value in head.items() if key != "vector"}
                    for head in jsd_selected
                ],
                "mrr_k": k_mrr,
                "mrr_score": mrr_score,
                "mrr_heads": [
                    {key: value for key, value in head.items() if key != "vector"}
                    for head in mrr_selected
                ],
            }
            per_position.append(item)
            position_by_step[int(step)] = item
            if position_index % 25 == 0 or position_index == len(valid_steps):
                print(
                    f"[{index + 1}/{len(frame)}] {qid}: scored "
                    f"{position_index}/{len(valid_steps)} CoT positions",
                    flush=True,
                )

        best_jsd = min(per_position, key=lambda item: item["jsd_score"])
        best_mrr = max(per_position, key=lambda item: item["mrr_score"])
        baselines = {}
        for name, step in selected_baseline_steps.items():
            item = position_by_step[step]
            baselines[name] = {
                "step": step,
                "token_str": item["token_str"],
                "pos_tag": item["pos_tag"],
                "jsd_score": item["jsd_score"],
                "mrr_score": item["mrr_score"],
            }

        record = {
            "example_id": qid,
            "skipped": False,
            "n_cot_positions_scanned": len(valid_steps),
            "k_jsd": k_jsd,
            "k_mrr": k_mrr,
            "normal_jsd": float(jref["metrics"]["final_jsd_score"]),
            "normal_mrr": float(mref["metrics"]["recovery_score"]),
            "gold_answer": task.gold_from_row(row),
            "position_baselines": baselines,
            "best_scan_jsd": {
                "step": int(best_jsd["step"]),
                "token_str": best_jsd["token_str"],
                "pos_tag": best_jsd["pos_tag"],
                "score": float(best_jsd["jsd_score"]),
            },
            "best_scan_mrr": {
                "step": int(best_mrr["step"]),
                "token_str": best_mrr["token_str"],
                "pos_tag": best_mrr["pos_tag"],
                "score": float(best_mrr["mrr_score"]),
            },
            "positions": per_position,
        }
        with checkpoint.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=json_default) + "\n")
        done[qid] = record
        outputs.append(record)
        print(
            f"[{index + 1}/{len(frame)}] {qid}: scanned={len(valid_steps)}, "
            f"best JSD={best_jsd['jsd_score']:.4f}@{best_jsd['step']}, "
            f"best MRR={best_mrr['mrr_score']:.4f}@{best_mrr['step']}",
            flush=True,
        )

    ordered = [done[qid] for qid in example_ids if qid in done]
    json_path = out_dir / f"{stem}.json"
    summary_path = out_dir / f"{stem}_summary.csv"
    positions_path = out_dir / f"{stem}_positions.csv"
    json_path.write_text(
        json.dumps(ordered, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )

    summaries, position_rows = [], []
    for record in ordered:
        if record.get("skipped"):
            continue
        for position in record["positions"]:
            position_rows.append({
                "example_id": record["example_id"],
                **{key: value for key, value in position.items() if not key.endswith("_heads")},
            })
        for metric, normal_key, score_key, best_key, k_key in (
            ("JSD", "normal_jsd", "jsd_score", "best_scan_jsd", "k_jsd"),
            ("MRR", "normal_mrr", "mrr_score", "best_scan_mrr", "k_mrr"),
        ):
            best = record[best_key]
            summary = {
                "example_id": record["example_id"],
                "metric": metric,
                "k": record[k_key],
                "normal_score": record[normal_key],
                "scan_best_score": best["score"],
                "scan_best_step": best["step"],
                "scan_best_token": best["token_str"],
                "scan_best_pos": best["pos_tag"],
            }
            for baseline, info in record["position_baselines"].items():
                summary[f"{baseline}_step"] = info["step"]
                summary[f"{baseline}_score"] = info[score_key]
            summaries.append(summary)

    pd.DataFrame(summaries).to_csv(summary_path, index=False)
    pd.DataFrame(position_rows).to_csv(positions_path, index=False)
    print(f"Saved {json_path}\nSaved {summary_path}\nSaved {positions_path}", flush=True)


if __name__ == "__main__":
    main()

