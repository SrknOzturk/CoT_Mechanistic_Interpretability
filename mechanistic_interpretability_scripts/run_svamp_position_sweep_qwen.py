"""Position-scan vs fixed-position baselines for Qwen2.5-0.5B on SVAMP.

At each generated CoT position, select that position's top-K heads from the
metric-specific saved hm_matrix, patch their clean z vectors into the final
No-CoT position, and score the joint patch. K is taken from the matching normal
JSD or margin result for that question. Also reports first-token, final-CoT-
token-before-answer-trigger, and deterministic-random-position baselines.
"""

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

MODEL_KEY = "qwen2.5-0.5b"
SEED = 42
CTX = 2048


def top_k_at_position(hm_matrix, k, metric):
    scores = torch.as_tensor(hm_matrix, dtype=torch.float32)
    n_heads = scores.shape[1]
    flat = scores.flatten()
    k = min(int(k), flat.numel())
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


def load_done(checkpoint):
    done = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                done[str(record["example_id"])] = record
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def stable_random_step(example_id, valid_steps):
    digest = hashlib.sha256(str(example_id).encode("utf-8")).digest()
    seed = SEED + int.from_bytes(digest[:4], "big")
    return random.Random(seed).choice(valid_steps)


def align_and_find_cot_steps(model, prompt, trace, token_rows, task, device):
    clean_prefix = model.to_tokens(prompt, prepend_bos=True).to(device)
    prompt_last_id = int(clean_prefix[0, -1].item())
    expected_ids = [int(row["token_id"]) for row in token_rows]
    if len(trace) == len(expected_ids):
        aligned_ids = [prompt_last_id] + [int(x) for x in trace[:-1]]
    elif len(trace) + 1 == len(expected_ids):
        aligned_ids = [prompt_last_id] + [int(x) for x in trace]
    else:
        raise RuntimeError(
            f"Trace/map length mismatch: {len(trace)} generated tokens vs "
            f"{len(expected_ids)} scored positions"
        )
    if aligned_ids != expected_ids:
        mismatch = next(i for i, (a, b) in enumerate(zip(aligned_ids, expected_ids)) if a != b)
        raise RuntimeError(f"Saved CoT map does not match fresh trace at position {mismatch}")

    # Use the saved token-level strings to find where the final answer trigger
    # starts. This avoids comparing character offsets from a full decode with
    # strings decoded from a context-truncated prefix.
    pieces = []
    spans = []
    for row in token_rows:
        step = int(row["step"])
        if step < 1:
            continue  # step 0 is the final prompt token, not generated CoT
        token_text = str(row.get("token_str", "")).strip()
        if not token_text:
            continue
        separator = " " if pieces else ""
        start = sum(len(x) for x in pieces) + max(0, len(pieces) - 1)
        start += len(separator)
        pieces.append(token_text)
        end = start + len(token_text)
        spans.append((start, end, step))

    joined = " ".join(pieces)
    trigger = task.answer_trigger.strip()
    trigger_start = joined.rfind(trigger)
    if trigger_start < 0:
        tail = " ".join(pieces[-12:])
        raise RuntimeError(
            f"Could not locate answer trigger {trigger!r} in token-level tail {tail!r}"
        )
    trigger_step = next(
        (step for start, end, step in spans if start <= trigger_start < end),
        None,
    )
    if trigger_step is None:
        raise RuntimeError(f"Could not map answer-trigger start {trigger_start} to a token position")

    # token_level step 1 is the first generated token. Keep generated CoT
    # positions strictly before the first token belonging to the trigger.
    cot_steps = [
        int(row["step"])
        for row in token_rows
        if 1 <= int(row["step"]) < trigger_step
    ]
    if not cot_steps:
        raise RuntimeError("No generated CoT positions found before answer trigger")
    return clean_prefix, cot_steps


def main():
    normal_jsd_path = REPO / f"{MODEL_KEY}__svamp__step_by_step__normal__jsd.json"
    normal_margin_path = REPO / f"{MODEL_KEY}__svamp__step_by_step__normal__margin.json"
    data_path = REPO / "data" / "processed" / "svamp_candidates.json"
    out_dir = Path(__file__).resolve().parent / "svamp_position_sweep_qwen_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / f"{MODEL_KEY}_svamp_position_sweep.checkpoint.jsonl"

    jsd_rows = load_json(normal_jsd_path)
    margin_rows = load_json(normal_margin_path)
    jsd_by_id = {str(x["example_id"]): x for x in jsd_rows if not x.get("skipped")}
    margin_by_id = {str(x["example_id"]): x for x in margin_rows if not x.get("skipped")}
    example_ids = list(jsd_by_id)
    if len(example_ids) != 64:
        raise ValueError(f"Expected 64 SVAMP examples, found {len(example_ids)}")
    if set(example_ids) != set(margin_by_id):
        raise ValueError("JSD and margin result files do not contain the same SVAMP IDs")

    task = get_task("svamp")
    template = get_template("step_by_step")
    frame = pd.read_json(data_path)
    frame[task.id_column] = frame[task.id_column].astype(str)
    missing = [qid for qid in example_ids if qid not in set(frame[task.id_column])]
    if missing:
        raise ValueError(f"SVAMP candidate data is missing IDs: {missing[:5]}")
    frame = frame.set_index(task.id_column).loc[example_ids].reset_index()

    done = load_done(checkpoint)
    model = load_model(MODEL_KEY, device="cuda")
    device = next(model.parameters()).device
    records = []

    for q_index, (_, row) in enumerate(frame.iterrows(), 1):
        qid = str(row[task.id_column])
        if qid in done:
            records.append(done[qid])
            print(f"[{q_index}/64] {qid}: checkpoint loaded", flush=True)
            continue

        jref = jsd_by_id[qid]
        mref = margin_by_id[qid]
        jtoken_rows = jref["patching_results"]["token_level"]
        mtoken_rows = mref["patching_results"]["token_level"]
        jrows = {int(x["step"]): x for x in jtoken_rows}
        mrows = {int(x["step"]): x for x in mtoken_rows}
        if set(jrows) != set(mrows):
            raise RuntimeError(f"{qid}: JSD and margin position maps have different steps")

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
            record = {"example_id": qid, "skipped": True, "skip_reason": str(exc)}
            with checkpoint.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            done[qid] = record
            records.append(record)
            print(f"[{q_index}/64] {qid}: skipped ({exc})", flush=True)
            continue

        clean_prefix, valid_steps = align_and_find_cot_steps(
            model, cot_prompt, trace, jtoken_rows, task, device
        )
        first_step = valid_steps[0]
        last_step = valid_steps[-1]
        random_step = stable_random_step(qid, valid_steps)
        selected_steps = {"first_cot_token": first_step, "last_cot_before_trigger": last_step,
                          "random_position": random_step}

        corrupted = model.to_tokens(nocot_prompt)[:, -CTX:].to(device)
        with torch.no_grad():
            nocot_logits = model(corrupted)[0, -1, :]

        per_position = []
        position_by_step = {}
        k_jsd = int(jref["patching_results"]["final_multi_head"]["num_heads_patched"])
        k_margin = int(mref["patching_results"]["final_multi_head"]["num_heads_patched"])
        for p_index, step in enumerate(valid_steps, 1):
            jselected = top_k_at_position(jrows[step]["hm_matrix"], k_jsd, "jsd")
            mselected = top_k_at_position(mrows[step]["hm_matrix"], k_margin, "margin")
            union = {(x["layer"], x["head"]) for x in jselected + mselected}

            prefix = clean_prefix
            if step:
                generated = torch.tensor([trace[:step]], dtype=prefix.dtype, device=device)
                prefix = torch.cat([prefix, generated], dim=1)
            with torch.no_grad():
                _, cache = model.run_with_cache(prefix[:, -CTX:])
            vectors = {
                (layer, head): cache["z", layer][0, -1, head, :].detach().clone()
                for layer, head in union
            }
            del cache

            for item in jselected:
                item["vector"] = vectors[(item["layer"], item["head"])]
            for item in mselected:
                item["vector"] = vectors[(item["layer"], item["head"])]
            with torch.no_grad():
                jpatched = model.run_with_hooks(
                    corrupted, fwd_hooks=joint_patch_hooks(jselected), return_type="logits"
                )[0, -1, :]
                mpatched = model.run_with_hooks(
                    corrupted, fwd_hooks=joint_patch_hooks(mselected), return_type="logits"
                )[0, -1, :]
            jscore = float(make_jsd_metric(nocot_logits)(clean_logits)(jpatched).item())
            mscore = float(margin_recovery_ratio(clean_logits, nocot_logits, mpatched).item())

            item = {
                "step": step,
                "relative_position": (p_index - 1) / max(1, len(valid_steps) - 1),
                "token_str": jrows[step].get("token_str", ""),
                "pos_tag": jrows[step].get("pos_tag", "UNK"),
                "jsd_k": k_jsd,
                "jsd_score": jscore,
                "jsd_heads": [{k: v for k, v in x.items() if k != "vector"} for x in jselected],
                "mrr_k": k_margin,
                "mrr_score": mscore,
                "mrr_heads": [{k: v for k, v in x.items() if k != "vector"} for x in mselected],
            }
            per_position.append(item)
            position_by_step[step] = item
            if p_index % 25 == 0 or p_index == len(valid_steps):
                print(f"[{q_index}/64] {qid}: scored {p_index}/{len(valid_steps)} CoT positions", flush=True)

        def best_result(metric, want_low):
            key = "jsd_score" if metric == "jsd" else "mrr_score"
            return min(per_position, key=lambda x: x[key]) if want_low else max(per_position, key=lambda x: x[key])

        best_jsd = best_result("jsd", True)
        best_mrr = best_result("margin", False)
        def position_ref(step):
            return position_by_step[step]

        record = {
            "example_id": qid,
            "skipped": False,
            "n_cot_positions_scanned": len(valid_steps),
            "k_jsd": k_jsd,
            "k_mrr": k_margin,
            "normal_jsd": float(jref["metrics"]["final_jsd_score"]),
            "normal_mrr": float(mref["metrics"]["recovery_score"]),
            "position_baselines": {
                name: {
                    "step": step,
                    "token_str": position_ref(step)["token_str"],
                    "pos_tag": position_ref(step)["pos_tag"],
                    "jsd_score": position_ref(step)["jsd_score"],
                    "mrr_score": position_ref(step)["mrr_score"],
                }
                for name, step in selected_steps.items()
            },
            "best_scan_jsd": {
                "step": best_jsd["step"], "token_str": best_jsd["token_str"],
                "pos_tag": best_jsd["pos_tag"], "score": best_jsd["jsd_score"]
            },
            "best_scan_mrr": {
                "step": best_mrr["step"], "token_str": best_mrr["token_str"],
                "pos_tag": best_mrr["pos_tag"], "score": best_mrr["mrr_score"]
            },
            "positions": per_position,
        }
        with checkpoint.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        done[qid] = record
        records.append(record)
        print(
            f"[{q_index}/64] {qid}: scanned={len(valid_steps)}, "
            f"best JSD={best_jsd['jsd_score']:.4f}@{best_jsd['step']}, "
            f"best MRR={best_mrr['mrr_score']:.4f}@{best_mrr['step']}",
            flush=True,
        )

    all_records = [done[qid] for qid in example_ids if qid in done]
    json_path = out_dir / f"{MODEL_KEY}_svamp_position_sweep.json"
    positions_path = out_dir / f"{MODEL_KEY}_svamp_position_sweep_positions.csv"
    summary_path = out_dir / f"{MODEL_KEY}_svamp_position_sweep_summary.csv"
    json_path.write_text(json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8")

    flat_rows = []
    summary_rows = []
    for record in all_records:
        if record.get("skipped"):
            continue
        for position in record["positions"]:
            flat_rows.append({"example_id": record["example_id"], **{
                k: v for k, v in position.items() if not k.endswith("_heads")
            }})
        for metric, normal_key, score_key, best_key in (
            ("jsd", "normal_jsd", "jsd_score", "best_scan_jsd"),
            ("margin", "normal_mrr", "mrr_score", "best_scan_mrr"),
        ):
            best = record[best_key]
            row = {
                "example_id": record["example_id"],
                "metric": metric,
                "k": record["k_jsd"] if metric == "jsd" else record["k_mrr"],
                "normal_score": record[normal_key],
                "scan_best_score": best["score"],
                "scan_best_step": best["step"],
                "scan_best_token": best["token_str"],
                "scan_best_pos": best["pos_tag"],
            }
            for baseline, info in record["position_baselines"].items():
                row[f"{baseline}_step"] = info["step"]
                row[f"{baseline}_score"] = info[score_key]
            summary_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(positions_path, index=False)
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Saved {json_path}\nSaved {positions_path}\nSaved {summary_path}")


if __name__ == "__main__":
    main()
