"""Select the best single CoT position's joint top-K head set per metric."""
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from src.metrics import make_jsd_metric, margin_recovery_ratio
from src.tasks import AnswerTriggerNotFound, get_task
from src.templates import get_template, make_nocot_prompt_from_row
from src.utils import generate_full_answer_and_get_logits


def run_best_position_selection(model, dataset, template_name, data_path,
                                jsd_path, margin_path, output_dir, max_steps=256,
                                fresh=False):
    experiment_t0 = time.perf_counter()
    task, template = get_task(dataset), get_template(template_name)
    frame = __import__("pandas").read_json(data_path)
    frame[task.id_column] = frame[task.id_column].astype(str)
    frame = frame.set_index(task.id_column, verify_integrity=True)
    refs = {"jsd": json.loads(Path(jsd_path).read_text(encoding="utf-8")),
            "margin": json.loads(Path(margin_path).read_text(encoding="utf-8"))}
    by_id = {m: {str(r["example_id"]): r for r in rows} for m, rows in refs.items()}
    ids = list(by_id["jsd"])
    if set(ids) != set(by_id["margin"]):
        raise ValueError("Normal JSD/MRR files have different question IDs")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "best_position_selection.checkpoint.jsonl"
    if fresh and checkpoint.exists():
        checkpoint.unlink()
    exports = {"jsd": [], "margin": []}
    done = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                done[str(record["example_id"])] = record
    device = next(model.parameters()).device

    for qid in ids:
        if qid in done:
            cached = done[qid]
            exports["jsd"].append(cached["jsd"])
            exports["margin"].append(cached["margin"])
            print(f"[best-position] {qid}: checkpoint loaded", flush=True)
            continue
        row = frame.loc[qid]
        source_rows = {m: by_id[m][qid]["patching_results"]["token_level"] for m in exports}
        prompt = str(row[template.cot_col])
        try:
            _, clean_logits, trace = generate_full_answer_and_get_logits(
                model, prompt, max_new_tokens=max_steps, task=task,
                return_generation_trace=True)
        except AnswerTriggerNotFound as exc:
            for metric in exports:
                exports[metric].append({"example_id": qid, "skipped": True, "skip_reason": str(exc)})
            entry = {"example_id": qid, "jsd": exports["jsd"][-1], "margin": exports["margin"][-1]}
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            continue
        prefix = model.to_tokens(prompt, prepend_bos=True).to(device)
        corrupted = model.to_tokens(make_nocot_prompt_from_row(row, template, task))[:, -2048:].to(device)
        with torch.no_grad():
            nocot_logits = model(corrupted)[0, -1]
        metric_fn = {"jsd": make_jsd_metric(nocot_logits), "margin": None}
        candidates = {m: [] for m in exports}
        for token_row in source_rows["jsd"]:
            step = int(token_row["step"])
            if step >= len(trace) + 1:
                continue
            if step and int(token_row["token_id"]) != int(trace[step - 1]):
                raise ValueError(f"{qid}: normal CoT trace mismatch at step {step}")
            for metric in exports:
                matching = next((x for x in source_rows[metric] if int(x["step"]) == step), None)
                if matching is None:
                    continue
                heat = torch.as_tensor(matching["hm_matrix"], dtype=torch.float32)
                k = int(by_id[metric][qid]["patching_results"]["final_multi_head"]["num_heads_patched"])
                vals, inds = torch.topk(heat.flatten(), min(k, heat.numel()), largest=(metric == "margin"))
                source = torch.cat([prefix, prefix.new_tensor([trace[:step]])], dim=1) if step else prefix
                names = {f"blocks.{int(i)//model.cfg.n_heads}.attn.hook_z" for i in inds}
                _, cache = model.run_with_cache(source[:, -2048:], names_filter=names.__contains__, return_type=None)
                selected = []
                for score, index in zip(vals, inds):
                    layer, head = divmod(int(index), model.cfg.n_heads)
                    vec = cache["z", layer][0, -1, head].detach().clone()
                    selected.append({"layer": layer, "head": head, "step": step,
                                     "pos_label": matching.get("pos_tag", "UNK"),
                                     "patch_score": float(score), "vec": vec})
                hooks = []
                grouped = defaultdict(list)
                for item in selected:
                    grouped[item["layer"]].append(item)
                for layer, items in grouped.items():
                    def hook(z, _hook, items=items):
                        z = z.clone()
                        for item in items:
                            z[:, -1, item["head"], :] = item["vec"].to(z.device, z.dtype)
                        return z
                    hooks.append((f"blocks.{layer}.attn.hook_z", hook))
                with torch.no_grad():
                    patched = model.run_with_hooks(corrupted, fwd_hooks=hooks, return_type="logits")[0, -1]
                score = (margin_recovery_ratio(clean_logits, nocot_logits, patched).item()
                         if metric == "margin" else metric_fn[metric](clean_logits)(patched).item())
                candidates[metric].append((score, selected))
                del cache
        for metric in exports:
            want_min = metric == "jsd"
            best_score, best_heads = (min if want_min else max)(candidates[metric], key=lambda x: x[0])
            exports[metric].append({"example_id": qid, "skipped": False,
                "metrics": {"best_position_score": best_score},
                "patching_results": {"final_multi_head": {"num_heads_patched": len(best_heads),
                    "selected_heads": [{k: v for k, v in h.items() if k != "vec"} for h in best_heads]}}})
        entry = {"example_id": qid, "jsd": exports["jsd"][-1], "margin": exports["margin"][-1]}
        with checkpoint.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"[best-position] {qid}: saved checkpoint", flush=True)
    elapsed = round(time.perf_counter() - experiment_t0, 3)
    for metric, records in exports.items():
        for record in records:
            record["experiment_elapsed_seconds"] = elapsed
        (output_dir / f"best_position_{metric}.json").write_text(
            json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return {m: rs for m, rs in exports.items()}
