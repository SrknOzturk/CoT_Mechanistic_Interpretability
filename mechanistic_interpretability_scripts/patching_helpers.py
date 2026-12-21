"""Shared helpers for activation patching experiments."""

import math
from collections import defaultdict
import torch

from run_svamp_position_sweep_qwen import (
    CTX, MODEL_KEY, REPO, get_task, get_template, joint_patch_hooks, load_json,
    load_model, make_jsd_metric, margin_recovery_ratio,
)

METRICS = {"JSD": ("jsd", "final_jsd_score"), "MRR": ("margin", "recovery_score")}
N_QUESTIONS = 64

def select_heads(record, metric):
    """Recover the source step of each saved POS candidate, then resolve overlap."""
    results = record["patching_results"]
    by_pos = defaultdict(list)
    for row in results["token_level"]:
        by_pos[row["pos_tag"]].append(row)

    winners = {}
    for pos_tag, category in results["category_level"].items():
        candidates = category["top_heads"]
        if len(candidates) > 3:
            raise ValueError(f"{record['example_id']} {pos_tag}: expected saved k=3 results")
        candidates = sorted(candidates, key=lambda head: head["score"], reverse=metric == "MRR")
        for rank, head in enumerate(candidates, 1):
            layer, index, score = int(head["layer"]), int(head["head"]), float(head["score"])
            if not math.isfinite(score):
                raise ValueError(f"{record['example_id']} {pos_tag}: nonfinite score")
            source_steps = [
                int(row["step"])
                for row in by_pos[pos_tag]
                if float(row["hm_matrix"][layer][index]) == score
            ]
            if not source_steps:
                raise ValueError(
                    f"{record['example_id']} {metric} {pos_tag} L{layer}H{index}: "
                    "saved category score does not match any source position"
                )
            unit = (layer, index)
            previous = winners.get(unit)
            quality = -score if metric == "JSD" else score
            if previous is None or quality > previous[0]:
                winners[unit] = (quality, {
                    "pos_tag": pos_tag, "rank": rank, "layer": layer, "head": index,
                    "step": min(source_steps), "score": score,
                })
    return [entry for _, entry in winners.values()]


def capture_vectors(model, prefix, trace, selections):
    """Read only hook_z activations at the saved positions."""
    wanted = defaultdict(set)
    for entries in selections.values():
        for entry in entries:
            wanted[entry["step"]].add((entry["layer"], entry["head"]))
    tokens = torch.cat((prefix, prefix.new_tensor([trace])), dim=1)

    def capture(context, locations):
        layers = {layer for _, layer, _ in locations}
        names = {f"blocks.{layer}.attn.hook_z" for layer in layers}
        _, cache = model.run_with_cache(context, names_filter=names.__contains__, return_type=None)
        return {
            (step, layer, head): cache["z", layer][0, position, head, :].float().cpu().clone()
            for (step, layer, head), position in locations.items()
        }

    # Causal attention makes earlier states available in a single forward pass
    # as long as every requested prefix fits the original context window.
    last = prefix.shape[1] + max(wanted)
    if last <= CTX:
        return capture(tokens[:, :last], {
            (step, layer, head): prefix.shape[1] - 1 + step
            for step, units in wanted.items() for layer, head in units
        })
    vectors = {}
    for step, units in wanted.items():
        end = prefix.shape[1] + step
        vectors.update(capture(tokens[:, max(0, end - CTX):end], {
            (step, layer, head): -1 for layer, head in units
        }))
    return vectors


def clean_reference(model, tokens, task):
    """Score the answer after the recorded trigger and any standalone whitespace."""
    if not task.ends_reasoning(model.to_string(tokens)[0]):
        raise ValueError("Saved token prefix does not end at the SVAMP answer trigger")
    for _ in range(9):
        logits = model(tokens[:, -CTX:])[0, -1, :]
        next_id = logits.argmax().reshape(1, 1)
        if model.to_string(next_id)[0].strip(" "):
            return logits
        tokens = torch.cat((tokens, next_id), dim=1)
    raise ValueError("Could not reach a non-whitespace answer token")

