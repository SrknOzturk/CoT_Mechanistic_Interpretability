"""Recover new-policy head selections from saved token-level patching scores."""

import math
from collections import defaultdict

from src.cot_positions import POSITION_POLICY, cot_steps_before_answer


def eligible_token_rows(record, trigger):
    rows = record["patching_results"]["token_level"]
    steps = [int(row["step"]) for row in rows]
    if not rows or steps != list(range(len(rows))):
        raise ValueError("Legacy token records must contain contiguous steps starting at zero")
    pieces = [str(row["token_str"]) for row in rows[1:]]
    try:
        valid = cot_steps_before_answer(pieces, trigger)
        boundary = "complete_trigger"
    except ValueError as exc:
        # Some old runs stopped storing heatmaps immediately before the final
        # trigger token. Accept only the verified, whole-word 'The answer' tail.
        joined = " ".join(piece.strip() for piece in pieces if piece.strip())
        if trigger.strip() != "The answer is" or not joined.endswith("The answer"):
            raise ValueError("Cannot identify the answer-trigger boundary in saved tokens") from exc
        valid = cot_steps_before_answer(pieces + ["is"], trigger)
        boundary = "saved_trigger_prefix"
    return [rows[step] for step in valid], boundary


def select_legacy_heads(record, trigger, metric, k):
    if metric not in ("jsd", "margin") or k < 1:
        raise ValueError("Expected metric jsd or margin and a positive k")
    rows, boundary = eligible_token_rows(record, trigger)
    by_pos = defaultdict(dict)
    shape = None
    for row in rows:
        matrix = row["hm_matrix"]
        if not matrix or not matrix[0] or any(len(layer) != len(matrix[0]) for layer in matrix):
            raise ValueError("Invalid heatmap shape")
        current_shape = (len(matrix), len(matrix[0]))
        if shape is not None and shape != current_shape:
            raise ValueError("Inconsistent heatmap shapes")
        shape = current_shape
        label = row["pos_tag"]
        for layer, values in enumerate(matrix):
            for head, value in enumerate(values):
                score = float(value)
                if not math.isfinite(score):
                    raise ValueError("Nonfinite heatmap score")
                key = (layer, head)
                previous = by_pos[label].get(key)
                better = previous is None or (score < previous["score"] if metric == "jsd"
                                               else score > previous["score"])
                if better:
                    by_pos[label][key] = {"layer": layer, "head": head, "score": score,
                                          "step": int(row["step"]), "pos_label": label}
    categories, merged = {}, {}
    for label, candidates in by_pos.items():
        ordered = sorted(candidates.values(), key=lambda item: item["score"],
                         reverse=metric == "margin")[:k]
        categories[label] = {"top_heads": ordered}
        for item in ordered:
            key = (item["layer"], item["head"])
            old = merged.get(key)
            if old is None or (item["score"] < old["score"] if metric == "jsd"
                               else item["score"] > old["score"]):
                merged[key] = item
    selected = [{**item, "patch_score": item["score"]} for item in merged.values()]
    return {
        "example_id": record["example_id"], "skipped": False,
        "position_policy": POSITION_POLICY, "selection_only": True,
        "source_boundary": boundary, "heads_per_pos": k,
        "patching_results": {"token_level": rows, "category_level": categories,
                             "final_multi_head": {"num_heads_patched": len(selected),
                                                  "selected_heads": selected}},
    }
