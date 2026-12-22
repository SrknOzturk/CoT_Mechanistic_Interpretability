"""
experiments/run_patching.py

Executes the main Sequential Multi-Head Patching experiments:
1. Normal Patching (Margin)
2. Cross Patching (Margin)
3. Normal Patching (JSD)
4. Cross Patching (JSD)
5. Random Patching Control (Margin)
6. Random Patching Control (JSD)
"""

import sys
import os
import json
import zlib
from collections import defaultdict

import torch
import torch.nn.functional as F
import pandas as pd
import nltk
from tqdm.auto import tqdm

# Add the root project directory to sys.path so we can import from src/
# insert(0), not append: an unrelated `src` package exists in site-packages and
# shadows this project's `src` when the repo root is only appended.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import (
    load_model,
    generate_full_answer_and_get_logits,
    generate_till_answer,
    _merge_top_heads_for_pos_margin_ratio,
    _merge_top_heads_for_pos_jsd
)
from src.metrics import (
    make_margin_recovery_ratio_metric,
    make_jsd_metric,
    margin_recovery_ratio
)
from src.tasks import TASKS, AnswerTriggerNotFound, get_task
from src.templates import DEFAULT_TEMPLATE, TEMPLATES, get_template
from src.patching import patch_attn_head_out_last_pos, patch_mlp_out_last_pos
from src.patching_pipelines import patching_pipeline
from src.cot_positions import POSITION_POLICY, cot_steps_before_answer


# =============================================================================
# 1. Normal Patching Functions
# =============================================================================

def multi_head_patching_with_margin_difference(
    df,
    model,
    id_column="ID", 
    ctx=1024,
    margin_ratio_heads_per_pos=3,
    max_generation_steps=256,
    output_json_path="multi_head_patching_with_margin_results.json",
    seed=42,
    task=None,
    template=None,
    decoding=None,
):
    """
    Performs the multi-head patching experiment for each example in the given DataFrame.
    Saves full hm_ld matrices, probabilities, token IDs, and all main metrics to a 
    hierarchically structured JSON file.
    """
    task = task or get_task()
    template = template or get_template()
    metric_factory = make_margin_recovery_ratio_metric
    device = next(model.parameters()).device
    json_export_data = [] 

    try:
        nltk.data.find('taggers/averaged_perceptron_tagger')
    except LookupError:
        nltk.download('averaged_perceptron_tagger', quiet=True)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing Examples (Margin)"):
        example_id = row[id_column]
        cot_prompt_for_reference = row[template.cot_col]
        cot_prompt_for_patching = row[template.cot_col]
        no_cot_prompt = row[template.nocot_col]
        no_cot_prompt_last_token = no_cot_prompt + template.corrupt_suffix

        full_answer_text, clean_reference_logits = generate_full_answer_and_get_logits(
            model, cot_prompt_for_reference, max_new_tokens=max_generation_steps,
            task=task, decoding=decoding
        )
        t_true = int(clean_reference_logits.argmax(dim=-1).item())

        corrupted_tokens = model.to_tokens(no_cot_prompt_last_token)[:, -ctx:].to(device)
        with torch.no_grad():
            corrupted_logits = model(corrupted_tokens)
            no_cot_logits = corrupted_logits[0, -1, :]

        no_cot_t_true_logit = no_cot_logits[t_true].item()
        no_cot_probs = F.softmax(no_cot_logits, dim=-1)
        no_cot_t_true_prob = no_cot_probs[t_true].item()

        active_metric_factory = metric_factory(no_cot_logits)

        prompt_ld = cot_prompt_for_patching
        best_head_by_pos_normal_ld = {}
        pos_hm_matrices = defaultdict(list)
        step = 0
        token_level_results = []

        while not task.ends_reasoning(prompt_ld) and step < max_generation_steps:
            hm_ld = patching_pipeline(
                model,
                prompt_ld,
                no_cot_prompt_last_token,
                metric=active_metric_factory,
                patching_function=patch_attn_head_out_last_pos,
                clean_reference_logits=clean_reference_logits,
            )

            prompt_tokens_ld = model.to_tokens(prompt_ld)
            last_token_id = prompt_tokens_ld[0, -1].item()
            last_token_str_ld = model.to_string(prompt_tokens_ld[:, -1:])[0].strip()

            pos_tagged_ld = nltk.pos_tag([last_token_str_ld] if last_token_str_ld else ["."])
            pos_label_ld = pos_tagged_ld[0][1] if pos_tagged_ld else "UNK"

            clean_tokens_ld = model.to_tokens(prompt_ld)[:, -ctx:].to(device)
            with torch.no_grad():
                _, clean_cache_ld = model.run_with_cache(clean_tokens_ld)

            hm_ld_cpu = hm_ld.detach().cpu()
            pos_hm_matrices[pos_label_ld].append(hm_ld_cpu)

            nh = model.cfg.n_heads
            prev_ld = best_head_by_pos_normal_ld.get(pos_label_ld, [])
            best_head_by_pos_normal_ld[pos_label_ld] = _merge_top_heads_for_pos_margin_ratio(
                prev_ld, hm_ld, clean_cache_ld, nh, margin_ratio_heads_per_pos
            )

            flat_hm = hm_ld.flatten()
            top_k = min(margin_ratio_heads_per_pos, flat_hm.numel())
            topk_vals, topk_indices = torch.topk(flat_hm, top_k)

            step_top_heads = []
            for val, idx in zip(topk_vals, topk_indices):
                l, h = divmod(idx.item(), nh)
                step_top_heads.append({"layer": l, "head": h, "score": float(val.item())})

            token_level_results.append({
                "step": step,
                "token_str": last_token_str_ld,
                "token_id": last_token_id,
                "pos_tag": pos_label_ld,
                "top_heads": step_top_heads,
                "hm_matrix": hm_ld_cpu.tolist()
            })

            _, prompt_ld = generate_till_answer(model, prompt_ld, max_new_tokens=1, task=task,
                                                decoding=decoding)
            step += 1

        merged_ld_norm = {}
        for label, entries in best_head_by_pos_normal_ld.items():
            for info in entries:
                key = (info["layer"], info["head"])
                if (key not in merged_ld_norm) or (info["score"] > merged_ld_norm[key]["score"]):
                    merged_ld_norm[key] = {**info, "label": label}

        category_level_results = {}
        for pos_label, entries in best_head_by_pos_normal_ld.items():
            stacked_hms = torch.stack(pos_hm_matrices[pos_label])
            aggregated_hm_matrix = torch.mean(stacked_hms, dim=0)
            category_level_results[pos_label] = {
                "top_heads": [{"layer": info["layer"], "head": info["head"], "score": float(info["score"])} for info in entries],
                "aggregated_hm_matrix": aggregated_hm_matrix.tolist()
            }

        layer_to_specs = defaultdict(list)
        for (layer, head), info in merged_ld_norm.items():
            layer_to_specs[layer].append({"head": head, "vec": info["vec"]})

        def make_hook(specs):
            def hook_fn(value, hook):
                v = value.clone()
                last_pos = v.shape[1] - 1
                for spec in specs:
                    v[:, last_pos, spec["head"], :] = spec["vec"].to(v.device, v.dtype)
                return v
            return hook_fn

        hooks = []
        for layer, specs in layer_to_specs.items():
            hooks.append((f"blocks.{layer}.attn.hook_z", make_hook(specs)))

        with torch.no_grad():
            patched_logits_full = model.run_with_hooks(corrupted_tokens, fwd_hooks=hooks, return_type="logits")
        patched_logits = patched_logits_full[0, -1, :]

        patched_t_true_logit = patched_logits[t_true].item()
        logit_increase = patched_t_true_logit - no_cot_t_true_logit

        patched_probs = F.softmax(patched_logits, dim=-1)
        patched_t_true_prob = patched_probs[t_true].item()
        prob_increase = patched_t_true_prob - no_cot_t_true_prob

        recovery_score = margin_recovery_ratio(clean_reference_logits, no_cot_logits, patched_logits).item()

        selected_heads_info = [
            {"layer": layer, "head": head, "pos_label": info["label"], "patch_score": float(info["score"])}
            for (layer, head), info in merged_ld_norm.items()
        ]

        nested_json_record = {
            "example_id": example_id,
            "t_true_token_id": t_true,
            "metrics": {
                "no_cot_logit": no_cot_t_true_logit,
                "patched_logit": patched_t_true_logit,
                "logit_increase": logit_increase,
                "no_cot_prob": no_cot_t_true_prob,
                "patched_prob": patched_t_true_prob,
                "prob_increase": prob_increase,
                "recovery_score": recovery_score
            },
            "patching_results": {
                "token_level": token_level_results,
                "category_level": category_level_results,
                "final_multi_head": {
                    "num_heads_patched": len(selected_heads_info),
                    "selected_heads": selected_heads_info
                }
            }
        }
        json_export_data.append(nested_json_record)
        tqdm.write(f"-> Target ID: {example_id} | Logit Inc: {logit_increase:.4f} | Prob Inc: {prob_increase:.4f} | Rec: {recovery_score:.4f}")

    if output_json_path:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(json_export_data, f, indent=4, ensure_ascii=False)

    return json_export_data


def multi_head_patching_with_jsd_metric(
    df,
    model,
    id_column="ID",
    ctx=1024,
    jsd_heads_per_pos=3,
    max_generation_steps=256,
    output_json_path="multi_head_patching_with_jsd_results.json",
    seed=42,
    task=None,
    template=None,
    decoding=None,
):
    """
    Performs the multi-head patching experiment specifically for the JSD metric.
    Since JSD measures divergence, LOWER scores (closer to 0) are better.
    """
    task = task or get_task()
    template = template or get_template()
    metric_factory = make_jsd_metric 
    device = next(model.parameters()).device
    json_export_data = []

    try:
        nltk.data.find('taggers/averaged_perceptron_tagger')
    except LookupError:
        nltk.download('averaged_perceptron_tagger', quiet=True)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing Examples (JSD)"):
        example_id = row[id_column]
        cot_prompt_for_reference = row[template.cot_col]
        cot_prompt_for_patching = row[template.cot_col]
        no_cot_prompt = row[template.nocot_col]
        no_cot_prompt_last_token = no_cot_prompt + template.corrupt_suffix

        full_answer_text, clean_reference_logits = generate_full_answer_and_get_logits(
            model, cot_prompt_for_reference, max_new_tokens=max_generation_steps,
            task=task, decoding=decoding
        )
        t_true = int(clean_reference_logits.argmax(dim=-1).item())

        corrupted_tokens = model.to_tokens(no_cot_prompt_last_token)[:, -ctx:].to(device)
        with torch.no_grad():
            corrupted_logits = model(corrupted_tokens)
            no_cot_logits = corrupted_logits[0, -1, :]

        no_cot_t_true_logit = no_cot_logits[t_true].item()
        no_cot_probs = F.softmax(no_cot_logits, dim=-1)
        no_cot_t_true_prob = no_cot_probs[t_true].item()

        active_metric_factory = metric_factory(no_cot_logits)

        prompt_ld = cot_prompt_for_patching
        best_head_by_pos_normal_ld = {}
        pos_hm_matrices = defaultdict(list)
        step = 0
        token_level_results = []

        while not task.ends_reasoning(prompt_ld) and step < max_generation_steps:
            hm_ld = patching_pipeline(
                model,
                prompt_ld,
                no_cot_prompt_last_token,
                metric=active_metric_factory,
                patching_function=patch_attn_head_out_last_pos,
                clean_reference_logits=clean_reference_logits,
            )

            prompt_tokens_ld = model.to_tokens(prompt_ld)
            last_token_id = prompt_tokens_ld[0, -1].item()
            last_token_str_ld = model.to_string(prompt_tokens_ld[:, -1:])[0].strip()

            pos_tagged_ld = nltk.pos_tag([last_token_str_ld] if last_token_str_ld else ["."])
            pos_label_ld = pos_tagged_ld[0][1] if pos_tagged_ld else "UNK"

            clean_tokens_ld = model.to_tokens(prompt_ld)[:, -ctx:].to(device)
            with torch.no_grad():
                _, clean_cache_ld = model.run_with_cache(clean_tokens_ld)

            hm_ld_cpu = hm_ld.detach().cpu()
            pos_hm_matrices[pos_label_ld].append(hm_ld_cpu)

            nh = model.cfg.n_heads
            prev_ld = best_head_by_pos_normal_ld.get(pos_label_ld, [])

            # Select minimum values suitable for JSD
            best_head_by_pos_normal_ld[pos_label_ld] = _merge_top_heads_for_pos_jsd(
                prev_ld, hm_ld, clean_cache_ld, nh, jsd_heads_per_pos
            )

            flat_hm = hm_ld.flatten()
            top_k = min(jsd_heads_per_pos, flat_hm.numel())

            # Retrieve lowest values for JSD (largest=False)
            topk_vals, topk_indices = torch.topk(flat_hm, top_k, largest=False)

            step_top_heads = []
            for val, idx in zip(topk_vals, topk_indices):
                l, h = divmod(idx.item(), nh)
                step_top_heads.append({"layer": l, "head": h, "score": float(val.item())})

            token_level_results.append({
                "step": step,
                "token_str": last_token_str_ld,
                "token_id": last_token_id,
                "pos_tag": pos_label_ld,
                "top_heads": step_top_heads,
                "hm_matrix": hm_ld_cpu.tolist()
            })

            _, prompt_ld = generate_till_answer(model, prompt_ld, max_new_tokens=1, task=task,
                                                decoding=decoding)
            step += 1

        merged_ld_norm = {}
        for label, entries in best_head_by_pos_normal_ld.items():
            for info in entries:
                key = (info["layer"], info["head"])
                # Save the head if we found a lower (<) JSD score
                if (key not in merged_ld_norm) or (info["score"] < merged_ld_norm[key]["score"]):
                    merged_ld_norm[key] = {**info, "label": label}

        category_level_results = {}
        for pos_label, entries in best_head_by_pos_normal_ld.items():
            stacked_hms = torch.stack(pos_hm_matrices[pos_label])
            aggregated_hm_matrix = torch.mean(stacked_hms, dim=0)
            category_level_results[pos_label] = {
                "top_heads": [{"layer": info["layer"], "head": info["head"], "score": float(info["score"])} for info in entries],
                "aggregated_hm_matrix": aggregated_hm_matrix.tolist()
            }

        layer_to_specs = defaultdict(list)
        for (layer, head), info in merged_ld_norm.items():
            layer_to_specs[layer].append({"head": head, "vec": info["vec"]})

        def make_hook(specs):
            def hook_fn(value, hook):
                v = value.clone()
                last_pos = v.shape[1] - 1
                for spec in specs:
                    v[:, last_pos, spec["head"], :] = spec["vec"].to(v.device, v.dtype)
                return v
            return hook_fn

        hooks = []
        for layer, specs in layer_to_specs.items():
            hooks.append((f"blocks.{layer}.attn.hook_z", make_hook(specs)))

        with torch.no_grad():
            patched_logits_full = model.run_with_hooks(corrupted_tokens, fwd_hooks=hooks, return_type="logits")
        patched_logits = patched_logits_full[0, -1, :]

        patched_t_true_logit = patched_logits[t_true].item()
        logit_increase = patched_t_true_logit - no_cot_t_true_logit

        patched_probs = F.softmax(patched_logits, dim=-1)
        patched_t_true_prob = patched_probs[t_true].item()
        prob_increase = patched_t_true_prob - no_cot_t_true_prob

        # Calculate Final JSD score instead of recovery score
        final_jsd_score = active_metric_factory(clean_reference_logits)(patched_logits).item()

        selected_heads_info = [
            {"layer": layer, "head": head, "pos_label": info["label"], "patch_score": float(info["score"])}
            for (layer, head), info in merged_ld_norm.items()
        ]

        nested_json_record = {
            "example_id": example_id,
            "t_true_token_id": t_true,
            "metrics": {
                "no_cot_logit": no_cot_t_true_logit,
                "patched_logit": patched_t_true_logit,
                "logit_increase": logit_increase,
                "no_cot_prob": no_cot_t_true_prob,
                "patched_prob": patched_t_true_prob,
                "prob_increase": prob_increase,
                "final_jsd_score": final_jsd_score
            },
            "patching_results": {
                "token_level": token_level_results,
                "category_level": category_level_results,
                "final_multi_head": {
                    "num_heads_patched": len(selected_heads_info),
                    "selected_heads": selected_heads_info
                }
            }
        }
        json_export_data.append(nested_json_record)
        tqdm.write(f"-> Target ID: {example_id} | Prob Inc: {prob_increase:.4f} | Final JSD: {final_jsd_score:.4f}")

    if output_json_path:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(json_export_data, f, indent=4, ensure_ascii=False)

    return json_export_data


# =============================================================================
# 2. Cross Patching Functions
# =============================================================================

def multi_head_cross_patching_with_margin_metric(
    df,
    model,
    id_column="ID", 
    ctx=1024,
    margin_ratio_heads_per_pos=3,
    max_generation_steps=256,
    output_json_path="multi_head_cross_patching_with_margin_results.json",
    seed=42,
    task=None,
    template=None,
    decoding=None,
):
    """
    Performs the multi-head cross-patching experiment.
    - Reference CoT from current row.
    - Random CoT from a DIFFERENT row (based on ID) patched into the No-CoT prompt.
    """
    task = task or get_task()
    template = template or get_template()
    device = next(model.parameters()).device
    json_export_data = []
    metric_factory = make_margin_recovery_ratio_metric
    
    try:
        nltk.data.find('taggers/averaged_perceptron_tagger')
    except LookupError:
        nltk.download('averaged_perceptron_tagger', quiet=True)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Cross Patching (Margin)"):
        example_id = row[id_column]
        cot_prompt_for_reference = row[template.cot_col]
        no_cot_prompt = row[template.nocot_col]

        available_rows = df[df[id_column] != example_id]
        if available_rows.empty:
            raise ValueError("DataFrame needs at least 2 different IDs to perform cross-patching.")

        # deterministic per (seed, example): this draw used to be unseeded,
        # making the cross-patching control irreproducible across runs.
        donor_seed = (seed + zlib.crc32(str(example_id).encode())) % (2 ** 31 - 1)
        random_row = available_rows.sample(n=1, random_state=donor_seed).iloc[0]
        random_cot_prompt_for_patching = random_row[template.cot_col]
        random_source_id = random_row[id_column]

        no_cot_prompt_last_token = no_cot_prompt + template.corrupt_suffix

        full_answer_text, clean_reference_logits = generate_full_answer_and_get_logits(
            model, cot_prompt_for_reference, max_new_tokens=max_generation_steps,
            task=task, decoding=decoding
        )
        t_true = int(clean_reference_logits.argmax(dim=-1).item())

        corrupted_tokens = model.to_tokens(no_cot_prompt_last_token)[:, -ctx:].to(device)
        with torch.no_grad():
            corrupted_logits = model(corrupted_tokens)
            no_cot_logits = corrupted_logits[0, -1, :]

        no_cot_t_true_logit = no_cot_logits[t_true].item()
        no_cot_probs = F.softmax(no_cot_logits, dim=-1)
        no_cot_t_true_prob = no_cot_probs[t_true].item()

        active_metric_factory = metric_factory(no_cot_logits)

        # PATCHING LOOP
        prompt_ld = random_cot_prompt_for_patching
        best_head_by_pos_normal_ld = {}
        pos_hm_matrices = defaultdict(list)
        step = 0
        token_level_results = []

        while not task.ends_reasoning(prompt_ld) and step < max_generation_steps:
            hm_ld = patching_pipeline(
                model,
                prompt_ld,
                no_cot_prompt_last_token,
                metric=active_metric_factory,
                patching_function=patch_attn_head_out_last_pos,
                clean_reference_logits=clean_reference_logits,
            )

            prompt_tokens_ld = model.to_tokens(prompt_ld)
            last_token_id = prompt_tokens_ld[0, -1].item()
            last_token_str_ld = model.to_string(prompt_tokens_ld[:, -1:])[0].strip()

            pos_tagged_ld = nltk.pos_tag([last_token_str_ld] if last_token_str_ld else ["."])
            pos_label_ld = pos_tagged_ld[0][1] if pos_tagged_ld else "UNK"

            clean_tokens_ld = model.to_tokens(prompt_ld)[:, -ctx:].to(device)
            with torch.no_grad():
                _, clean_cache_ld = model.run_with_cache(clean_tokens_ld)

            hm_ld_cpu = hm_ld.detach().cpu()
            pos_hm_matrices[pos_label_ld].append(hm_ld_cpu)

            nh = model.cfg.n_heads
            prev_ld = best_head_by_pos_normal_ld.get(pos_label_ld, [])
            best_head_by_pos_normal_ld[pos_label_ld] = _merge_top_heads_for_pos_margin_ratio(
                prev_ld, hm_ld, clean_cache_ld, nh, margin_ratio_heads_per_pos
            )

            flat_hm = hm_ld.flatten()
            top_k = min(margin_ratio_heads_per_pos, flat_hm.numel())
            topk_vals, topk_indices = torch.topk(flat_hm, top_k)

            step_top_heads = []
            for val, idx in zip(topk_vals, topk_indices):
                l, h = divmod(idx.item(), nh)
                step_top_heads.append({"layer": l, "head": h, "score": float(val.item())})

            token_level_results.append({
                "step": step,
                "token_str": last_token_str_ld,
                "token_id": last_token_id,
                "pos_tag": pos_label_ld,
                "top_heads": step_top_heads,
                "hm_matrix": hm_ld_cpu.tolist()
            })

            _, prompt_ld = generate_till_answer(model, prompt_ld, max_new_tokens=1, task=task,
                                                decoding=decoding)
            step += 1

        merged_ld_norm = {}
        for label, entries in best_head_by_pos_normal_ld.items():
            for info in entries:
                key = (info["layer"], info["head"])
                if (key not in merged_ld_norm) or (info["score"] > merged_ld_norm[key]["score"]):
                    merged_ld_norm[key] = {**info, "label": label}

        category_level_results = {}
        for pos_label, entries in best_head_by_pos_normal_ld.items():
            stacked_hms = torch.stack(pos_hm_matrices[pos_label])
            aggregated_hm_matrix = torch.mean(stacked_hms, dim=0)
            category_level_results[pos_label] = {
                "top_heads": [{"layer": info["layer"], "head": info["head"], "score": float(info["score"])} for info in entries],
                "aggregated_hm_matrix": aggregated_hm_matrix.tolist()
            }

        # APPLY MULTI-HEAD PATCHING
        layer_to_specs = defaultdict(list)
        for (layer, head), info in merged_ld_norm.items():
            layer_to_specs[layer].append({"head": head, "vec": info["vec"]})

        def make_hook(specs):
            def hook_fn(value, hook):
                v = value.clone()
                last_pos = v.shape[1] - 1
                for spec in specs:
                    v[:, last_pos, spec["head"], :] = spec["vec"].to(v.device, v.dtype)
                return v
            return hook_fn

        hooks = []
        for layer, specs in layer_to_specs.items():
            hooks.append((f"blocks.{layer}.attn.hook_z", make_hook(specs)))

        with torch.no_grad():
            patched_logits_full = model.run_with_hooks(corrupted_tokens, fwd_hooks=hooks, return_type="logits")
        patched_logits = patched_logits_full[0, -1, :]

        # METRICS
        patched_t_true_logit = patched_logits[t_true].item()
        logit_increase = patched_t_true_logit - no_cot_t_true_logit
        patched_probs = F.softmax(patched_logits, dim=-1)
        patched_t_true_prob = patched_probs[t_true].item()
        prob_increase = patched_t_true_prob - no_cot_t_true_prob
        recovery_score = margin_recovery_ratio(clean_reference_logits, no_cot_logits, patched_logits).item()

        selected_heads_info = [
            {"layer": layer, "head": head, "pos_label": info["label"], "patch_score": float(info["score"])}
            for (layer, head), info in merged_ld_norm.items()
        ]

        nested_json_record = {
            "example_id": example_id,
            "random_source_id": random_source_id,
            "t_true_token_id": t_true,
            "metrics": {
                "no_cot_logit": no_cot_t_true_logit,
                "patched_logit": patched_t_true_logit,
                "logit_increase": logit_increase,
                "no_cot_prob": no_cot_t_true_prob,
                "patched_prob": patched_t_true_prob,
                "prob_increase": prob_increase,
                "recovery_score": recovery_score
            },
            "patching_results": {
                "token_level": token_level_results,
                "category_level": category_level_results,
                "final_multi_head": {
                    "num_heads_patched": len(selected_heads_info),
                    "selected_heads": selected_heads_info
                }
            }
        }
        json_export_data.append(nested_json_record)
        tqdm.write(f"-> Target ID: {example_id} (Source: {random_source_id}) | Logit Inc: {logit_increase:.4f} | Rec: {recovery_score:.4f}")

    if output_json_path:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(json_export_data, f, indent=4, ensure_ascii=False)

    return json_export_data


def multi_head_cross_patching_with_jsd_metric(
    df,
    model,
    id_column="ID",
    ctx=1024,
    jsd_heads_per_pos=3,
    max_generation_steps=256,
    output_json_path="multi_head_cross_patching_with_jsd_results.json",
    seed=42,
    task=None,
    template=None,
    decoding=None,
):
    """
    Performs the multi-head cross-patching experiment specifically for the JSD metric.
    LOWER scores (closer to 0) are better.
    """
    task = task or get_task()
    template = template or get_template()
    device = next(model.parameters()).device
    json_export_data = []
    metric_factory = make_jsd_metric

    try:
        nltk.data.find('taggers/averaged_perceptron_tagger')
    except LookupError:
        nltk.download('averaged_perceptron_tagger', quiet=True)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Cross Patching (JSD)"):
        example_id = row[id_column]
        cot_prompt_for_reference = row[template.cot_col]
        no_cot_prompt = row[template.nocot_col]

        available_rows = df[df[id_column] != example_id]
        if available_rows.empty:
            raise ValueError("DataFrame needs at least 2 different IDs to perform cross-patching.")

        # deterministic per (seed, example): this draw used to be unseeded,
        # making the cross-patching control irreproducible across runs.
        donor_seed = (seed + zlib.crc32(str(example_id).encode())) % (2 ** 31 - 1)
        random_row = available_rows.sample(n=1, random_state=donor_seed).iloc[0]
        random_cot_prompt_for_patching = random_row[template.cot_col]
        random_source_id = random_row[id_column]

        no_cot_prompt_last_token = no_cot_prompt + template.corrupt_suffix

        full_answer_text, clean_reference_logits = generate_full_answer_and_get_logits(
            model, cot_prompt_for_reference, max_new_tokens=max_generation_steps,
            task=task, decoding=decoding
        )
        t_true = int(clean_reference_logits.argmax(dim=-1).item())

        corrupted_tokens = model.to_tokens(no_cot_prompt_last_token)[:, -ctx:].to(device)
        with torch.no_grad():
            corrupted_logits = model(corrupted_tokens)
            no_cot_logits = corrupted_logits[0, -1, :]

        no_cot_t_true_logit = no_cot_logits[t_true].item()
        no_cot_probs = F.softmax(no_cot_logits, dim=-1)
        no_cot_t_true_prob = no_cot_probs[t_true].item()

        active_metric_factory = metric_factory(no_cot_logits)

        prompt_ld = random_cot_prompt_for_patching
        best_head_by_pos_normal_ld = {}
        pos_hm_matrices = defaultdict(list)
        step = 0
        token_level_results = []

        while not task.ends_reasoning(prompt_ld) and step < max_generation_steps:
            hm_ld = patching_pipeline(
                model,
                prompt_ld,
                no_cot_prompt_last_token,
                metric=active_metric_factory,
                patching_function=patch_attn_head_out_last_pos,
                clean_reference_logits=clean_reference_logits,
            )

            prompt_tokens_ld = model.to_tokens(prompt_ld)
            last_token_id = prompt_tokens_ld[0, -1].item()
            last_token_str_ld = model.to_string(prompt_tokens_ld[:, -1:])[0].strip()

            pos_tagged_ld = nltk.pos_tag([last_token_str_ld] if last_token_str_ld else ["."])
            pos_label_ld = pos_tagged_ld[0][1] if pos_tagged_ld else "UNK"

            clean_tokens_ld = model.to_tokens(prompt_ld)[:, -ctx:].to(device)
            with torch.no_grad():
                _, clean_cache_ld = model.run_with_cache(clean_tokens_ld)

            hm_ld_cpu = hm_ld.detach().cpu()
            pos_hm_matrices[pos_label_ld].append(hm_ld_cpu)

            nh = model.cfg.n_heads
            prev_ld = best_head_by_pos_normal_ld.get(pos_label_ld, [])

            best_head_by_pos_normal_ld[pos_label_ld] = _merge_top_heads_for_pos_jsd(
                prev_ld, hm_ld, clean_cache_ld, nh, jsd_heads_per_pos
            )

            flat_hm = hm_ld.flatten()
            top_k = min(jsd_heads_per_pos, flat_hm.numel())
            topk_vals, topk_indices = torch.topk(flat_hm, top_k, largest=False)

            step_top_heads = []
            for val, idx in zip(topk_vals, topk_indices):
                l, h = divmod(idx.item(), nh)
                step_top_heads.append({"layer": l, "head": h, "score": float(val.item())})

            token_level_results.append({
                "step": step,
                "token_str": last_token_str_ld,
                "token_id": last_token_id,
                "pos_tag": pos_label_ld,
                "top_heads": step_top_heads,
                "hm_matrix": hm_ld_cpu.tolist()
            })

            _, prompt_ld = generate_till_answer(model, prompt_ld, max_new_tokens=1, task=task,
                                                decoding=decoding)
            step += 1

        merged_ld_norm = {}
        for label, entries in best_head_by_pos_normal_ld.items():
            for info in entries:
                key = (info["layer"], info["head"])
                if (key not in merged_ld_norm) or (info["score"] < merged_ld_norm[key]["score"]):
                    merged_ld_norm[key] = {**info, "label": label}

        category_level_results = {}
        for pos_label, entries in best_head_by_pos_normal_ld.items():
            stacked_hms = torch.stack(pos_hm_matrices[pos_label])
            aggregated_hm_matrix = torch.mean(stacked_hms, dim=0)
            category_level_results[pos_label] = {
                "top_heads": [{"layer": info["layer"], "head": info["head"], "score": float(info["score"])} for info in entries],
                "aggregated_hm_matrix": aggregated_hm_matrix.tolist()
            }

        layer_to_specs = defaultdict(list)
        for (layer, head), info in merged_ld_norm.items():
            layer_to_specs[layer].append({"head": head, "vec": info["vec"]})

        def make_hook(specs):
            def hook_fn(value, hook):
                v = value.clone()
                last_pos = v.shape[1] - 1
                for spec in specs:
                    v[:, last_pos, spec["head"], :] = spec["vec"].to(v.device, v.dtype)
                return v
            return hook_fn

        hooks = []
        for layer, specs in layer_to_specs.items():
            hooks.append((f"blocks.{layer}.attn.hook_z", make_hook(specs)))

        with torch.no_grad():
            patched_logits_full = model.run_with_hooks(corrupted_tokens, fwd_hooks=hooks, return_type="logits")
        patched_logits = patched_logits_full[0, -1, :]

        patched_t_true_logit = patched_logits[t_true].item()
        logit_increase = patched_t_true_logit - no_cot_t_true_logit
        patched_probs = F.softmax(patched_logits, dim=-1)
        patched_t_true_prob = patched_probs[t_true].item()
        prob_increase = patched_t_true_prob - no_cot_t_true_prob

        final_jsd_score = active_metric_factory(clean_reference_logits)(patched_logits).item()

        selected_heads_info = [
            {"layer": layer, "head": head, "pos_label": info["label"], "patch_score": float(info["score"])}
            for (layer, head), info in merged_ld_norm.items()
        ]

        nested_json_record = {
            "example_id": example_id,
            "random_source_id": random_source_id,
            "t_true_token_id": t_true,
            "metrics": {
                "no_cot_logit": no_cot_t_true_logit,
                "patched_logit": patched_t_true_logit,
                "logit_increase": logit_increase,
                "no_cot_prob": no_cot_t_true_prob,
                "patched_prob": patched_t_true_prob,
                "prob_increase": prob_increase,
                "final_jsd_score": final_jsd_score
            },
            "patching_results": {
                "token_level": token_level_results,
                "category_level": category_level_results,
                "final_multi_head": {
                    "num_heads_patched": len(selected_heads_info),
                    "selected_heads": selected_heads_info
                }
            }
        }
        json_export_data.append(nested_json_record)
        tqdm.write(f"-> Target ID: {example_id} | Prob Inc: {prob_increase:.4f} | Final JSD: {final_jsd_score:.4f}")

    if output_json_path:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(json_export_data, f, indent=4, ensure_ascii=False)

    return json_export_data


# =============================================================================
# 3. Random Patching Control Functions
# =============================================================================

def sequential_random_patching_margin(
    df,
    model,
    id_column="ID",
    ctx=1024,
    margin_ratio_heads_per_pos=3, 
    reference_json_path="multi_head_patching_with_margin_results.json",
    output_json_path="random_patching_margin_results.json",
    seed=42,
    task=None,
    template=None,
    checkpoint_path=None,
    decoding=None,
    max_generation_steps=256,
):
    """
    Algorithm 4: Random Activation Patching (Margin Recovery Metric)
    Serves as a control experiment by measuring the effect of injecting random Gaussian noise.
    Dynamically matches the number of patched heads per example from the reference experiment.
    """
    task = task or get_task()
    template = template or get_template()
    device = next(model.parameters()).device
    json_export_data = []

    with open(reference_json_path, "r", encoding="utf-8") as f:
        ref_data = json.load(f)

    reference_heads_map = {
        item["example_id"]: item["patching_results"]["final_multi_head"]["num_heads_patched"]
        for item in ref_data if "example_id" in item
    }

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    d_head = model.cfg.d_head
    done = _load_checkpoint(checkpoint_path)

    # A result directory may have been copied from another machine without its
    # checkpoints. Reconstruct paired completed entries from the two JSON
    # outputs so those expensive full-head random scans are still reusable.
    existing_by_metric = {}
    for name, path in (output_paths or {}).items():
        if not path or not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                existing_by_metric[name] = {
                    str(item["example_id"]): item for item in json.load(f)
                    if "example_id" in item
                }
        except (OSError, json.JSONDecodeError):
            pass
    if all(name in existing_by_metric for name in METRICS):
        shared_ids = set.intersection(
            *(set(existing_by_metric[name]) for name in METRICS))
        for eid in shared_ids:
            done.setdefault(eid, {
                name: existing_by_metric[name][eid] for name in METRICS
            })

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Random Control (Margin)"):
        example_id = row[id_column]
        cached = done.get(str(example_id))
        if cached is not None:
            json_export_data.append(cached)
            continue
        cot_prompt = row[template.cot_col]
        no_cot_prompt = row[template.nocot_col]
        no_cot_prompt_last_token = no_cot_prompt + template.corrupt_suffix

        try:
            full_answer_text, clean_reference_logits = generate_full_answer_and_get_logits(
                model, cot_prompt, max_new_tokens=max_generation_steps,
                task=task, decoding=decoding)
        except AnswerTriggerNotFound as exc:
            rec = skipped_record(example_id, str(exc))
            json_export_data.append(rec)
            _append_checkpoint(checkpoint_path, rec)
            tqdm.write(f"-> {example_id} | SKIPPED: {exc}")
            continue

        t_true = int(clean_reference_logits.argmax(dim=-1).item())

        corrupted_tokens = model.to_tokens(no_cot_prompt_last_token)[:, -ctx:].to(device)
        with torch.no_grad():
            corrupted_logits = model(corrupted_tokens)
            no_cot_logits = corrupted_logits[0, -1, :]

        no_cot_t_true_logit = no_cot_logits[t_true].item()
        no_cot_t_true_prob = F.softmax(no_cot_logits, dim=-1)[t_true].item()

        # Sequential Scan
        # seeded per (seed, example) so the random control is reproducible
        rand_gen = torch.Generator(device=device)
        rand_gen.manual_seed((seed + zlib.crc32(str(example_id).encode())) % (2 ** 31 - 1))
        r_rand = []
        z_table = {}

        for l in range(n_layers):
            for h in range(n_heads):
                z_rand = torch.randn(d_head, generator=rand_gen, device=device)
                z_table[(l, h)] = z_rand

                def rand_hook(value, hook, layer=l, head=h, vec=z_rand):
                    v = value.clone()
                    v[:, v.shape[1]-1, head, :] = vec
                    return v

                with torch.no_grad():
                    patched_logits_single = model.run_with_hooks(
                        corrupted_tokens,
                        fwd_hooks=[(f"blocks.{l}.attn.hook_z", rand_hook)],
                        return_type="logits"
                    )[0, -1, :]

                rec_single = margin_recovery_ratio(clean_reference_logits, no_cot_logits, patched_logits_single).item()
                r_rand.append({"layer": l, "head": h, "score": rec_single, "mrr": 0.0})

        r_rand.sort(key=lambda x: x["score"], reverse=True)
        n_heads_to_patch = reference_heads_map.get(example_id, margin_ratio_heads_per_pos)
        h_topn = r_rand[:n_heads_to_patch]

        # Joint Patching
        layer_to_specs = defaultdict(list)
        for info in h_topn:
            l, h = info["layer"], info["head"]
            layer_to_specs[l].append({"head": h, "vec": z_table[(l, h)]})

        def make_multi_hook(specs):
            def hook_fn(value, hook):
                v = value.clone()
                last_pos = v.shape[1] - 1
                for spec in specs:
                    v[:, last_pos, spec["head"], :] = spec["vec"].to(v.device, v.dtype)
                return v
            return hook_fn

        hooks = [(f"blocks.{layer}.attn.hook_z", make_multi_hook(specs))
                 for layer, specs in layer_to_specs.items()]

        with torch.no_grad():
            patched_logits_full = model.run_with_hooks(corrupted_tokens, fwd_hooks=hooks, return_type="logits")
        patched_logits_topn = patched_logits_full[0, -1, :]

        final_recovery_score = margin_recovery_ratio(clean_reference_logits, no_cot_logits, patched_logits_topn).item()
        patched_t_true_logit = patched_logits_topn[t_true].item()
        patched_t_true_prob = F.softmax(patched_logits_topn, dim=-1)[t_true].item()

        selected_heads_info = [
            {"layer": x["layer"], "head": x["head"], "pos_label": "RANDOM", "patch_score": float(x["score"])}
            for x in h_topn
        ]

        nested_json_record = {
            "example_id": example_id,
            "t_true_token_id": t_true,
            "metrics": {
                "no_cot_logit": no_cot_t_true_logit,
                "patched_logit": patched_t_true_logit,
                "logit_increase": patched_t_true_logit - no_cot_t_true_logit,
                "no_cot_prob": no_cot_t_true_prob,
                "patched_prob": patched_t_true_prob,
                "prob_increase": patched_t_true_prob - no_cot_t_true_prob,
                "recovery_score": final_recovery_score
            },
            "patching_results": {
                "token_level": [],
                "category_level": {},
                "final_multi_head": {
                    "num_heads_patched": len(selected_heads_info),
                    "selected_heads": selected_heads_info
                }
            }
        }
        json_export_data.append(nested_json_record)
        _append_checkpoint(checkpoint_path, nested_json_record)
        tqdm.write(f"-> RANDOM (Margin) ID {example_id} | Final Rec Score: {final_recovery_score:.4f}")

    if output_json_path:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(json_export_data, f, indent=4, ensure_ascii=False)

    return json_export_data


def sequential_random_patching_jsd(
    df,
    model,
    id_column="ID",
    ctx=1024,
    jsd_heads_per_pos=3, 
    reference_json_path="multi_head_patching_with_jsd_results.json",
    output_json_path="random_patching_jsd_results.json",
    seed=42,
    task=None,
    template=None,
    checkpoint_path=None,
    decoding=None,
    max_generation_steps=256,
):
    """
    Algorithm 4: Random Activation Patching (JSD Metric)
    Serves as a control experiment by measuring the effect of injecting random Gaussian noise.
    Dynamically matches the number of patched heads per example from the reference experiment.
    """
    task = task or get_task()
    template = template or get_template()
    metric_factory = make_jsd_metric
    device = next(model.parameters()).device
    json_export_data = []

    with open(reference_json_path, "r", encoding="utf-8") as f:
        ref_data = json.load(f)

    reference_heads_map = {
        item["example_id"]: item["patching_results"]["final_multi_head"]["num_heads_patched"]
        for item in ref_data if "example_id" in item
    }

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    d_head = model.cfg.d_head
    done = _load_checkpoint(checkpoint_path)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Random Control (JSD)"):
        example_id = row[id_column]
        cached = done.get(str(example_id))
        if cached is not None:
            json_export_data.append(cached)
            continue
        cot_prompt = row[template.cot_col]
        no_cot_prompt = row[template.nocot_col]
        no_cot_prompt_last_token = no_cot_prompt + template.corrupt_suffix

        try:
            full_answer_text, clean_reference_logits = generate_full_answer_and_get_logits(
                model, cot_prompt, max_new_tokens=max_generation_steps,
                task=task, decoding=decoding)
        except AnswerTriggerNotFound as exc:
            rec = skipped_record(example_id, str(exc))
            json_export_data.append(rec)
            _append_checkpoint(checkpoint_path, rec)
            tqdm.write(f"-> {example_id} | SKIPPED: {exc}")
            continue

        t_true = int(clean_reference_logits.argmax(dim=-1).item())

        corrupted_tokens = model.to_tokens(no_cot_prompt_last_token)[:, -ctx:].to(device)
        with torch.no_grad():
            corrupted_logits = model(corrupted_tokens)
            no_cot_logits = corrupted_logits[0, -1, :]

        no_cot_t_true_logit = no_cot_logits[t_true].item()
        no_cot_t_true_prob = F.softmax(no_cot_logits, dim=-1)[t_true].item()
        active_metric_factory = metric_factory(no_cot_logits)

        jsd_base = active_metric_factory(clean_reference_logits)(no_cot_logits).item()

        # seeded per (seed, example) so the random control is reproducible
        rand_gen = torch.Generator(device=device)
        rand_gen.manual_seed((seed + zlib.crc32(str(example_id).encode())) % (2 ** 31 - 1))
        r_rand = []
        z_table = {}

        for l in range(n_layers):
            for h in range(n_heads):
                z_rand = torch.randn(d_head, generator=rand_gen, device=device)
                z_table[(l, h)] = z_rand

                def rand_hook(value, hook, layer=l, head=h, vec=z_rand):
                    v = value.clone()
                    v[:, v.shape[1]-1, head, :] = vec
                    return v

                with torch.no_grad():
                    patched_logits_single = model.run_with_hooks(
                        corrupted_tokens,
                        fwd_hooks=[(f"blocks.{l}.attn.hook_z", rand_hook)],
                        return_type="logits"
                    )[0, -1, :]

                jsd_single = active_metric_factory(clean_reference_logits)(patched_logits_single).item()
                r_rand.append({"layer": l, "head": h, "score": jsd_single, "mrr": 0.0})

        r_rand.sort(key=lambda x: x["score"])

        n_heads_to_patch = reference_heads_map.get(example_id, jsd_heads_per_pos)
        h_topn = r_rand[:n_heads_to_patch]

        layer_to_specs = defaultdict(list)
        for info in h_topn:
            l, h = info["layer"], info["head"]
            layer_to_specs[l].append({"head": h, "vec": z_table[(l, h)]})

        def make_multi_hook(specs):
            def hook_fn(value, hook):
                v = value.clone()
                last_pos = v.shape[1] - 1
                for spec in specs:
                    v[:, last_pos, spec["head"], :] = spec["vec"].to(v.device, v.dtype)
                return v
            return hook_fn

        hooks = [(f"blocks.{layer}.attn.hook_z", make_multi_hook(specs))
                 for layer, specs in layer_to_specs.items()]

        with torch.no_grad():
            patched_logits_full = model.run_with_hooks(corrupted_tokens, fwd_hooks=hooks, return_type="logits")
        patched_logits_topn = patched_logits_full[0, -1, :]

        final_jsd_topn = active_metric_factory(clean_reference_logits)(patched_logits_topn).item()
        prob_inc = F.softmax(patched_logits_topn, dim=-1)[t_true].item() - no_cot_t_true_prob

        selected_heads_info = [
            {"layer": x["layer"], "head": x["head"], "pos_label": "RANDOM", "patch_score": float(x["score"])}
            for x in h_topn
        ]

        nested_json_record = {
            "example_id": example_id,
            "t_true_token_id": t_true,
            "metrics": {
                "no_cot_logit": no_cot_t_true_logit,
                "patched_logit": patched_logits_topn[t_true].item(),
                "logit_increase": patched_logits_topn[t_true].item() - no_cot_t_true_logit,
                "no_cot_prob": no_cot_t_true_prob,
                "patched_prob": F.softmax(patched_logits_topn, dim=-1)[t_true].item(),
                "prob_increase": prob_inc,
                "final_jsd_score": final_jsd_topn,
                "baseline_jsd": jsd_base
            },
            "patching_results": {
                "token_level": [],
                "category_level": {},
                "final_multi_head": {
                    "num_heads_patched": len(selected_heads_info),
                    "selected_heads": selected_heads_info
                }
            }
        }
        json_export_data.append(nested_json_record)
        _append_checkpoint(checkpoint_path, nested_json_record)
        tqdm.write(f"-> RANDOM ID {example_id} | JSD Baseline: {jsd_base:.4f} | JSD Final: {final_jsd_topn:.4f}")

    if output_json_path:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(json_export_data, f, indent=4, ensure_ascii=False)

    return json_export_data

def _load_checkpoint(path):
    """
    Reads a JSONL checkpoint into {example_id: line} and reports how many lines
    were unreadable. A line can go bad only if a process was killed mid-write
    (SIGKILL, OOM-killer, power loss); a caught exception always finishes its
    checkpoint write before the process exits, so this is a safety net, not the
    normal path.
    """
    done, bad = {}, 0
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[str(rec["example_id"])] = rec
                except (json.JSONDecodeError, KeyError):
                    bad += 1
    if bad:
        print(f"  [checkpoint] {path}: ignored {bad} unreadable line(s)")
    return done


def _append_checkpoint(path, record):
    """Appends and flushes one line -- a crash right after this call loses nothing."""
    if not path:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())

# =============================================================================
# Combined sequential patching: both metrics from one scan
# =============================================================================

def skipped_record(example_id, reason):
    """
    Placeholder for an example that could not be patched.

    Keeps the same top-level shape as a real record so downstream code can read
    the file without special-casing, but leaves `metrics` empty so a skipped
    example cannot be mistaken for a measured one. `src/analysis.py` drops rows
    with no metric value, so skips are excluded from statistics automatically.
    """
    return {
        "example_id": example_id,
        "skipped": True,
        "skip_reason": reason,
        "t_true_token_id": None,
        "metrics": {},
        "patching_results": {
            "token_level": [],
            "category_level": {},
            "final_multi_head": {"num_heads_patched": 0, "selected_heads": []},
        },
    }

def sequential_random_patching_dual_metric(
    df,
    model,
    id_column="ID",
    ctx=1024,
    heads_per_pos=3,
    reference_json_paths=None,
    output_json_path=None,
    output_paths=None,
    seed=42,
    task=None,
    template=None,
    checkpoint_path=None,
    decoding=None,
    max_generation_steps=256,
    component="head",
    random_seed_offsets=None,
):
    """
    Random-Gaussian control, scoring margin and JSD from one sweep.

    output_json_path is accepted (and ignored) only so this function's kwargs
    stay compatible with the ones every EXPERIMENTS entry is called with; use
    output_paths ({"margin": path, "jsd": path}) to actually write results.

    The two single-metric random controls draw their noise from a generator
    seeded only by (seed, example_id) -- never by which metric is being
    scored -- so sequential_random_patching_margin and
    sequential_random_patching_jsd inject byte-identical vectors into
    byte-identical positions and pay for the same 336 forward passes twice
    for no reason, exactly the redundancy multi_head_patching_dual_metric
    already removed on the "normal" side. This is that same fix applied here.

    reference_json_paths / output_paths are {"margin": path, "jsd": path},
    since head selection still differs by metric (margin: highest score
    wins; JSD: lowest, being a divergence) and each reads its own upstream
    normal-run file for how many heads to patch.
    """
    task = task or get_task()
    template = template or get_template()
    device = next(model.parameters()).device

    def better_margin(a, b):
        return a > b

    def better_jsd(a, b):
        return a < b

    METRICS = {
        "margin": dict(better=better_margin, score_key="recovery_score", reverse=True),
        "jsd": dict(better=better_jsd, score_key="final_jsd_score", reverse=False),
    }

    reference_heads_maps = {}
    for name, path in (reference_json_paths or {}).items():
        with open(path, "r", encoding="utf-8") as f:
            ref_data = json.load(f)
        reference_heads_maps[name] = {}
        for item in ref_data:
            if "example_id" not in item or item.get("skipped"):
                continue
            count = item.get("num_heads_patched")
            if count is None:
                count = (item.get("patching_results", {})
                             .get("final_multi_head", {})
                             .get("num_heads_patched"))
            if count is not None:
                reference_heads_maps[name][str(item["example_id"])] = int(count)

    n_layers = model.cfg.n_layers
    # an MLP unit is a whole layer: one per layer, as wide as the residual
    n_heads = 1 if component == "mlp" else model.cfg.n_heads
    d_head = model.cfg.d_model if component == "mlp" else model.cfg.d_head
    rand_site = "hook_mlp_out" if component == "mlp" else "attn.hook_z"
    done = _load_checkpoint(checkpoint_path)

    exports = {name: [] for name in METRICS}
    jsd_metric_factory = make_jsd_metric

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Random Control (margin+JSD)"):
        example_id = row[id_column]
        cached = done.get(str(example_id))
        if cached is not None:
            for name in METRICS:
                exports[name].append(cached[name])
            continue

        cot_prompt = row[template.cot_col]
        no_cot_prompt_last_token = row[template.nocot_col] + template.corrupt_suffix

        try:
            full_answer_text, clean_reference_logits, generation_steps = generate_full_answer_and_get_logits(
                model, cot_prompt, max_new_tokens=max_generation_steps,
                task=task, decoding=decoding, return_generation_steps=True)
        except AnswerTriggerNotFound as exc:
            skip = {name: skipped_record(example_id, str(exc)) for name in METRICS}
            for name in METRICS:
                exports[name].append(skip[name])
            _append_checkpoint(checkpoint_path, {"example_id": example_id, **skip})
            tqdm.write(f"-> {example_id} | SKIPPED: {exc}")
            continue

        tqdm.write(f"-> {example_id} | generated {generation_steps} CoT tokens; "
                   "starting random patching...")

        t_true = int(clean_reference_logits.argmax(dim=-1).item())

        corrupted_tokens = model.to_tokens(no_cot_prompt_last_token)[:, -ctx:].to(device)
        with torch.no_grad():
            no_cot_logits = model(corrupted_tokens)[0, -1, :]

        no_cot_t_true_logit = no_cot_logits[t_true].item()
        no_cot_t_true_prob = F.softmax(no_cot_logits, dim=-1)[t_true].item()
        active_jsd = jsd_metric_factory(no_cot_logits)
        clean_cot_t_true_logit = clean_reference_logits[t_true].item()
        clean_cot_t_true_prob = F.softmax(clean_reference_logits, dim=-1)[t_true].item()
        clean_no_cot_jsd = active_jsd(clean_reference_logits)(no_cot_logits).item()

        r_rand = {name: [] for name in METRICS}
        z_table = {}
        seed_start = int((random_seed_offsets or {}).get(str(example_id), seed))
        for token_offset in range(generation_steps):
            token_seed = seed_start + token_offset
            rand_gen = torch.Generator(device=device)
            rand_gen.manual_seed(token_seed % (2 ** 31 - 1))
            random_matrix = torch.randn(n_layers, n_heads, d_head,
                                        generator=rand_gen, device=device)
            for l in range(n_layers):
                for h in range(n_heads):
                    z_rand = random_matrix[l, h]
                    z_table[(token_offset, l, h)] = z_rand

                    def rand_hook(value, hook, layer=l, head=h, vec=z_rand):
                        v = value.clone()
                        if component == "mlp":
                            v[:, v.shape[1] - 1, :] = vec
                        else:
                            v[:, v.shape[1] - 1, head, :] = vec
                        return v

                    with torch.no_grad():
                        patched_logits_single = model.run_with_hooks(
                            corrupted_tokens,
                            fwd_hooks=[(f"blocks.{l}.{rand_site}", rand_hook)],
                            return_type="logits"
                        )[0, -1, :]

                    margin_score = margin_recovery_ratio(
                        clean_reference_logits, no_cot_logits, patched_logits_single).item()
                    jsd_score = active_jsd(clean_reference_logits)(patched_logits_single).item()
                    common = {"step": token_offset, "seed": token_seed,
                              "layer": l, "head": h}
                    r_rand["margin"].append({**common, "score": margin_score})
                    r_rand["jsd"].append({**common, "score": jsd_score})

        for name, cfg in METRICS.items():
            r_rand[name].sort(key=lambda x: x["score"], reverse=cfg["reverse"])
            n_heads_to_patch = reference_heads_maps.get(name, {}).get(
                str(example_id), heads_per_pos)
            # Rank all token-position/head candidates. A head is selected once;
            # if it appears again, continue down the ranking until K unique heads.
            h_topn, seen_heads = [], set()
            for candidate in r_rand[name]:
                key = (candidate["layer"], candidate["head"])
                if key in seen_heads:
                    continue
                seen_heads.add(key)
                h_topn.append(candidate)
                if len(h_topn) >= n_heads_to_patch:
                    break

            layer_to_specs = defaultdict(list)
            for info in h_topn:
                l, h = info["layer"], info["head"]
                layer_to_specs[l].append({"head": h,
                                          "vec": z_table[(info["step"], l, h)]})

            hooks = _joint_patch_hooks(layer_to_specs, component)

            with torch.no_grad():
                patched_logits_topn = model.run_with_hooks(
                    corrupted_tokens, fwd_hooks=hooks, return_type="logits")[0, -1, :]

            patched_t_true_logit = patched_logits_topn[t_true].item()
            patched_t_true_prob = F.softmax(patched_logits_topn, dim=-1)[t_true].item()

            if name == "margin":
                final_score = margin_recovery_ratio(
                    clean_reference_logits, no_cot_logits, patched_logits_topn).item()
            else:
                final_score = active_jsd(clean_reference_logits)(patched_logits_topn).item()

            selected_heads_info = [
                {"layer": x["layer"], "head": x["head"], "step": x["step"],
                 "seed": x["seed"], "pos_label": "RANDOM",
                 "patch_score": float(x["score"])} for x in h_topn
            ]

            exports[name].append({
                "example_id": example_id,
                "skipped": False,
                "skip_reason": None,
                "t_true_token_id": t_true,
                **({"component": component} if component != "head" else {}),
                "metrics": {
                    "no_cot_logit": no_cot_t_true_logit,
                    "clean_cot_logit": clean_cot_t_true_logit,
                    "patched_logit": patched_t_true_logit,
                    "logit_increase": patched_t_true_logit - no_cot_t_true_logit,
                    "no_cot_prob": no_cot_t_true_prob,
                    "clean_cot_prob": clean_cot_t_true_prob,
                    "cot_no_cot_prob_gap": clean_cot_t_true_prob - no_cot_t_true_prob,
                    "clean_no_cot_jsd": clean_no_cot_jsd,
                    "patched_prob": patched_t_true_prob,
                    "prob_increase": patched_t_true_prob - no_cot_t_true_prob,
                    cfg["score_key"]: final_score,
                },
                "patching_results": {
                    "token_level": [],
                    "category_level": {},
                    "final_multi_head": {
                        "num_heads_patched": len(selected_heads_info),
                        "selected_heads": selected_heads_info,
                    },
                },
            })

        _append_checkpoint(checkpoint_path, {
            "example_id": example_id,
            **{name: exports[name][-1] for name in METRICS},
        })
        tqdm.write(f"-> RANDOM {example_id} | margin {exports['margin'][-1]['metrics']['recovery_score']:.4f} "
                   f"| jsd {exports['jsd'][-1]['metrics']['final_jsd_score']:.4f}")

    for name, path in (output_paths or {}).items():
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(exports[name], f, indent=4, ensure_ascii=False)

    return exports


def _joint_patch_hooks(layer_to_specs, component="head"):
    """
    Hooks that write each selected unit's stored vector into the last position.

    A head unit replaces one head slice of hook_z; an MLP unit replaces the
    layer's whole hook_mlp_out (its specs carry head index 0).
    """
    def make_hook(specs):
        def hook_fn(value, hook):
            v = value.clone()
            last_pos = v.shape[1] - 1
            for spec in specs:
                if component == "mlp":
                    v[:, last_pos, :] = spec["vec"].to(v.device, v.dtype)
                else:
                    v[:, last_pos, spec["head"], :] = spec["vec"].to(v.device, v.dtype)
            return v
        return hook_fn

    site = "hook_mlp_out" if component == "mlp" else "attn.hook_z"
    return [(f"blocks.{layer}.{site}", make_hook(specs))
            for layer, specs in layer_to_specs.items()]


def select_global_top_units(merged, global_top_k, largest):
    """Limit distinct per-POS winners using their best single-unit patch score."""
    if global_top_k is None:
        return merged
    if global_top_k < 1:
        raise ValueError("global_top_k must be a positive integer")
    return dict(sorted(
        merged.items(), key=lambda pair: pair[1]["score"], reverse=largest,
    )[:global_top_k])


def multi_head_patching_dual_metric(
    df,
    model,
    id_column="ID",
    ctx=2048,
    heads_per_pos=3,
    max_generation_steps=256,
    output_json_path=None,
    output_paths=None,
    seed=42,
    task=None,
    template=None,
    checkpoint_path=None,
    decoding=None,
    component="head",
    global_top_k=None,
):
    """
    One sequential scan of the CoT trace that scores margin and JSD together.

    The two metrics differ only in how they turn a patched logit vector into a
    number; they patch the same heads at the same positions and read the same
    forward passes. Scanning once and scoring twice therefore produces exactly
    what two separate runs produced, at half the GPU cost.

    They disagree about direction -- margin recovery is better when larger, JSD
    is a divergence and better when smaller -- so head selection is tracked in
    two independent banks.

    Writes one results file per metric, keeping the existing schema so the
    analysis code needs no changes.
    """
    task = task or get_task()
    if global_top_k is not None and global_top_k < 1:
        raise ValueError("global_top_k must be a positive integer")
    template = template or get_template()
    device = next(model.parameters()).device

    try:
        nltk.data.find("taggers/averaged_perceptron_tagger")
    except LookupError:
        nltk.download("averaged_perceptron_tagger", quiet=True)

    # per-metric policy: factory, merge rule, whether larger is better, score name
    METRICS = {
        "margin": dict(factory=make_margin_recovery_ratio_metric,
                       merge=_merge_top_heads_for_pos_margin_ratio,
                       largest=True, score_key="recovery_score"),
        "jsd": dict(factory=make_jsd_metric,
                    merge=_merge_top_heads_for_pos_jsd,
                    largest=False, score_key="final_jsd_score"),
    }

    if output_paths is None:
        stem = (output_json_path or "multi_head_patching_dual").replace(".json", "")
        output_paths = {name: f"{stem}_{name}.json" for name in METRICS}

    exports = {name: [] for name in METRICS}
    done = _load_checkpoint(checkpoint_path)
    if any(record.get("position_policy") != POSITION_POLICY for record in done.values()):
        raise ValueError("Checkpoint uses an older position policy; use a new checkpoint or --fresh.")

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Sequential patching (margin+JSD)"):
        example_id = row[id_column]
        cached = done.get(str(example_id))
        if cached is not None:
            for name in METRICS:
                exports[name].append(cached[name])
            continue
        cot_prompt = row[template.cot_col]
        no_cot_prompt_last_token = row[template.nocot_col] + template.corrupt_suffix

        # An example is only patchable if the model actually commits to an answer:
        # the patch site is the position right after the trigger, and the recovery
        # target is the answer token there. No trigger means neither exists, so the
        # example is recorded as skipped rather than analysed on a partial trace.
        try:
            full_answer_text, clean_reference_logits, generation_trace = generate_full_answer_and_get_logits(
                model, cot_prompt, max_new_tokens=max_generation_steps,
                task=task, decoding=decoding, return_generation_trace=True
            )
        except AnswerTriggerNotFound as exc:
            skip = {name: skipped_record(example_id, str(exc)) for name in METRICS}
            for name in METRICS:
                exports[name].append(skip[name])
            _append_checkpoint(checkpoint_path, {"example_id": example_id,
                                                "position_policy": POSITION_POLICY, **skip})
            tqdm.write(f"-> {example_id} | SKIPPED: {exc}")
            continue

        generation_steps = len(generation_trace)
        tqdm.write(f"-> {example_id} | generated {generation_steps} CoT tokens; "
                   "starting patching...")

        t_true = int(clean_reference_logits.argmax(dim=-1).item())

        corrupted_tokens = model.to_tokens(no_cot_prompt_last_token)[:, -ctx:].to(device)
        with torch.no_grad():
            no_cot_logits = model(corrupted_tokens)[0, -1, :]

        no_cot_t_true_logit = no_cot_logits[t_true].item()
        no_cot_t_true_prob = F.softmax(no_cot_logits, dim=-1)[t_true].item()

        # both factories are bound to the same No-CoT reference
        bound = {name: cfg["factory"](no_cot_logits) for name, cfg in METRICS.items()}
        clean_cot_t_true_logit = clean_reference_logits[t_true].item()
        clean_cot_t_true_prob = F.softmax(clean_reference_logits, dim=-1)[t_true].item()
        clean_no_cot_jsd = bound["jsd"](clean_reference_logits)(no_cot_logits).item()

        clean_prefix_tokens = model.to_tokens(
            cot_prompt, prepend_bos=True).to(device)
        pieces = [model.to_string(clean_prefix_tokens.new_tensor([[token]]))[0]
                  for token in generation_trace]
        valid_steps = set(cot_steps_before_answer(pieces, task.answer_trigger))
        patch_fn = patch_mlp_out_last_pos if component == "mlp" else patch_attn_head_out_last_pos
        banks = {name: {} for name in METRICS}
        pos_hms = {name: defaultdict(list) for name in METRICS}
        token_level = {name: [] for name in METRICS}
        step = 0

        while step < generation_steps:
            if step not in valid_steps:
                next_token = clean_prefix_tokens.new_tensor([[generation_trace[step]]])
                clean_prefix_tokens = torch.cat([clean_prefix_tokens, next_token], dim=1)
                step += 1
                continue
            # ONE sweep, scored under both metrics
            hms = patching_pipeline(
                model,
                clean_prefix_tokens,
                corrupted_tokens,
                metric=bound,
                patching_function=patch_fn,
                clean_reference_logits=clean_reference_logits,
            )

            last_token_id = clean_prefix_tokens[0, -1].item()
            last_token_str = model.to_string(
                clean_prefix_tokens[:, -1:])[0].strip()
            pos_label = nltk.pos_tag([last_token_str] if last_token_str else ["."])[0][1]

            clean_tokens_ld = clean_prefix_tokens[:, -ctx:]
            with torch.no_grad():
                _, clean_cache_ld = model.run_with_cache(clean_tokens_ld)

            nh = 1 if component == "mlp" else model.cfg.n_heads
            for name, cfg in METRICS.items():
                hm = hms[name]
                hm_cpu = hm.detach().cpu()
                pos_hms[name][pos_label].append(hm_cpu)
                banks[name][pos_label] = cfg["merge"](
                    banks[name].get(pos_label, []), hm, clean_cache_ld, nh, heads_per_pos,
                    component=component,
                )

                flat = hm.flatten()
                k = min(heads_per_pos, flat.numel())
                vals, idxs = torch.topk(flat, k, largest=cfg["largest"])
                token_level[name].append({
                    "step": step,
                    "token_str": last_token_str,
                    "token_id": last_token_id,
                    "pos_tag": pos_label,
                    "top_heads": [{"layer": divmod(i.item(), nh)[0],
                                   "head": divmod(i.item(), nh)[1],
                                   "score": float(v.item())} for v, i in zip(vals, idxs)],
                    "hm_matrix": hm_cpu.tolist(),
                })

            del clean_cache_ld
            next_token = torch.tensor(
                [[generation_trace[step]]], dtype=clean_prefix_tokens.dtype,
                device=device)
            clean_prefix_tokens = torch.cat(
                [clean_prefix_tokens, next_token], dim=1)
            step += 1

        # one joint patch and one record per metric
        for name, cfg in METRICS.items():
            better = (lambda a, b: a > b) if cfg["largest"] else (lambda a, b: a < b)

            merged = {}
            for label, entries in banks[name].items():
                for info in entries:
                    key = (info["layer"], info["head"])
                    if key not in merged or better(info["score"], merged[key]["score"]):
                        merged[key] = {**info, "label": label}

            # Keep the per-POS candidate selection, then cap the number of
            # distinct units patched jointly across all POS categories.
            merged = select_global_top_units(merged, global_top_k, cfg["largest"])

            category_level = {}
            for label, entries in banks[name].items():
                stacked = torch.stack(pos_hms[name][label])
                category_level[label] = {
                    "top_heads": [{"layer": i["layer"], "head": i["head"],
                                   "score": float(i["score"])} for i in entries],
                    "aggregated_hm_matrix": torch.mean(stacked, dim=0).tolist(),
                }

            layer_to_specs = defaultdict(list)
            for (layer, head), info in merged.items():
                layer_to_specs[layer].append({"head": head, "vec": info["vec"]})

            hooks = _joint_patch_hooks(layer_to_specs, component)

            with torch.no_grad():
                patched_logits = model.run_with_hooks(
                    corrupted_tokens, fwd_hooks=hooks, return_type="logits")[0, -1, :]

            patched_t_true_logit = patched_logits[t_true].item()
            patched_t_true_prob = F.softmax(patched_logits, dim=-1)[t_true].item()

            if name == "margin":
                score = margin_recovery_ratio(
                    clean_reference_logits, no_cot_logits, patched_logits).item()
            else:
                score = bound[name](clean_reference_logits)(patched_logits).item()

            selected = [{"layer": l, "head": h, "pos_label": i["label"],
                         "patch_score": float(i["score"])} for (l, h), i in merged.items()]

            exports[name].append({
                "example_id": example_id,
                "position_policy": POSITION_POLICY,
                "generation_limit": max_generation_steps,
                "skipped": False,
                "skip_reason": None,
                "t_true_token_id": t_true,
                **({"component": component} if component != "head" else {}),
                "metrics": {
                    "no_cot_logit": no_cot_t_true_logit,
                    "clean_cot_logit": clean_cot_t_true_logit,
                    "patched_logit": patched_t_true_logit,
                    "logit_increase": patched_t_true_logit - no_cot_t_true_logit,
                    "no_cot_prob": no_cot_t_true_prob,
                    "clean_cot_prob": clean_cot_t_true_prob,
                    "cot_no_cot_prob_gap": clean_cot_t_true_prob - no_cot_t_true_prob,
                    "clean_no_cot_jsd": clean_no_cot_jsd,
                    "patched_prob": patched_t_true_prob,
                    "prob_increase": patched_t_true_prob - no_cot_t_true_prob,
                    cfg["score_key"]: score,
                },
                "patching_results": {
                    "token_level": token_level[name],
                    "category_level": category_level,
                    "final_multi_head": {
                        "num_heads_patched": len(selected),
                        "selected_heads": selected,
                    },
                },
            })

        _append_checkpoint(checkpoint_path, {
            "example_id": example_id,
            "position_policy": POSITION_POLICY,
            "generation_limit": max_generation_steps,
            **{name: exports[name][-1] for name in METRICS},
        })
        tqdm.write(f"-> {example_id} | steps {step} | "
                   f"margin {exports['margin'][-1]['metrics']['recovery_score']:.4f} | "
                   f"jsd {exports['jsd'][-1]['metrics']['final_jsd_score']:.4f}")

    any_metric = next(iter(METRICS))
    n_skipped = sum(r["skipped"] for r in exports[any_metric])
    total = len(exports[any_metric])
    print(f"\n{total - n_skipped}/{total} examples patched, {n_skipped} skipped "
          f"(no answer trigger within {max_generation_steps} tokens)")
    if n_skipped:
        for r in exports[any_metric]:
            if r["skipped"]:
                print(f"    {r['example_id']}: {r['skip_reason']}")

    for name, path in output_paths.items():
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(exports[name], f, indent=4, ensure_ascii=False)

    return exports


# =============================================================================
# Main Execution Block
# =============================================================================
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

# dataset file and answer handling both come from the TaskSpec
DATASETS = {k: t.dataset_file for k, t in TASKS.items()}

# The experiment set is the normal sequential scan plus its random control.
#
# Both "normal" and "random" score margin and JSD from a single scan: the two
# metrics read the same patched logits (same heads, same positions -- for
# "random" even the same Gaussian draw, since it is seeded by example_id, not
# by metric), so scanning twice would pay for every forward pass twice. Each
# writes one results file per metric, so downstream analysis is unchanged.
#
# The single-metric variants are kept for reference and remain selectable, but
# running them both costs twice as much as the combined version for identical
# output.
EXPERIMENTS = {
    "normal": multi_head_patching_dual_metric,
    "normal_margin": multi_head_patching_with_margin_difference,
    "normal_jsd": multi_head_patching_with_jsd_metric,
    "random": sequential_random_patching_dual_metric,
    "random_margin": sequential_random_patching_margin,
    "random_jsd": sequential_random_patching_jsd,
}

# experiments producing more than one results file
MULTI_OUTPUT = {"normal": ("margin", "jsd"), "random": ("margin", "jsd")}

# random controls read the head counts of their corresponding normal run.
# "random" needs both of normal's outputs at once (it selects heads for each
# metric independently, in the same pass); the legacy single-metric controls
# each need only their own.
RANDOM_REFERENCE = {
    "random_margin": "normal__margin",
    "random_jsd": "normal__jsd",
}
RANDOM_REFERENCE_MULTI = {
    "random": {"margin": "normal__margin", "jsd": "normal__jsd"},
}

DEFAULT_ORDER = ["normal", "random"]

# The unit a run patches and ablates. "head" is an attention head's output
# (hook_z); "mlp" is a whole layer's MLP output (hook_mlp_out), stored as a
# single unit per layer with head index 0 so every record keeps the
# {layer, head} schema the selection, ablation and analysis code reads.
COMPONENTS = ("head", "mlp")
# only the dual-metric experiments know how to patch an MLP output
COMPONENT_EXPERIMENTS = ("normal", "random")


def run_id(model_name, dataset, experiment, template, component="head", global_top_k=None):
    # head runs keep their original names so existing results stay addressable
    tag = template if component == "head" else f"{template}__{component}"
    suffix = f"__topk{global_top_k}" if global_top_k is not None else ""
    return f"{model_name}__{dataset}__{tag}__{experiment}{suffix}"


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Sequential multi-head activation patching")
    ap.add_argument("--model", default="qwen2.5-0.5b")
    ap.add_argument("--dataset", default="svamp", choices=sorted(DATASETS))
    ap.add_argument("--template", default=DEFAULT_TEMPLATE, choices=sorted(TEMPLATES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--experiments", nargs="*", default=DEFAULT_ORDER,
                    choices=sorted(EXPERIMENTS), metavar="EXP",
                    help=f"any of: {', '.join(sorted(EXPERIMENTS))}")
    ap.add_argument("--n", type=int, default=None, help="limit to the first N examples")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--heads-per-pos", type=int, default=3)
    ap.add_argument("--global-top-k", type=int, default=None,
                    help="patch only the best K distinct units among the per-POS selections")
    ap.add_argument("--component", choices=COMPONENTS, default="head")
    ap.add_argument("--max-steps", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=RESULTS_DIR)
    args = ap.parse_args()
    if not 1 <= args.max_steps <= 256:
        ap.error("--max-steps must be between 1 and 256 new tokens")
    if args.global_top_k is not None and args.global_top_k < 1:
        ap.error("--global-top-k must be positive")
    if args.component != "head" and any(
            name not in COMPONENT_EXPERIMENTS for name in args.experiments):
        ap.error("--component mlp supports only normal and random")
    if args.global_top_k is not None and any(
            name not in COMPONENT_EXPERIMENTS for name in args.experiments):
        ap.error("--global-top-k supports only normal and random")

    os.makedirs(args.out_dir, exist_ok=True)

    data_path = os.path.join(REPO_ROOT, "data", "processed", DATASETS[args.dataset])
    if not os.path.exists(data_path):
        print(f"[ERROR] dataset not found: {data_path}")
        sys.exit(1)

    task = get_task(args.dataset)
    template = get_template(args.template)

    # validate the data before paying for a model load
    sampled_df = pd.read_json(data_path)
    row_limit = args.n if args.n is not None else task.default_target_n
    if row_limit is not None:
        sampled_df = sampled_df.head(row_limit)
    id_column = task.id_column
    missing = [c for c in (template.cot_col, template.nocot_col, id_column)
               if c not in sampled_df.columns]
    if missing:
        print(f"[ERROR] missing column(s) {missing}; re-run prepare_dataset.py")
        sys.exit(1)
    print(f"Loaded {len(sampled_df)} examples from {DATASETS[args.dataset]} "
          f"(task={task.key}, template={template.key})")

    print(f"Loading model {args.model} ...")
    model = load_model(args.model, device=args.device)

    for name in args.experiments:
        base = run_id(args.model, args.dataset, name, args.template,
                      args.component, args.global_top_k)
        out_path = os.path.join(args.out_dir, base + ".json")
        kwargs = dict(
            df=sampled_df,
            model=model,
            id_column=id_column,
            task=task,
            template=template,
            ctx=args.ctx,
            output_json_path=out_path,
            seed=args.seed,
            max_generation_steps=args.max_steps,
        )

        if name in MULTI_OUTPUT:
            kwargs["output_paths"] = {
                m: os.path.join(args.out_dir, f"{base}__{m}.json") for m in MULTI_OUTPUT[name]
            }
            kwargs["heads_per_pos"] = args.heads_per_pos
            if name == "normal":
                kwargs["global_top_k"] = args.global_top_k
            kwargs["component"] = args.component

            if name in RANDOM_REFERENCE_MULTI:
                refs = {}
                for metric, ref_spec in RANDOM_REFERENCE_MULTI[name].items():
                    ref_exp, ref_metric = ref_spec.split("__")
                    refs[metric] = os.path.join(
                        args.out_dir,
                        run_id(args.model, args.dataset, ref_exp, args.template,
                               args.component, args.global_top_k) + f"__{ref_metric}.json")
                missing_refs = [p for p in refs.values() if not os.path.exists(p)]
                if missing_refs:
                    print(f"Skipping {name}: reference run(s) missing "
                          f"({', '.join(os.path.basename(p) for p in missing_refs)}). "
                          f"Run the experiment that produces them first.")
                    continue
                kwargs["reference_json_paths"] = refs

            print("" + "=" * 60)
            print(f"EXPERIMENT: {name}   ->   " +
                  ", ".join(os.path.basename(p) for p in kwargs["output_paths"].values()))
            print("=" * 60)
            EXPERIMENTS[name](**kwargs)
            continue

        if name in RANDOM_REFERENCE:
            ref_exp, ref_metric = RANDOM_REFERENCE[name].split("__")
            ref = os.path.join(
                args.out_dir,
                run_id(args.model, args.dataset, ref_exp, args.template,
                       args.component, args.global_top_k) + f"__{ref_metric}.json")
            if not os.path.exists(ref):
                print(f"Skipping {name}: reference run missing ({os.path.basename(ref)}). "
                      f"Run the '{ref_exp}' experiment first.")
                continue
            kwargs["reference_json_path"] = ref
            kwargs["jsd_heads_per_pos" if name.endswith("jsd") else
                   "margin_ratio_heads_per_pos"] = args.heads_per_pos
        else:
            kwargs["jsd_heads_per_pos" if name.endswith("jsd") else
                   "margin_ratio_heads_per_pos"] = args.heads_per_pos

        print("\n" + "=" * 60)
        print(f"EXPERIMENT: {name}   ->   {os.path.basename(out_path)}")
        print("=" * 60)
        EXPERIMENTS[name](**kwargs)

    print("\nAll requested experiments completed.")


if __name__ == "__main__":
    main()
