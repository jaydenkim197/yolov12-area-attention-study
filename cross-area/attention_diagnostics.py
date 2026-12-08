"""Probe pooled K/V and pre-position attention on the same P4 activations."""

import math
from collections import defaultdict
from statistics import fmean

import torch

from cross_area_attention import _append_representatives


def _feature_stats(local, representative, name):
    local_norm = torch.linalg.vector_norm(local, dim=-1).mean()
    rep_norm = torch.linalg.vector_norm(representative, dim=-1).mean()
    return {
        f"{name}_local_l2_mean": local_norm,
        f"{name}_rep_l2_mean": rep_norm,
        f"{name}_rep_to_local_l2": rep_norm / local_norm.clamp_min(1e-12),
        f"{name}_local_feature_mean": local.mean(),
        f"{name}_rep_feature_mean": representative.mean(),
        f"{name}_local_feature_rms": local.square().mean().sqrt(),
        f"{name}_rep_feature_rms": representative.square().mean().sqrt(),
        f"{name}_local_feature_min": local.amin(),
        f"{name}_local_feature_max": local.amax(),
        f"{name}_rep_feature_min": representative.amin(),
        f"{name}_rep_feature_max": representative.amax(),
    }


def _attention_weights(scores):
    shifted = scores - scores.max(dim=-1, keepdim=True).values
    exponentials = shifted.exp()
    return exponentials / exponentials.sum(dim=-1, keepdim=True)


def summarize_attention(rows):
    """Average numeric observations over equal-sized image/module probes."""
    def aggregate(group):
        excluded = {"image_id", "layer_index", "variant", "feature_path"}
        fields = [key for key, value in group[0].items()
                  if key not in excluded and isinstance(value, (int, float))]
        return {"observations": len(group), **{key: fmean(row[key] for row in group) for key in fields}}

    by_case = defaultdict(list)
    by_layer = defaultdict(list)
    for row in rows:
        case = (row["feature_path"], row["variant"])
        by_case[case].append(row)
        by_layer[(*case, row["layer_index"])].append(row)
    return {
        "pooled_over_equal_sized_images_and_modules": [
            {"feature_path": case, "variant": mode, **aggregate(group)}
            for (case, mode), group in by_case.items()
        ],
        "per_module": [
            {"feature_path": case, "variant": mode, "layer_index": layer, **aggregate(group)}
            for (case, mode, layer), group in by_layer.items()
        ],
    }


@torch.inference_mode()
def observe(module, x, image_id, layer_index, variant):
    """Measure one module input under one pooling choice without mutating it.

    Attention-mass statistics use fractions in [0, 1]. Query-level quantiles
    and tails are taken over area, head, and spatial query within this input.
    """
    if variant not in ("avg", "max", "spatial_avg"):
        raise ValueError(f"Unknown pooling probe: {variant}")
    batch, channels, height, width = x.shape
    areas, heads, head_dim = module.area, module.num_heads, module.head_dim
    if areas != 4 or height * width % areas or x.dtype != torch.float32:
        raise ValueError("Probe requires the pilot's FP32, equal-area P4 layout")
    region_batch = batch * areas
    local_tokens = height * width // areas

    qk = module.qk(x).flatten(2).transpose(1, 2)
    qk = qk.reshape(region_batch, local_tokens, 2 * channels)
    query, key = qk.split(channels, dim=2)
    value = module.v(x).flatten(2).transpose(1, 2)
    value = value.reshape(region_batch, local_tokens, channels)
    key_extended = _append_representatives(key, batch, areas, variant, height=height, width=width)
    value_extended = _append_representatives(value, batch, areas, variant, height=height, width=width)
    key_tokens = key_extended.shape[1]
    rep_count = key_tokens - local_tokens
    reps_per_area = rep_count // areas
    other_rep_count = rep_count - reps_per_area
    uniform_per_token = 1 / key_tokens
    uniform_other_mass = other_rep_count / key_tokens

    # Each target area sees the same representatives for its image. Use
    # one target's copy when measuring the representative feature vectors.
    key_reps = key_extended.reshape(batch, areas, key_tokens, channels)[:, 0, local_tokens:]
    value_reps = value_extended.reshape(batch, areas, key_tokens, channels)[:, 0, local_tokens:]
    stats = _feature_stats(key, key_reps, "key")
    stats.update(_feature_stats(value, value_reps, "value"))

    query = query.transpose(1, 2).view(region_batch, heads, head_dim, local_tokens)
    key_heads = key_extended.transpose(1, 2).view(region_batch, heads, head_dim, key_tokens)
    value_heads = value_extended.transpose(1, 2).view(region_batch, heads, head_dim, key_tokens)
    scores = (query.transpose(-2, -1) @ key_heads) * (head_dim ** -0.5)
    local_scores, representative_scores = scores.split((local_tokens, rep_count), dim=-1)
    local_max = local_scores.amax(dim=-1)
    rep_max = representative_scores.amax(dim=-1)
    rep_log_odds = (
        representative_scores.logsumexp(dim=-1) - local_scores.logsumexp(dim=-1)
    )

    weights = _attention_weights(scores)
    rep_weights = weights[..., local_tokens:]
    rep_mass = rep_weights.sum(dim=-1)
    own_region = torch.eye(areas, device=x.device, dtype=torch.bool)
    own_region = own_region.repeat_interleave(reps_per_area, dim=1).repeat(batch, 1)
    other_mass = rep_weights.masked_fill(own_region[:, None, None, :], 0).sum(dim=-1)
    other_attention_mean = other_mass.mean()
    masses = torch.stack((rep_mass.flatten(), other_mass.flatten()))
    quantiles = torch.quantile(masses, x.new_tensor([0.50, 0.95]), dim=1)

    local_weights = _attention_weights(local_scores)
    local_output = value_heads[..., :local_tokens] @ local_weights.transpose(-2, -1)
    extended_output = value_heads @ weights.transpose(-2, -1)
    output_delta = torch.linalg.vector_norm(extended_output - local_output)
    local_output_norm = torch.linalg.vector_norm(local_output)
    stats.update({
        "local_logit_max_mean": local_max.mean(),
        "rep_logit_max_mean": rep_max.mean(),
        "rep_logit_excess_mean": (rep_max - local_max).mean(),
        "rep_logit_wins_fraction": (rep_max > local_max).float().mean(),
        "rep_attention_log_odds_mean": rep_log_odds.mean(),
        "rep_attention_mass_mean": rep_mass.mean(),
        "rep_attention_mass_p50": quantiles[0, 0],
        "rep_attention_mass_p95": quantiles[1, 0],
        "other_attention_mass_mean": other_attention_mean,
        "other_attention_per_token_mean": other_attention_mean / other_rep_count,
        "other_attention_vs_uniform": other_attention_mean / uniform_other_mass,
        "other_attention_mass_p50": quantiles[0, 1],
        "other_attention_mass_p95": quantiles[1, 1],
        "own_attention_mass_mean": (rep_mass - other_mass).mean(),
        "rep_attention_gt_50_fraction": (rep_mass > 0.50).float().mean(),
        "other_attention_gt_50_fraction": (other_mass > 0.50).float().mean(),
        "attention_output_relative_l2": output_delta / local_output_norm.clamp_min(1e-12),
    })
    values = torch.stack(tuple(stats.values())).tolist()
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError(f"Non-finite diagnosis on image {image_id}, layer {layer_index}: {variant}")
    return {
        "image_id": int(image_id),
        "layer_index": int(layer_index),
        "variant": variant,
        "queries_per_region": local_tokens,
        "heads": heads,
        "reps_per_area": reps_per_area,
        "other_rep_count": other_rep_count,
        "uniform_other_attention_mass": uniform_other_mass,
        "uniform_per_token_mass": uniform_per_token,
        **dict(zip(stats, values)),
    }
