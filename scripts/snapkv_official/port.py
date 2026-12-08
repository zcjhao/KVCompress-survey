"""The official SnapKV implementation, ported from Transformers 4.37 to the pinned Transformers 5.2.

Upstream (FasterDecoding/SnapKV, vendored in upstream_snapkv_utils.py) patches
LlamaFlashAttention2.forward, which no longer exists in Transformers 5, and its 4.37 Llama code
cannot load Llama-3.1's "llama3" RoPE scaling. This file patches LlamaAttention.forward the same way:

- At prefill, the full prompt (context AND question) is attended with the full keys, and only the
  compressed keys/values are written to the cache. The observation window is the last
  `window_size` prompt tokens, so selection sees the question (query-aware), unlike kvpress.
- Decode steps append to the compressed cache as usual.

One deliberate change from upstream: upstream calls repeat_kv BEFORE caching, so it stores 32 query
heads' worth of keys for Llama-3.1's 8 KV heads (4x our full-cache baseline). Here the attention
scores of the 4 query heads that share a KV head are averaged before pooling and top-k, so the cache
keeps 8 KV heads. With num_key_value_groups == 1 this is exactly upstream's update_kv
(tests/snapkv_official checks this).

Usage:
    enable_snapkv(model)                         # patch once; layers without a budget behave as full cache
    set_budget(model, prompt_len, ratio=0.5)     # before each request; ratio = fraction evicted, as in kvpress
    disable_budget(model)                        # full-cache control through the same code path
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.llama import modeling_llama
from transformers.models.llama.modeling_llama import ALL_ATTENTION_FUNCTIONS, apply_rotary_pos_emb, eager_attention_forward, repeat_kv

from .upstream_snapkv_utils import SnapKVCluster

# Upstream defaults (init_snapkv in upstream_snapkv_utils.py).
WINDOW_SIZE = 32
KERNEL_SIZE = 5
POOLING = "avgpool"


def select_gqa(cluster: SnapKVCluster, query_states, key_states, value_states, num_key_value_groups: int):
    """upstream SnapKVCluster.update_kv, line for line, except the marked GQA step.

    query_states: (b, num_heads, q_len, d); key/value_states: (b, num_kv_heads, q_len, d), not repeated.
    """
    assert key_states.shape[-2] == query_states.shape[-2]
    bsz, num_heads, q_len, head_dim = query_states.shape
    if q_len < cluster.max_capacity_prompt:
        return key_states, value_states
    window = cluster.window_size
    keys_rep = repeat_kv(key_states, num_key_value_groups)
    attn_weights = torch.matmul(query_states[..., -window:, :], keys_rep.transpose(2, 3)) / math.sqrt(head_dim)
    mask = torch.full((window, window), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
    mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    attn_weights[:, :, -window:, -window:] += mask[None, None, :, :]
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_weights_sum = attn_weights[:, :, -window:, :-window].sum(dim=-2)
    # [GQA change] average the scores of the query heads that share each KV head.
    num_kv_heads = key_states.shape[1]
    attn_weights_sum = attn_weights_sum.view(bsz, num_kv_heads, num_key_value_groups, -1).mean(dim=2)
    if cluster.pooling == "avgpool":
        attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size=cluster.kernel_size, padding=cluster.kernel_size // 2, stride=1)
    elif cluster.pooling == "maxpool":
        attn_cache = F.max_pool1d(attn_weights_sum, kernel_size=cluster.kernel_size, padding=cluster.kernel_size // 2, stride=1)
    else:
        raise ValueError("Pooling method not supported")
    indices = attn_cache.topk(cluster.max_capacity_prompt - window, dim=-1).indices
    indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
    k_past_compress = key_states[:, :, :-window, :].gather(dim=2, index=indices)
    v_past_compress = value_states[:, :, :-window, :].gather(dim=2, index=indices)
    k_cur = key_states[:, :, -window:, :]
    v_cur = value_states[:, :, -window:, :]
    return torch.cat([k_past_compress, k_cur], dim=2), torch.cat([v_past_compress, v_cur], dim=2)


def _forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None,
             cache_position=None, **kwargs):
    """Transformers 5.2 LlamaAttention.forward plus the [SnapKV] branch (as in upstream's hijack)."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        cluster = getattr(self, "kv_cluster", None)
        if cluster is not None and past_key_values.get_seq_length(self.layer_idx) == 0:
            # [SnapKV] prefill: cache the compressed keys/values, attend with the full ones (as upstream).
            k_c, v_c = select_gqa(cluster, query_states, key_states, value_states, self.num_key_value_groups)
            past_key_values.update(k_c, v_c, self.layer_idx, cache_kwargs)
        else:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
    attn_output, attn_weights = attention_interface(
        self, query_states, key_states, value_states, attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout, scaling=self.scaling, **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


def enable_snapkv(model) -> None:
    """Patch LlamaAttention.forward. Until set_budget is called it behaves exactly like the original."""
    modeling_llama.LlamaAttention.forward = _forward
    for layer in model.model.layers:
        layer.self_attn.kv_cluster = None


def budget_tokens(prompt_len: int, ratio: float, window_size: int = WINDOW_SIZE) -> int:
    """Tokens kept for a prompt when a fraction `ratio` is evicted (kvpress's compression_ratio)."""
    return max(window_size + 1, round(prompt_len * (1 - ratio)))


def set_budget(model, prompt_len: int, ratio: float, window_size: int = WINDOW_SIZE,
               kernel_size: int = KERNEL_SIZE, pooling: str = POOLING) -> int:
    cap = budget_tokens(prompt_len, ratio, window_size)
    for layer in model.model.layers:
        layer.self_attn.kv_cluster = SnapKVCluster(window_size=window_size, max_capacity_prompt=cap,
                                                   kernel_size=kernel_size, pooling=pooling)
    return cap


def disable_budget(model) -> None:
    for layer in model.model.layers:
        layer.self_attn.kv_cluster = None
