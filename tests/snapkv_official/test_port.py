"""CPU tests for the SnapKV port on a tiny random Llama. Run from the repo root:

    python -m unittest discover -s tests/snapkv_official -v
"""

import sys
import unittest
from pathlib import Path

import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM
from transformers.models.llama import modeling_llama

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from snapkv_official import disable_budget, enable_snapkv, select_gqa, set_budget  # noqa: E402
from snapkv_official.upstream_snapkv_utils import SnapKVCluster  # noqa: E402

ORIGINAL_FORWARD = modeling_llama.LlamaAttention.forward


def tiny_model(num_kv_heads=2):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=num_kv_heads, max_position_embeddings=1024,
                      rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                    "high_freq_factor": 4.0, "original_max_position_embeddings": 256})
    cfg._attn_implementation = "sdpa"
    return LlamaForCausalLM(cfg).eval()


@torch.inference_mode()
def prefill_and_decode(model, ids, steps=4):
    """Greedy decode with explicit positions (the cache is shorter than the sequence after eviction)."""
    cache = DynamicCache()
    out = model(input_ids=ids, past_key_values=cache, logits_to_keep=1)
    logits = [out.logits[:, -1]]
    tok = out.logits[:, -1:].argmax(-1)
    for i in range(steps):
        pos = torch.tensor([[ids.shape[1] + i]])
        out = model(input_ids=tok, past_key_values=cache, position_ids=pos, logits_to_keep=1)
        logits.append(out.logits[:, -1])
        tok = out.logits[:, -1:].argmax(-1)
    return torch.stack(logits, 1), cache


class TestPort(unittest.TestCase):
    def tearDown(self):
        modeling_llama.LlamaAttention.forward = ORIGINAL_FORWARD

    def test_matches_upstream_without_gqa(self):
        """With one query head per KV head, select_gqa is upstream's update_kv exactly."""
        torch.manual_seed(1)
        q, k, v = (torch.randn(1, 4, 300, 16) for _ in range(3))
        cluster = SnapKVCluster(window_size=32, max_capacity_prompt=100, kernel_size=5, pooling="avgpool")
        k_up, v_up = cluster.update_kv(k, q, v, None, 1)
        k_us, v_us = select_gqa(cluster, q, k, v, 1)
        torch.testing.assert_close(k_us, k_up, rtol=0, atol=0)
        torch.testing.assert_close(v_us, v_up, rtol=0, atol=0)

    def test_no_budget_is_original(self):
        ids = torch.randint(0, 128, (1, 200))
        ref, _ = prefill_and_decode(tiny_model(), ids)
        model = tiny_model()
        enable_snapkv(model)
        got, _ = prefill_and_decode(model, ids)
        torch.testing.assert_close(got, ref)

    def test_full_budget_is_original(self):
        """Keeping every token only reorders the cache, which attention ignores."""
        ids = torch.randint(0, 128, (1, 200))
        ref, _ = prefill_and_decode(tiny_model(), ids)
        model = tiny_model()
        enable_snapkv(model)
        set_budget(model, prompt_len=200, ratio=0.0)
        got, _ = prefill_and_decode(model, ids)
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    def test_half_budget_cache_shape(self):
        ids = torch.randint(0, 128, (1, 200))
        model = tiny_model(num_kv_heads=2)
        enable_snapkv(model)
        cap = set_budget(model, prompt_len=200, ratio=0.5)
        self.assertEqual(cap, 100)
        _, cache = prefill_and_decode(model, ids, steps=4)
        for layer in cache.layers:
            self.assertEqual(tuple(layer.keys.shape), (1, 2, cap + 4, 16))  # 2 KV heads kept, not 4
        disable_budget(model)
        _, cache = prefill_and_decode(model, ids, steps=0)
        self.assertEqual(cache.layers[0].keys.shape[2], 200)

    def test_keeps_window_and_attended_token(self):
        """The observation window is always kept, and a token the window attends to strongly survives."""
        model = tiny_model(num_kv_heads=4)  # one query head per KV head
        enable_snapkv(model)
        attn = model.model.layers[0].self_attn
        cap = set_budget(model, prompt_len=300, ratio=0.75)
        torch.manual_seed(2)
        q = torch.randn(1, 4, 300, 16) * 0.01
        k = torch.randn(1, 4, 300, 16) * 0.01
        v = torch.arange(300.0).view(1, 1, 300, 1).expand(1, 4, 300, 16).clone()
        k[:, :, 10] = q[:, :, -32:].mean(2) * 1e4  # token 10 matches every window query
        k_c, v_c = select_gqa(attn.kv_cluster, q, k, v, 1)
        kept = set(v_c[0, 0, :, 0].long().tolist())
        self.assertEqual(len(kept), cap)
        self.assertIn(10, kept)
        self.assertTrue(set(range(268, 300)) <= kept)


if __name__ == "__main__":
    unittest.main()
