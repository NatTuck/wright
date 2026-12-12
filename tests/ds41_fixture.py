"""The DeepSeek-V4.1-Flash-1017 geometry, inline, shared by the host guards.

Inline so the guards run with no checkpoint on the box (CI has none): the fill test file carries a
module-level skipif for the checkpoint, and a guard that skips where it matters is not a guard.
`tests/test_ds41_graph_reads.py::test_the_fixture_matches_the_checkpoint` compares this fixture against a
checkpoint's own `config.json` whenever one is present, and skips WITH A REASON when there is not -- so the
numbers below are checked by something, in one place, rather than restated in each test file.
"""

from __future__ import annotations


def config():
    """The published checkpoint's geometry, field for field.

    It is the DeepSeek-V4.1-Flash-1017 config's own numbers -- EVERY field of it, not the subset the guards
    happen to read today, because a fixture that is right about ten fields and wrong about eleven is how a
    sweep ends up reporting on a model that does not exist;
    `test_ds41_graph_reads.py::test_the_fixture_matches_the_checkpoint` checks them against the
    checkpoint's `config.json` when one is present.
    """
    from resin.models.deepseek_v41 import DeepSeekV41Config

    return DeepSeekV41Config(
        vocab_size=129280,
        hidden_size=5120,
        num_hidden_layers=40,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        rope_head_dim=64,
        sliding_window=128,
        # 40 backbone layers + the 3 DSpark stages, exactly as the checkpoint carries it
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0),
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
        index_topk=512,
        index_head_dim=128,
        num_routed_experts=384,
        num_experts_per_token=6,
        moe_intermediate_size=2304,
        hc_mult=4,
        expert_dtype="fp4",
        candidate_source_layer=20,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        engram_layer_ids=(1, 14),
        engram_num_embeddings=(384006168, 384016682),
        engram_max_ngram_size=4,
        engram_n_heads=8,
        engram_head_dim=256,
        dspark_block_size=5,
        dspark_noise_token_id=128799,
        dspark_target_layer_ids=(37, 38, 39),
        dspark_markov_rank=256,
        rms_norm_eps=1e-20,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        rope_factor=16.0,
        rope_original_max_position=65536,
        rope_beta_fast=32.0,
        rope_beta_slow=1.0,
        index_n_heads=32,
        n_shared_experts=1,
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        engram_vocab_size=16000000,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=99092,
        num_nextn_predict_layers=3,
        dspark_n_routed_experts=128,
        dspark_num_experts_per_tok=3,
    )
