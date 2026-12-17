"""Geometry of the published DeepSeek-V4.1-Flash-1017 text backbone."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Self


@dataclass(frozen=True, slots=True, kw_only=True)
class DeepSeekV41Config:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    rope_head_dim: int
    sliding_window: int
    compress_ratios: tuple[int, ...]
    kv_source_layers: tuple[int, ...]
    index_source_layers: tuple[int, ...]
    index_topk: int
    index_head_dim: int
    num_routed_experts: int
    num_experts_per_token: int
    moe_intermediate_size: int
    hc_mult: int
    expert_dtype: str
    candidate_source_layer: int
    candidate_topk_blocks: int
    candidate_block_size: int
    engram_layer_ids: tuple[int, ...]
    engram_num_embeddings: tuple[int, ...]
    engram_max_ngram_size: int
    engram_n_heads: int
    engram_head_dim: int
    dspark_block_size: int
    dspark_noise_token_id: int
    dspark_target_layer_ids: tuple[int, ...]
    dspark_markov_rank: int
    rms_norm_eps: float
    rope_theta: float
    compress_rope_theta: float
    rope_factor: float
    rope_original_max_position: int
    rope_beta_fast: float
    rope_beta_slow: float
    index_n_heads: int
    n_shared_experts: int
    routed_scaling_factor: float
    swiglu_limit: float
    hc_sinkhorn_iters: int
    hc_eps: float
    engram_vocab_size: int
    engram_pad_token_id: int
    engram_compressed_vocab_size: int
    num_nextn_predict_layers: int
    dspark_n_routed_experts: int
    dspark_num_experts_per_tok: int

    @classmethod
    def from_hugging_face(cls, values: dict[str, Any]) -> Self:
        if values.get("model_type") != "deepseek_v41":
            raise ValueError("expected a deepseek_v41 checkpoint")
        quant = values["quantization_config"]
        if (
            quant.get("weight_block_size") != [32, 32]
            or quant.get("scale_fmt") != "ue8m0"
        ):
            raise ValueError("DeepSeek-V4.1 requires 32x32 UE8M0 FP8 weights")
        text = values["text_config"]
        renamed = {
            "rope_head_dim": "qk_rope_head_dim",
            "kv_source_layers": "kv_source_layer_ids",
            "index_source_layers": "index_source_layer_ids",
            "num_routed_experts": "n_routed_experts",
            "num_experts_per_token": "num_experts_per_tok",
            "candidate_source_layer": "candidate_source_layer_id",
        }
        rope = text.get("rope_scaling") or {}
        if rope.get("rope_type") != "yarn":
            raise ValueError("DeepSeek-V4.1 requires YaRN rope scaling")
        scaled = {
            "rope_factor": rope["factor"],
            "rope_original_max_position": rope["original_max_position_embeddings"],
            "rope_beta_fast": rope["beta_fast"],
            "rope_beta_slow": rope["beta_slow"],
        }
        if text.get("scoring_func") != "sqrtsoftplus":
            raise ValueError("DeepSeek-V4.1 requires sqrtsoftplus routing")
        arrays = {
            "compress_ratios",
            "kv_source_layers",
            "index_source_layers",
            "engram_layer_ids",
            "engram_num_embeddings",
            "dspark_target_layer_ids",
        }
        data: dict[str, Any] = {}
        for name in cls.__dataclass_fields__:
            if name == "expert_dtype":
                value = quant["expert_dtype"]
            elif name in scaled:
                value = scaled[name]
            else:
                value = text[renamed.get(name, name)]
            data[name] = tuple(value) if name in arrays else value
        config = cls(**data)
        config.validate()
        return config

    def validate(self) -> None:
        for name in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "head_dim",
            "q_lora_rank",
            "o_lora_rank",
            "o_groups",
            "rope_head_dim",
            "sliding_window",
            "index_topk",
            "num_routed_experts",
            "num_experts_per_token",
            "moe_intermediate_size",
            "hc_mult",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            self.head_dim != 512
            or self.index_head_dim != 128
            or self.sliding_window != 128
        ):
            raise ValueError(
                "DeepSeek-V4.1 paged MLA requires D512/indexD128/window128"
            )
        if (
            self.num_attention_heads % self.o_groups
            or self.head_dim <= self.rope_head_dim
        ):
            raise ValueError("invalid DeepSeek-V4.1 attention geometry")
        if self.num_key_value_heads != 1:
            raise ValueError("DeepSeek-V4.1 MLA requires one KV head")
        if self.expert_dtype != "fp4":
            raise ValueError("DeepSeek-V4.1 requires FP4 experts")
        # THE COMBINE COLLECTS AT MOST 8 ROUTES A TOKEN. `ds_xcomb.c` declares `int rows[8], exps[8]` and fills
        # them with `for (int k = 0; k < R && k < 8; k++)`, so a token with more routes stores the first eight and
        # SILENTLY DROPS the rest -- no error, a sum that is merely short one expert, which is the worst shape a
        # numerical fault can have. `R == 8` is fine (k runs 0..7, so all eight are stored), which is why this is
        # `<= 8` and not `< 8`.
        #
        # CHECKED HERE, AT CONFIG CONSTRUCTION, because the hazard arrives as a CHECKPOINT and touches no code:
        # `from_hugging_face` ends with `validate()`, and `runner.py` builds every load's config through it, so a
        # 9-route checkpoint is refused before a card is claimed. A test over the kernel source cannot cover this
        # -- it would compare the kernel's 8 against whatever number the test itself wrote down.
        if self.num_experts_per_token > 8:
            raise ValueError(
                "DeepSeek-V4.1 routes at most 8 experts a token: ds_xcomb.c collects rows[8] with "
                "`for (int k = 0; k < R && k < 8; k++)` and silently drops the rest "
                f"(configured {self.num_experts_per_token})"
            )
        if len(self.compress_ratios) < self.num_hidden_layers or any(
            r not in (0, 1, 2) for r in self.compress_ratios
        ):
            raise ValueError("DeepSeek-V4.1 compression ratios must be 0, 1, or 2")
        for owners in (self.kv_source_layers, self.index_source_layers):
            if not owners or tuple(sorted(set(owners))) != owners:
                raise ValueError(
                    "source layers must be nonempty and strictly increasing"
                )
            if any(
                not 0 <= x < self.num_hidden_layers or not self.compress_ratios[x]
                for x in owners
            ):
                raise ValueError(
                    "source layers must belong to compressed backbone layers"
                )
        if not set(self.kv_source_layers) <= set(self.index_source_layers):
            raise ValueError("every KV source must also produce index keys")
        for layer, ratio in enumerate(self.compress_ratios[: self.num_hidden_layers]):
            if ratio:
                owner = self.kv_owner(layer)
                if owner is None or self.index_owner(layer) is None:
                    raise ValueError(
                        "compressed attention needs preceding KV and index sources"
                    )
                if self.compress_ratios[owner] != ratio:
                    raise ValueError(
                        "shared KV sources must have the consumer compression ratio"
                    )
        if len(self.engram_layer_ids) != len(self.engram_num_embeddings):
            raise ValueError("Engram tables must match Engram layers")
        if any(
            not 0 <= x < self.num_hidden_layers
            for x in (*self.engram_layer_ids, *self.dspark_target_layer_ids)
        ):
            raise ValueError("Engram/DSpark layer is outside the backbone")

    def kv_owner(self, layer: int) -> int | None:
        return next((x for x in reversed(self.kv_source_layers) if x <= layer), None)

    def index_owner(self, layer: int) -> int | None:
        return next((x for x in reversed(self.index_source_layers) if x <= layer), None)

    def validate_tensor_parallel(self, size: int) -> None:
        """Each rank holds an equal share of the query heads and of the output groups. The one
        KV head is the same on every rank."""
        if type(size) is not int or size <= 0:
            raise ValueError("tensor parallel size must be a positive integer")
        if self.num_attention_heads % size or self.o_groups % size:
            raise ValueError(
                f"{size} ranks must divide {self.num_attention_heads} heads and "
                f"{self.o_groups} output groups"
            )
        if self.moe_intermediate_size % (32 * size):
            raise ValueError(
                f"{size} ranks must divide the expert width into 32-element blocks"
            )
