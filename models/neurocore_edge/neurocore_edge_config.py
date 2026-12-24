"""Dependency-free canonical NeuroCore-Edge v0.3.2 architecture configuration.

Keep this module free of torch imports so metadata consumers (including the
Shared Tensor Atlas ingestion process) can inspect the exact model dimensions
without installing or loading the model runtime.
"""
from __future__ import annotations

from dataclasses import dataclass

@dataclass
class NeuroCoreEdgeConfig:
    vocab_size: int = 65536
    hidden_size: int = 2048
    num_hidden_layers: int = 24  # effective operation count, not unique blocks
    num_experts: int = 20
    experts_per_token: int = 2
    expert_intermediate_size: int = 2899
    attention_heads: int = 16
    kv_heads: int = 4
    sliding_window: int = 2048
    recurrent_state_size: int = 128
    router_aux_loss_coefficient: float = 0.01
    prelude_layers: int = 2
    core_unique_layers: int = 4
    core_repeats: int = 5
    coda_layers: int = 2
    meta_token_count: int = 128
    rope_theta: float = 10000.0
    global_attention_layers: tuple[int, ...] = (7, 15, 23)

    def __post_init__(self):
        if self.hidden_size % self.attention_heads:
            raise ValueError("hidden_size must be divisible by attention_heads")
        if self.attention_heads % self.kv_heads:
            raise ValueError("attention_heads must be divisible by kv_heads")
        if not 1 <= self.experts_per_token <= self.num_experts:
            raise ValueError("experts_per_token must be in [1, num_experts]")
        if self.kv_heads > self.attention_heads:
            raise ValueError("kv_heads cannot exceed attention_heads")
        if self.prelude_layers < 0 or self.core_unique_layers < 1 or self.coda_layers < 0:
            raise ValueError("sandwich block counts are invalid")
        if self.core_repeats < 1:
            raise ValueError("core_repeats must be positive")
        expected_unique = self.prelude_layers + self.core_unique_layers + self.coda_layers
        expected_effective = self.prelude_layers + self.core_unique_layers * self.core_repeats + self.coda_layers
        if expected_effective != self.num_hidden_layers:
            raise ValueError(
                f"num_hidden_layers must equal effective sandwich depth "
                f"({expected_effective}), got {self.num_hidden_layers}"
            )
        if self.meta_token_count < 0:
            raise ValueError("meta_token_count cannot be negative")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive")
        if any(i < 0 or i >= expected_effective for i in self.global_attention_layers):
            raise ValueError("global attention layer index outside effective depth")

