# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""KV-cache group roles of a hybrid (recurrent + attention) model."""

from __future__ import annotations

from typing import Any


def _is_state_spec(spec: Any) -> bool:
    from vllm.v1.kv_cache_interface import MambaSpec

    return isinstance(spec, MambaSpec)


def attention_group_index(kv_cache_config: Any) -> int:
    """Index of the single paged-attention KV group.

    Beam attention (shared paged prompt + per-beam suffix) needs exactly one;
    recurrent-state groups are served by the replay path instead.
    """
    groups = kv_cache_config.kv_cache_groups
    found = [i for i, g in enumerate(groups) if not _is_state_spec(g.kv_cache_spec)]
    if len(found) != 1:
        raise ValueError(
            f"Beam execution needs exactly one attention KV cache group, found {len(found)}"
        )
    return found[0]


def state_group_indices(kv_cache_config: Any) -> tuple[int, ...]:
    """KV cache groups that hold one recurrent state block per request."""
    return tuple(
        i for i, g in enumerate(kv_cache_config.kv_cache_groups) if _is_state_spec(g.kv_cache_spec)
    )


def attention_block_size(kv_cache_config: Any) -> int:
    return int(
        kv_cache_config.kv_cache_groups[attention_group_index(kv_cache_config)]
        .kv_cache_spec.block_size
    )
