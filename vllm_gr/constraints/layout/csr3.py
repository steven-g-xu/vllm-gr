# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""The current six-table CSR layout, expressed through the layout contract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from vllm_gr.constraints.layout.protocol import LayoutMeta
from vllm_gr.constraints.table import (
    CONSTRAINT_TABLE_TENSOR_NAMES,
    ConstraintTable,
    trie_pair_key,
    trie_row,
    validate_constraint_table,
)


def csr3_table_set(table: ConstraintTable, trie_id: int) -> dict[str, np.ndarray]:
    """Return one root's six operator tables, rebased to that root.

    A single-trie table is returned unchanged; the artifact already uses the
    operator ABI. A multi-trie table is sliced and rebased without modifying
    the artifact.
    """

    if type(trie_id) is not int:
        raise ValueError(f"trie_id must be an integer, got {trie_id!r}")
    if not 0 <= trie_id < table.metadata.trie_count:
        raise ValueError("trie_id is outside the constraint table")
    if table.metadata.trie_count == 1:
        return {name: getattr(table, name) for name in CONSTRAINT_TABLE_TENSOR_NAMES}
    vocab = table.metadata.vocab_size
    first_begin, first_end = table.root_offsets[trie_id : trie_id + 2]
    md = table.metadata
    stride = md.row_stride
    window = table.prefix1_offsets[trie_id * stride : (trie_id + 1) * stride + 1]
    if stride == vocab:
        offsets1 = window
    else:  # expand the compact window to the dense per-trie [V + 1] operator ABI
        offsets1 = np.empty(vocab + 1, dtype=np.int32)
        offsets1[: md.first_base] = window[0]
        offsets1[md.first_base : md.first_base + stride + 1] = window
        offsets1[md.first_base + stride + 1 :] = window[-1]
    begin1, end1 = int(offsets1[0]), int(offsets1[-1])
    root_key = trie_pair_key(trie_id, vocab, 0, 0)
    pair_begin, pair_end = np.searchsorted(
        table.prefix1_pair_keys, [root_key, trie_pair_key(trie_id + 1, vocab, 0, 0)]
    )
    offsets2 = table.prefix2_value_offsets[pair_begin : pair_end + 1]
    begin2, end2 = int(offsets2[0]), int(offsets2[-1])
    return {
        "first_token_ids": table.first_token_ids[first_begin:first_end],
        "prefix1_offsets": offsets1 - begin1,
        "prefix1_values": table.prefix1_values[begin1:end1],
        "prefix1_pair_keys": table.prefix1_pair_keys[pair_begin:pair_end] - root_key,
        "prefix2_value_offsets": offsets2 - begin2,
        "prefix2_values": table.prefix2_values[begin2:end2],
    }


@dataclass(frozen=True, slots=True)
class Csr3Layout:
    """Three-level CSR tables: root list, pair list, third-token list."""

    table: ConstraintTable

    @classmethod
    def from_table(cls, table: ConstraintTable) -> Csr3Layout:
        return cls(table)

    @property
    def meta(self) -> LayoutMeta:
        metadata = self.table.metadata
        return LayoutMeta(
            format=metadata.format,
            depth=3,
            trie_count=metadata.trie_count,
            vocab_size=metadata.vocab_size,
            max_prefix1_degree=metadata.max_prefix1_degree,
            max_prefix2_degree=metadata.max_prefix2_degree,
        )

    def validate(self) -> None:
        validate_constraint_table(self.table)

    def root_key(self, trie_id: int) -> int:
        if type(trie_id) is not int:
            raise ValueError(f"trie_id must be an integer, got {trie_id!r}")
        if not 0 <= trie_id < self.meta.trie_count:
            raise ValueError("trie_id is outside the constraint table")
        return trie_pair_key(trie_id, self.meta.vocab_size, 0, 0)

    def table_set(self, trie_id: int = 0) -> Mapping[str, np.ndarray]:
        return csr3_table_set(self.table, trie_id)

    def candidate_counts(
        self,
        prefixes: np.ndarray,
        step: int,
        roots: np.ndarray | None = None,
    ) -> np.ndarray:
        if isinstance(step, bool) or step not in (0, 1, 2):
            raise ValueError(f"step must be 0, 1, or 2, got {step!r}")
        rows = np.asarray(prefixes, dtype=np.int64)
        if rows.ndim != 2 or rows.shape[1] < 1:
            raise ValueError("prefixes must be a 2-D array with at least one column")
        if step >= 2 and rows.shape[1] < 2:
            raise ValueError("step 2 requires prefixes with at least two columns")
        count = rows.shape[0]
        vocab = self.meta.vocab_size
        if roots is None:
            if self.meta.trie_count > 1:
                raise ValueError("multi-trie candidate counts require roots")
            trie_ids = np.zeros(count, dtype=np.int64)
        else:
            roots_array = np.asarray(roots)
            if roots_array.ndim != 1:
                raise ValueError("roots must be a 1-D array")
            if not np.issubdtype(roots_array.dtype, np.integer):
                raise ValueError("roots must contain integers")
            trie_ids = roots_array.astype(np.int64, copy=False)
            if trie_ids.size != count:
                raise ValueError("roots must contain one Trie ID per row")
            if count and (trie_ids.min() < 0 or trie_ids.max() >= self.meta.trie_count):
                raise ValueError("trie_id is outside the constraint table")

        if step == 0:
            # Index first, then cast the selected slice: casting the whole
            # offset array would allocate a table-sized copy per call.
            offsets = self.table.root_offsets
            return offsets[trie_ids + 1].astype(np.int64) - offsets[trie_ids].astype(np.int64)

        first = rows[:, 0]
        valid = (first >= 0) & (first < vocab)
        safe_first = np.clip(first, 0, max(vocab - 1, 0))
        md = self.table.metadata
        valid = valid & (first >= md.first_base) & (first < md.first_base + md.row_stride)
        row_ids = trie_ids * md.row_stride + np.clip(first - md.first_base, 0, md.row_stride - 1)
        if step == 1:
            offsets1 = self.table.prefix1_offsets
            counts = offsets1[row_ids + 1].astype(np.int64) - offsets1[row_ids].astype(np.int64)
            return np.where(valid, counts, 0)

        keys = self.table.prefix1_pair_keys
        if keys.size == 0:
            return np.zeros(count, dtype=np.int64)
        second = rows[:, 1]
        valid = valid & (second >= 0) & (second < vocab)
        queries = (trie_ids * vocab + safe_first) * vocab + np.clip(second, 0, max(vocab - 1, 0))
        positions = np.searchsorted(keys, queries)
        in_range = positions < keys.size
        safe_positions = np.clip(positions, 0, keys.size - 1)
        found = in_range & (keys[safe_positions] == queries)
        offsets2 = self.table.prefix2_value_offsets
        counts = offsets2[safe_positions + 1].astype(np.int64) - offsets2[safe_positions].astype(
            np.int64
        )
        return np.where(valid & found, counts, 0)
