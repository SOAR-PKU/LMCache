# SPDX-License-Identifier: Apache-2.0
"""Derived CPU metadata for append-only lanes; never a KV-residency cache."""

# Standard
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Third Party
    from vllm.multimodal.inputs import PlaceholderRange

    # First Party
    from lmcache.v1.token_database import ChunkedTokenDatabase


@dataclass
class LaneTokenHashCache:
    """Reuse complete chained chunk hashes, not the lookup server's results."""

    _database: object = None
    _tokens: list[int] = field(default_factory=list)
    _hashes: list[int] = field(default_factory=list)

    def get_chunks(
        self, tokens: list[int], database: "ChunkedTokenDatabase"
    ) -> tuple[list[int], list[int]]:
        chunk_size = database.chunk_size
        retained = len(self._hashes) * chunk_size
        if (
            self._database is not database
            or len(tokens) < retained
            or tokens[:retained] != self._tokens
        ):
            self._database = database
            self._tokens = []
            self._hashes = []
            retained = 0

        prefix_hash = self._hashes[-1] if self._hashes else database._get_init_hash()
        complete_end = len(tokens) // chunk_size * chunk_size
        for start in range(retained, complete_end, chunk_size):
            prefix_hash = database._hash_tokens(
                tokens[start : start + chunk_size], prefix_hash
            )
            self._hashes.append(prefix_hash)
        self._tokens.extend(tokens[retained:complete_end])

        hashes = self._hashes.copy()
        offsets = [chunk_size] * len(hashes)
        if database.save_unfull_chunk and complete_end < len(tokens):
            hashes.append(database._hash_tokens(tokens[complete_end:], prefix_hash))
            offsets.append(len(tokens) - complete_end)
        return hashes, offsets


@dataclass
class LaneTokenCache:
    """Share MM-key tokens between lookup and immutable step metadata.

    An older step may request a shorter prefix after a newer logical snapshot
    was cached. Validate the visible raw/MM prefix, return a separate list, and
    retain the longer cache. Changes rebuild derived data; the tracker remains
    responsible for rejecting invalid mutable-prompt updates.
    """

    _raw_tokens: list[int] = field(default_factory=list)
    _key_tokens: list[int] = field(default_factory=list)
    _mm_identity: tuple[tuple[str, int, int], ...] = ()
    hash_cache: LaneTokenHashCache = field(default_factory=LaneTokenHashCache)

    @staticmethod
    def _visible_mm(
        identity: tuple[tuple[str, int, int], ...], length: int
    ) -> tuple[tuple[str, int, int], ...]:
        return tuple(
            (key, start, min(start + size, length))
            for key, start, size in identity
            if start < length and size > 0
        )

    def get_token_ids(
        self,
        tokens: list[int],
        mm_hashes: list[str],
        mm_positions: list["PlaceholderRange"],
    ) -> list[int]:
        identity = tuple(
            (key, position.offset, position.length)
            for key, position in zip(mm_hashes, mm_positions, strict=True)
        )
        if any(start < 0 or size < 0 for _, start, size in identity):
            raise ValueError("Multimodal placeholder ranges must be nonnegative")

        overlap = min(len(tokens), len(self._raw_tokens))
        same_raw = tokens[:overlap] == self._raw_tokens[:overlap]
        same_mm = self._visible_mm(identity, overlap) == self._visible_mm(
            self._mm_identity, overlap
        )
        compatible = same_raw and same_mm
        if compatible and len(tokens) <= len(self._raw_tokens):
            return self._key_tokens[: len(tokens)]

        start = len(self._raw_tokens) if compatible else 0
        suffix = tokens[start:]
        for key, offset, size in identity:
            left = max(start, offset)
            right = min(len(tokens), offset + size)
            if left < right:
                suffix[left - start : right - start] = [int(key, 16) & 0xFFFF] * (
                    right - left
                )
        if compatible:
            self._raw_tokens.extend(tokens[start:])
            self._key_tokens.extend(suffix)
        else:
            self._raw_tokens = tokens.copy()
            self._key_tokens = suffix
        self._mm_identity = identity
        return self._key_tokens.copy()
