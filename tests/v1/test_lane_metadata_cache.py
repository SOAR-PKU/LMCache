# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
import threading

# Third Party
from vllm.multimodal.inputs import PlaceholderRange
from vllm.sampling_params import SamplingParams
import msgspec
import pytest
import torch

# First Party
from lmcache.integration.vllm.lane_metadata import LaneTokenCache, LaneTokenHashCache
from lmcache.integration.vllm.utils import apply_mm_hashes_to_token_ids
from lmcache.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorV1Impl,
    ReqMeta,
    RequestTracker,
)
from lmcache.v1.lookup_client.lmcache_lookup_client import LMCacheLookupClient
from lmcache.v1.token_database import ChunkedTokenDatabase


def _reference(tokens, hashes, positions):
    tensor = torch.tensor(tokens, dtype=torch.long)
    apply_mm_hashes_to_token_ids(tensor, hashes, positions)
    return tensor.tolist()


def test_append_matches_tensor_reference_and_does_not_mutate_old_snapshot():
    cache = LaneTokenCache()
    positions = [PlaceholderRange(2, 4), PlaceholderRange(5, 3)]
    hashes = ["010001", "ffff"]
    old = cache.get_token_ids(list(range(4)), hashes, positions)
    raw_storage = cache._raw_tokens
    key_storage = cache._key_tokens

    for size in (5, 6, 8, 12):
        tokens = list(range(size))
        result = cache.get_token_ids(tokens, hashes, positions)
        assert result == _reference(tokens, hashes, positions)
        assert result is not cache._key_tokens
        assert tokens == list(range(size))
        assert cache._raw_tokens is raw_storage
        assert cache._key_tokens is key_storage
    assert old == [0, 1, 1, 1]


@pytest.mark.parametrize("change", ["raw", "hash", "offset", "length", "remove"])
def test_same_length_changes_invalidate_derived_prefix(change):
    cache = LaneTokenCache()
    tokens = list(range(8))
    hashes = ["ffff"]
    positions = [PlaceholderRange(2, 3)]
    cache.get_token_ids(tokens, hashes, positions)
    if change == "raw":
        tokens[0] = 99
    elif change == "hash":
        hashes[0] = "1234"
    elif change == "offset":
        positions = [PlaceholderRange(3, 3)]
    elif change == "length":
        positions = [PlaceholderRange(2, 4)]
    else:
        hashes, positions = [], []
    assert cache.get_token_ids(tokens, hashes, positions) == _reference(
        tokens, hashes, positions
    )


def test_older_short_step_preserves_newer_cache_and_future_mm_items():
    cache = LaneTokenCache()
    tokens = list(range(12))
    hashes = ["abcd", "ffff"]
    positions = [PlaceholderRange(2, 2), PlaceholderRange(8, 2)]
    latest = cache.get_token_ids(tokens, hashes, positions)
    storage = cache._key_tokens
    assert cache.get_token_ids(tokens[:4], hashes[:1], positions[:1]) == latest[:4]
    assert cache._key_tokens is storage
    assert len(storage) == 12
    assert cache.get_token_ids(tokens, hashes, positions) == latest


def test_new_mm_item_inside_existing_prefix_rebuilds():
    cache = LaneTokenCache()
    tokens = list(range(8))
    cache.get_token_ids(tokens, [], [])
    positions = [PlaceholderRange(2, 2)]
    assert cache.get_token_ids(tokens + [9], ["ffff"], positions) == _reference(
        tokens + [9], ["ffff"], positions
    )


@pytest.mark.parametrize("save_partial", [True, False])
def test_chunk_hashes_match_production_including_append_rollback_and_rewrite(
    save_partial,
):
    database = ChunkedTokenDatabase()
    database.chunk_size = 4
    database.save_unfull_chunk = save_partial
    cache = LaneTokenHashCache()
    samples = [list(range(size)) for size in (0, 3, 4, 7, 8, 9, 12, 6, 12)]
    samples += [[99] + list(range(1, 12))]
    for tokens in samples:
        chunks = list(database.process_tokens(tokens, make_key=False))
        assert cache.get_chunks(tokens, database) == (
            [key for _, _, key in chunks],
            [end - start for start, end, _ in chunks],
        )


def test_complete_chunk_hashes_are_reused(monkeypatch):
    database = ChunkedTokenDatabase()
    database.chunk_size = 4
    database.save_unfull_chunk = True
    original = database._hash_tokens
    calls = []

    def hashed(tokens, prefix):
        calls.append(list(tokens))
        return original(tokens, prefix)

    monkeypatch.setattr(database, "_hash_tokens", hashed)
    cache = LaneTokenHashCache()
    cache.get_chunks(list(range(8)), database)
    assert len(calls) == 2
    cache.get_chunks(list(range(8)), database)
    assert len(calls) == 2
    cache.get_chunks(list(range(12)), database)
    assert calls == [list(range(4)), list(range(4, 8)), list(range(8, 12))]


def test_lookup_and_reqmeta_share_cache_without_changing_override_or_presence():
    calls = []

    class Lookup:
        def lookup(self, token_ids, lookup_id, request_configs=None):
            calls.append(token_ids.copy())
            return 4

    adapter = object.__new__(LMCacheConnectorV1Impl)
    adapter.kv_role = "kv_both"
    adapter._requests_priority = {}
    adapter._lane_token_caches = {}
    adapter._lane_metadata_cache_enabled = True
    adapter.lookup_client = Lookup()
    adapter.skip_last_n_tokens = 0
    adapter.load_specs = {}
    tokens = list(range(8))
    positions = [PlaceholderRange(2, 2)]
    request = SimpleNamespace(
        request_id="lane",
        prompt_token_ids=tokens,
        num_tokens=8,
        mm_hashes=["ffff"],
        mm_positions=positions,
        is_streaming_anchor=True,
        sampling_params=SamplingParams(max_tokens=1),
    )
    assert adapter.get_num_new_matched_tokens(request, 0) == 4
    cache = adapter._lane_token_caches["lane"]
    tracker = RequestTracker(
        "lane",
        8,
        tokens,
        [0, 1],
        mm_hashes=["ffff"],
        mm_positions=positions,
        lane_token_cache=cache,
    )
    meta = ReqMeta.from_request_tracker(tracker, 4, 4)
    assert meta.token_ids == calls[0]
    assert meta.token_ids is not cache._key_tokens
    adapter.get_num_new_matched_tokens(request, 0)
    assert len(calls) == 2

    request.lmcache_lookup_token_ids = [101, 102]
    adapter.get_num_new_matched_tokens(request, 0)
    assert calls[-1] == [101, 102]
    assert cache._raw_tokens == tokens
    adapter.request_finished(request, [])
    assert not adapter._lane_token_caches


def test_sync_lookup_reuses_hashes_but_queries_fresh_presence_after_alloc():
    class Socket:
        responses = iter([8, 0])
        sent = []

        def send_multipart(self, message, copy=False):
            self.sent.append(message)

        def recv(self):
            return next(self.responses).to_bytes(4, "big")

    client = object.__new__(LMCacheLookupClient)
    client.encoder = msgspec.msgpack.Encoder()
    client.sockets = [Socket()]
    client.socket_ranks = [0]
    client.lookup_lock = threading.Lock()
    client.lookup_timeout_ms = 1000
    client.reqs_status = {}
    client.enable_blending = False
    client.token_database = ChunkedTokenDatabase()
    client.token_database.chunk_size = 4
    cache = LaneTokenHashCache()
    tokens = list(range(8))
    assert client.lookup_with_token_cache(tokens, "lane", {"tag": 1}, cache) == 8
    client.clear_lookup_status("lane")
    assert client.lookup_with_token_cache(tokens, "lane", {"tag": 2}, cache) == 0
    sent = client.sockets[0].sent
    assert len(sent) == 2
    assert sent[0][:2] == sent[1][:2]
    assert sent[0][3] != sent[1][3]


def test_new_tracker_shares_lookup_cache_and_finished_output_reclaims_it():
    cache = LaneTokenCache()
    cache.get_token_ids([10, 11, 12, 13], [], [])
    adapter = object.__new__(LMCacheConnectorV1Impl)
    adapter.kv_role = "kv_both"
    adapter.force_skip_save = False
    adapter.config = SimpleNamespace(priority_limit=None)
    adapter._lane_token_caches = {"lane": cache}
    adapter._request_trackers = {}
    adapter._unfinished_requests = {"lane": SimpleNamespace()}
    adapter._force_save_requests = {}
    adapter.load_specs = {}
    adapter._requests_priority = {}
    adapter._block_size = 4
    adapter._lmcache_chunk_size = 4
    adapter._discard_partial_chunks = False
    adapter._save_decode_cache = False
    adapter._allow_skip_unfilled_tail_save = False
    new_request = SimpleNamespace(
        req_id="lane",
        block_ids=([7],),
        sampling_params=SamplingParams(max_tokens=1),
        prompt_token_ids=[10, 11, 12, 13],
        num_computed_tokens=0,
        mm_features=[],
    )
    output = SimpleNamespace(
        scheduled_new_reqs=[new_request],
        scheduled_cached_reqs=[],
        num_scheduled_tokens={"lane": 4},
        finished_req_ids=set(),
    )

    meta = adapter.build_connector_meta(output).requests[0]
    assert adapter._request_trackers["lane"].lane_token_cache is cache
    assert meta.token_ids == [10, 11, 12, 13]
    assert meta.token_ids is not cache._key_tokens
    output.scheduled_new_reqs = []
    output.finished_req_ids = {"lane"}
    adapter.build_connector_meta(output)
    assert not adapter._lane_token_caches
    assert not adapter._request_trackers
