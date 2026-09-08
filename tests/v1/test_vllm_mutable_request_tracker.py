# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from lmcache.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorV1Impl,
    LoadSpec,
    RequestTracker,
)
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, MutableRequestData


def _mm_feature(identifier: str, offset: int) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=None,
        modality="audio",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=1),
    )


def test_one_token_chunk_switches_to_decode_only_after_prompt_frontier() -> None:
    tracker = RequestTracker(
        req_id="ordinary",
        prompt_len=4,
        token_ids=[10, 11, 12],
        allocated_block_ids=[0],
    )

    tracker.update([13], None)

    assert tracker.token_ids == [10, 11, 12, 13]
    assert tracker.is_decode_phase is False

    tracker.update([14], None)

    assert tracker.token_ids == [10, 11, 12, 13, 14]
    assert tracker.is_decode_phase is True


def test_mutable_prompt_update_rejects_changed_tracked_prefix() -> None:
    tracker = RequestTracker(
        req_id="anchor",
        prompt_len=4,
        token_ids=[10, 11, 12, 13],
        allocated_block_ids=[0],
    )
    update = MutableRequestData(
        revision=1,
        prompt_token_ids=[10, 99, 12, 13, 14],
        mm_features=[],
    )

    with pytest.raises(ValueError, match="changed an already tracked prefix"):
        tracker.apply_prompt_update(update)


@pytest.mark.parametrize("revision", [0, 7])
def test_new_tracker_retains_prompt_revision(revision: int) -> None:
    new_request = SimpleNamespace(
        req_id="lane",
        block_ids=([0],),
        sampling_params=SamplingParams(max_tokens=1),
        prompt_token_ids=[10, 11, 12, 13],
        prompt_revision=revision,
        mm_features=[],
    )

    tracker = RequestTracker.from_new_request(
        SimpleNamespace(), new_request, 2, 0, False
    )

    assert tracker.prompt_revision == revision
    assert tracker.prompt_len == 4
    assert tracker.token_ids == [10, 11]


def test_prompt_update_advances_target_without_scheduling_tokens() -> None:
    tracker = RequestTracker(
        req_id="lane",
        prompt_len=4,
        token_ids=[10, 11],
        allocated_block_ids=[0],
        num_saved_tokens=1,
    )
    prompt = [10, 11, 12, 13, 14, 15]
    update = MutableRequestData(
        revision=3,
        prompt_token_ids=prompt,
        mm_features=[_mm_feature("00ff", offset=5)],
    )

    tracker.apply_prompt_update(update)

    assert tracker.prompt_revision == 3
    assert tracker.prompt_len == 6
    assert tracker.token_ids == [10, 11]
    assert tracker.allocated_block_ids == [0]
    assert tracker.num_saved_tokens == 1
    assert tracker.mm_hashes == ["00ff"]
    assert update.prompt_token_ids == prompt
    assert update.mm_features[0].data is None

    tracker.update([12], None)

    assert tracker.token_ids == [10, 11, 12]
    assert tracker.is_decode_phase is False


@pytest.mark.parametrize("revision", [1, 2])
def test_stale_or_duplicate_prompt_revision_does_not_regress(revision: int) -> None:
    tracker = RequestTracker(
        req_id="lane",
        prompt_len=4,
        token_ids=[10, 11],
        allocated_block_ids=[0],
        prompt_revision=2,
    )

    tracker.apply_prompt_update(
        MutableRequestData(revision=revision, prompt_token_ids=[99], mm_features=[])
    )

    assert tracker.prompt_revision == 2
    assert tracker.prompt_len == 4
    assert tracker.token_ids == [10, 11]


def test_prompt_update_rejects_shortening() -> None:
    tracker = RequestTracker("lane", 4, [10, 11], [0])
    update = MutableRequestData(
        revision=1, prompt_token_ids=[10, 11, 12], mm_features=[]
    )

    with pytest.raises(ValueError, match="cannot shorten"):
        tracker.apply_prompt_update(update)

    assert tracker.prompt_len == 4
    assert tracker.prompt_revision == 0


def test_prompt_update_rejects_updates_after_decode() -> None:
    tracker = RequestTracker("lane", 2, [10, 11, 12], [0])
    update = MutableRequestData(
        revision=1, prompt_token_ids=[10, 11, 12, 13], mm_features=[]
    )

    with pytest.raises(ValueError, match="after decode started"):
        tracker.apply_prompt_update(update)


@pytest.mark.parametrize(
    "features",
    [
        [],
        [_mm_feature("00ff", 1)],
        [_mm_feature("0001", 2)],
        [
            MultiModalFeatureSpec(
                data=None,
                modality="audio",
                identifier="0001",
                mm_position=PlaceholderRange(offset=1, length=2),
            )
        ],
    ],
    ids=["removed", "changed-hash", "changed-offset", "changed-length"],
)
def test_prompt_update_rejects_changed_mm_prefix(features) -> None:
    tracker = RequestTracker(
        req_id="lane",
        prompt_len=4,
        token_ids=[10, 11],
        allocated_block_ids=[0],
        mm_hashes=["0001"],
        mm_positions=[PlaceholderRange(offset=1, length=1)],
    )
    update = MutableRequestData(
        revision=1,
        prompt_token_ids=[10, 11, 12, 13, 14],
        mm_features=features,
    )

    with pytest.raises(ValueError, match="changed the multimodal prefix"):
        tracker.apply_prompt_update(update)

    assert tracker.prompt_revision == 0
    assert tracker.prompt_len == 4
    assert tracker.mm_hashes == ["0001"]


def test_cached_mutable_update_builds_prefill_metadata_with_full_mm_key() -> None:
    old_position = PlaceholderRange(offset=1, length=1)
    tracker = RequestTracker(
        req_id="anchor",
        prompt_len=4,
        token_ids=[10, 11, 12, 13],
        allocated_block_ids=[0],
        prompt_revision=0,
        num_saved_tokens=4,
        mm_hashes=["0001"],
        mm_positions=[old_position],
    )
    full_prompt = [10, 11, 12, 13, 99]
    prompt_update = MutableRequestData(
        revision=1,
        prompt_token_ids=full_prompt,
        mm_features=[
            _mm_feature("0001", offset=1),
            _mm_feature("00ff", offset=4),
        ],
    )
    cached_reqs = CachedRequestData(
        req_ids=["anchor"],
        resumed_req_ids=set(),
        new_token_ids=[[]],
        all_token_ids={},
        new_block_ids=[([1],)],
        num_computed_tokens=[4],
        num_output_tokens=[0],
        prompt_updates={"anchor": prompt_update},
    )
    scheduler_output = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached_reqs,
        num_scheduled_tokens={"anchor": 1},
    )

    adapter = object.__new__(LMCacheConnectorV1Impl)
    adapter.kv_role = "kv_both"
    adapter.force_skip_save = False
    adapter.config = SimpleNamespace(priority_limit=None)
    adapter._request_trackers = {"anchor": tracker}
    adapter._unfinished_requests = {
        "anchor": SimpleNamespace(all_token_ids=full_prompt)
    }
    adapter._force_save_requests = {}
    adapter.load_specs = {}
    adapter._requests_priority = {}
    adapter._block_size = 4
    adapter._lmcache_chunk_size = 4
    adapter._discard_partial_chunks = False
    adapter._save_decode_cache = False
    adapter._allow_skip_unfilled_tail_save = False

    connector_meta = adapter.build_connector_meta(scheduler_output)

    assert tracker.prompt_revision == 1
    assert tracker.prompt_len == 5
    assert tracker.token_ids == full_prompt
    assert tracker.mm_hashes == ["0001", "00ff"]
    assert tracker.mm_positions == [old_position, PlaceholderRange(4, 1)]
    assert tracker.is_decode_phase is False

    assert len(connector_meta.requests) == 1
    request_meta = connector_meta.requests[0]
    assert request_meta.req_id == "anchor"
    assert request_meta.is_last_prefill is True
    # LMCache keys replace every scheduled MM placeholder with its hash. The
    # newly appended feature must therefore participate in the same full key.
    assert request_meta.token_ids == [10, 1, 12, 13, 255]
    assert request_meta.slot_mapping.tolist() == [0, 1, 2, 3, 4]
    assert request_meta.save_spec is not None
    assert request_meta.save_spec.can_save is True
    assert request_meta.save_spec.skip_leading_tokens == 4

    class LookupClient:
        def __init__(self) -> None:
            self.keys: list[list[int]] = []

        def lookup(self, token_ids, lookup_id, request_configs=None):
            self.keys.append(list(token_ids))
            return len(token_ids)

    lookup_client = LookupClient()
    adapter.lookup_client = lookup_client
    adapter.skip_last_n_tokens = 0
    reload_request = SimpleNamespace(
        request_id="reloaded-anchor",
        prompt_token_ids=full_prompt,
        mm_features=prompt_update.mm_features,
        sampling_params=SamplingParams(max_tokens=1),
        num_tokens=len(full_prompt),
        priority=0,
    )

    # A later lookup for this cumulative prompt must use exactly the same key
    # that the mutable tracker produced for saving its KV state.
    assert adapter.get_num_new_matched_tokens(reload_request, 0) == 4
    assert lookup_client.keys == [request_meta.token_ids]


def test_cached_data_without_mutable_field_remains_supported() -> None:
    tracker = RequestTracker(
        req_id="legacy",
        prompt_len=2,
        token_ids=[10],
        allocated_block_ids=[0],
    )
    cached_reqs = SimpleNamespace(
        req_ids=["legacy"],
        new_block_ids=[None],
    )
    scheduler_output = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached_reqs,
        num_scheduled_tokens={"legacy": 1},
    )

    adapter = object.__new__(LMCacheConnectorV1Impl)
    adapter.kv_role = "kv_both"
    adapter.force_skip_save = False
    adapter.config = SimpleNamespace(priority_limit=None)
    adapter._request_trackers = {"legacy": tracker}
    adapter._unfinished_requests = {"legacy": SimpleNamespace(all_token_ids=[10, 11])}
    adapter._force_save_requests = {}
    adapter.load_specs = {}
    adapter._requests_priority = {}
    adapter._block_size = 4
    adapter._lmcache_chunk_size = 4
    adapter._discard_partial_chunks = False
    adapter._save_decode_cache = False
    adapter._allow_skip_unfilled_tail_save = False

    connector_meta = adapter.build_connector_meta(scheduler_output)

    assert tracker.token_ids == [10, 11]
    assert tracker.is_decode_phase is False
    assert len(connector_meta.requests) == 1


def _resumed_lane_adapter() -> tuple[LMCacheConnectorV1Impl, SimpleNamespace]:
    prompt = list(range(10, 18))
    tracker = RequestTracker("lane", 8, prompt[:4], [0], num_saved_tokens=4)
    cached = CachedRequestData(
        req_ids=["lane"],
        resumed_req_ids={"lane"},
        new_token_ids=[[]],
        all_token_ids={"lane": prompt.copy()},
        new_block_ids=[([9, 10],)],
        num_computed_tokens=[4],
        num_output_tokens=[0],
        prompt_updates={},
    )
    output = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={"lane": 4},
    )
    adapter = object.__new__(LMCacheConnectorV1Impl)
    adapter.kv_role = "kv_both"
    adapter.force_skip_save = False
    adapter.config = SimpleNamespace(priority_limit=None)
    adapter._request_trackers = {"lane": tracker}
    adapter._unfinished_requests = {
        "lane": SimpleNamespace(all_token_ids=prompt, is_streaming_anchor=True)
    }
    adapter._force_save_requests = {}
    adapter.load_specs = {}
    adapter._requests_priority = {"lane": 1}
    adapter._block_size = 4
    adapter._lmcache_chunk_size = 4
    adapter._discard_partial_chunks = False
    adapter._save_decode_cache = False
    adapter._allow_skip_unfilled_tail_save = False
    return adapter, output


@pytest.mark.parametrize("external_hit", [False, True])
def test_resumed_lane_replaces_old_slots_and_attaches_current_load(
    external_hit: bool,
) -> None:
    adapter, output = _resumed_lane_adapter()
    load_spec = None
    if external_hit:
        load_spec = LoadSpec(
            vllm_cached_tokens=0, lmcache_cached_tokens=4, can_load=True
        )
        adapter.load_specs["lane"] = load_spec

    meta = adapter.build_connector_meta(output).requests[0]
    tracker = adapter._request_trackers["lane"]

    assert tracker.allocated_block_ids == [9, 10]
    assert tracker.token_ids == list(range(10, 18))
    assert meta.slot_mapping.tolist() == list(range(36, 44))
    assert meta.slot_mapping.tolist()[4:] == list(range(40, 44))
    assert meta.token_ids == list(range(10, 18))
    assert meta.load_spec is load_spec
    assert meta.save_spec is not None
    assert meta.save_spec.skip_leading_tokens == (4 if external_hit else 0)
    assert meta.save_spec.can_save is True
    assert tracker.is_decode_phase is False
    assert not adapter.load_specs
    assert not adapter._requests_priority


def test_resumed_lane_reconstructs_rolled_back_token_frontier() -> None:
    adapter, output = _resumed_lane_adapter()
    adapter._request_trackers["lane"].token_ids = list(range(10, 18))
    adapter._request_trackers["lane"].num_saved_tokens = 8
    output.scheduled_cached_reqs.num_computed_tokens = [0]
    output.scheduled_cached_reqs.new_block_ids = [([9],)]

    meta = adapter.build_connector_meta(output).requests[0]
    tracker = adapter._request_trackers["lane"]

    assert tracker.token_ids == [10, 11, 12, 13]
    assert tracker.allocated_block_ids == [9]
    assert meta.token_ids == [10, 11, 12, 13]
    assert meta.slot_mapping.tolist() == [36, 37, 38, 39]
    assert meta.save_spec is not None
    assert meta.save_spec.skip_leading_tokens == 0
    assert meta.save_spec.can_save is True
    assert tracker.num_saved_tokens == 4
    assert meta.is_last_prefill is False


def test_resumed_lane_applies_new_revision_before_reconstructing_slots() -> None:
    adapter, output = _resumed_lane_adapter()
    adapter._request_trackers["lane"].prompt_len = 4
    output.scheduled_cached_reqs.prompt_updates = {
        "lane": MutableRequestData(
            revision=2,
            prompt_token_ids=list(range(10, 18)),
            mm_features=[_mm_feature("00ff", offset=6)],
        )
    }

    meta = adapter.build_connector_meta(output).requests[0]
    tracker = adapter._request_trackers["lane"]

    assert tracker.prompt_revision == 2
    assert tracker.prompt_len == 8
    assert tracker.mm_hashes == ["00ff"]
    assert tracker.allocated_block_ids == [9, 10]
    assert meta.token_ids == [10, 11, 12, 13, 14, 15, 255, 17]
    assert meta.slot_mapping.tolist() == list(range(36, 44))


@pytest.mark.parametrize("invalid", ["missing-tokens", "missing-blocks", "frontier"])
def test_resumed_lane_rejects_incomplete_step_snapshot(invalid: str) -> None:
    adapter, output = _resumed_lane_adapter()
    if invalid == "missing-tokens":
        output.scheduled_cached_reqs.all_token_ids.clear()
    elif invalid == "missing-blocks":
        output.scheduled_cached_reqs.new_block_ids = [None]
    else:
        output.scheduled_cached_reqs.num_computed_tokens = [7]

    with pytest.raises(ValueError, match="Invalid resumed streaming lane snapshot"):
        adapter.build_connector_meta(output)
