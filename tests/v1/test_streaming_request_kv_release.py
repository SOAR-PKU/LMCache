# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from lmcache.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl
from lmcache.v1.config import LMCacheEngineConfig


def _adapter(**overrides: bool) -> LMCacheConnectorV1Impl:
    config = {
        "local_cpu": True,
        "use_layerwise": False,
        "enable_blending": False,
        "enable_pd": False,
        "enable_async_loading": False,
    }
    config.update(overrides)
    adapter = object.__new__(LMCacheConnectorV1Impl)
    adapter.config = SimpleNamespace(**config)
    return adapter


def test_synchronous_cpu_cache_supports_streaming_kv_release() -> None:
    assert _adapter().supports_streaming_request_kv_release()


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("local_cpu", False),
        ("use_layerwise", True),
        ("enable_blending", True),
        ("enable_pd", True),
        ("enable_async_loading", True),
    ],
)
def test_unvalidated_modes_do_not_support_streaming_kv_release(
    option: str, value: bool
) -> None:
    assert not _adapter(**{option: value}).supports_streaming_request_kv_release()


def test_capability_uses_resolved_config_without_initializing_workers() -> None:
    adapter = _adapter()
    adapter.config = LMCacheEngineConfig.from_defaults(
        local_cpu=True,
        use_layerwise=False,
        enable_blending=False,
        enable_pd=False,
        enable_async_loading=False,
    )

    assert adapter.supports_streaming_request_kv_release()
    adapter.config.use_layerwise = True
    assert not adapter.supports_streaming_request_kv_release()


def test_resolved_pd_config_does_not_support_streaming_kv_release() -> None:
    adapter = _adapter()
    adapter.config = LMCacheEngineConfig.from_dict(
        {
            "enable_pd": True,
            "pd_role": "sender",
            "pd_buffer_size": 1024,
            "pd_buffer_device": "cuda",
        }
    )

    assert adapter.config.enable_pd
    assert not adapter.supports_streaming_request_kv_release()
