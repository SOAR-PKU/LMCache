# SPDX-License-Identifier: Apache-2.0
# Third Party
import torch

# First Party
from lmcache.utils import CacheEngineKey
from lmcache.v1.memory_management import MemoryFormat
from lmcache.v1.protocol import ClientCommand, ClientMetaMessage
from lmcache.v1.server.storage_backend.local_backend import (
    LMSLocalBackend,
    LMSLocalBackendConfig,
)


def _key(index: int) -> CacheEngineKey:
    return CacheEngineKey("vllm", "test_model", 1, 0, index)


def _meta(key: CacheEngineKey, length: int) -> ClientMetaMessage:
    return ClientMetaMessage(
        ClientCommand.PUT,
        key,
        length,
        MemoryFormat.BINARY_BUFFER,
        torch.uint8,
        torch.Size([length, 0, 0, 0]),
    )


def _put(backend: LMSLocalBackend, key: CacheEngineKey, length: int) -> None:
    assert backend.put(_meta(key, length), bytearray([length % 251] * length))


def test_lms_local_backend_lru_evicts_oldest():
    backend = LMSLocalBackend(LMSLocalBackendConfig(max_cache_size_bytes=20))
    k1, k2, k3 = _key(1), _key(2), _key(3)

    _put(backend, k1, 10)
    _put(backend, k2, 10)
    assert backend.get(k1) is not None
    _put(backend, k3, 10)

    assert backend.contains(k1)
    assert not backend.contains(k2)
    assert backend.contains(k3)
    assert backend.get_stats().current_cache_bytes == 20


def test_lms_local_backend_exists_does_not_touch_by_default():
    backend = LMSLocalBackend(LMSLocalBackendConfig(max_cache_size_bytes=20))
    k1, k2, k3 = _key(1), _key(2), _key(3)

    _put(backend, k1, 10)
    _put(backend, k2, 10)
    assert backend.contains(k1)
    _put(backend, k3, 10)

    assert not backend.contains(k1)
    assert backend.contains(k2)
    assert backend.contains(k3)


def test_lms_local_backend_exists_touch_when_enabled():
    backend = LMSLocalBackend(
        LMSLocalBackendConfig(max_cache_size_bytes=20, touch_on_exists=True)
    )
    k1, k2, k3 = _key(1), _key(2), _key(3)

    _put(backend, k1, 10)
    _put(backend, k2, 10)
    assert backend.contains(k1)
    _put(backend, k3, 10)

    assert backend.contains(k1)
    assert not backend.contains(k2)
    assert backend.contains(k3)


def test_lms_local_backend_rejects_oversized_put():
    backend = LMSLocalBackend(LMSLocalBackendConfig(max_cache_size_bytes=10))
    reservation = backend.prepare_put(_key(1), 11)

    assert not reservation.admitted
    assert reservation.reject_reason == "oversized"
    stats = backend.get_stats()
    assert stats.current_cache_bytes == 0
    assert stats.reserved_cache_bytes == 0
    assert stats.num_entries == 0


def test_lms_local_backend_duplicate_key_reaccounts_size():
    backend = LMSLocalBackend(LMSLocalBackendConfig(max_cache_size_bytes=100))
    key = _key(1)

    _put(backend, key, 10)
    _put(backend, key, 20)

    stats = backend.get_stats()
    assert stats.num_entries == 1
    assert stats.current_cache_bytes == 20


def test_lms_local_backend_abort_releases_reserved():
    backend = LMSLocalBackend(LMSLocalBackendConfig(max_cache_size_bytes=20))
    reservation = backend.prepare_put(_key(1), 10)

    assert reservation.admitted
    assert backend.get_reserved_cache_bytes() == 10

    backend.abort_put(reservation)

    assert backend.get_reserved_cache_bytes() == 0
    assert backend.get_current_cache_bytes() == 0


def test_lms_local_backend_prepare_reserves_capacity():
    backend = LMSLocalBackend(LMSLocalBackendConfig(max_cache_size_bytes=20))
    k1, k2 = _key(1), _key(2)

    reservation1 = backend.prepare_put(k1, 15)
    assert reservation1.admitted
    assert backend.get_reserved_cache_bytes() == 15

    reservation2 = backend.prepare_put(k2, 10)
    assert not reservation2.admitted
    assert reservation2.reject_reason == "no_space"
    assert backend.get_reserved_cache_bytes() == 15

    backend.abort_put(reservation1)
    assert backend.get_reserved_cache_bytes() == 0

    reservation3 = backend.prepare_put(k2, 10)
    assert reservation3.admitted
    backend.abort_put(reservation3)


def test_lms_local_backend_clear():
    backend = LMSLocalBackend(LMSLocalBackendConfig(max_cache_size_bytes=100))

    _put(backend, _key(1), 10)
    _put(backend, _key(2), 10)

    assert backend.clear() == 2
    stats = backend.get_stats()
    assert stats.num_entries == 0
    assert stats.current_cache_bytes == 0
