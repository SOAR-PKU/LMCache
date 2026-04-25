# SPDX-License-Identifier: Apache-2.0
# Standard
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Optional
import threading

# First Party
from lmcache.logging import init_logger
from lmcache.utils import CacheEngineKey, _lmcache_nvtx_annotate
from lmcache.v1.protocol import ClientMetaMessage
from lmcache.v1.server.storage_backend.abstract_backend import LMSBackendInterface
from lmcache.v1.server.utils import LMSMemoryObj

logger = init_logger(__name__)


@dataclass(frozen=True)
class LMSLocalBackendConfig:
    max_cache_size_bytes: int | None = None
    cache_policy: str = "LRU"
    evict_batch_size: int = 16
    touch_on_get: bool = True
    touch_on_exists: bool = False

    def __post_init__(self) -> None:
        cache_policy = self.cache_policy.strip().upper()
        if cache_policy != "LRU":
            raise ValueError(
                "LMSLocalBackend only supports LRU cache_policy in this phase"
            )
        object.__setattr__(self, "cache_policy", cache_policy)

        if self.evict_batch_size < 1:
            raise ValueError("evict_batch_size must be >= 1")

        if self.max_cache_size_bytes is None:
            return

        max_cache_size_bytes = int(self.max_cache_size_bytes)
        if max_cache_size_bytes <= 0:
            object.__setattr__(self, "max_cache_size_bytes", None)
        else:
            object.__setattr__(self, "max_cache_size_bytes", max_cache_size_bytes)

    @classmethod
    def from_gb(
        cls,
        max_cache_size_gb: float | None,
        cache_policy: str = "LRU",
        evict_batch_size: int = 16,
        touch_on_get: bool = True,
        touch_on_exists: bool = False,
    ) -> "LMSLocalBackendConfig":
        if max_cache_size_gb is None:
            max_cache_size_bytes = None
        else:
            max_cache_size_gb = float(max_cache_size_gb)
            max_cache_size_bytes = (
                None
                if max_cache_size_gb <= 0
                else int(max_cache_size_gb * 1024 * 1024 * 1024)
            )

        return cls(
            max_cache_size_bytes=max_cache_size_bytes,
            cache_policy=cache_policy,
            evict_batch_size=evict_batch_size,
            touch_on_get=touch_on_get,
            touch_on_exists=touch_on_exists,
        )


@dataclass(frozen=True)
class PutReservation:
    key: CacheEngineKey
    length: int
    admitted: bool
    reject_reason: str | None = None


@dataclass(frozen=True)
class LMSLocalBackendStats:
    current_cache_bytes: int
    reserved_cache_bytes: int
    max_cache_size_bytes: int | None
    num_entries: int
    evict_count: int
    evict_keys_count: int
    rejected_put_count: int
    rejected_put_bytes: int
    put_count: int
    put_bytes: int
    get_hit_count: int
    get_miss_count: int
    exists_hit_count: int
    exists_miss_count: int


class LMSLocalBackend(LMSBackendInterface):
    def __init__(
        self,
        config: LMSLocalBackendConfig | None = None,
    ) -> None:
        self.config = config or LMSLocalBackendConfig()
        self.max_cache_size_bytes = self.config.max_cache_size_bytes
        self.current_cache_bytes = 0
        self.reserved_cache_bytes = 0

        self.evict_count = 0
        self.evict_keys_count = 0
        self.rejected_put_count = 0
        self.rejected_put_bytes = 0
        self.put_count = 0
        self.put_bytes = 0
        self.get_hit_count = 0
        self.get_miss_count = 0
        self.exists_hit_count = 0
        self.exists_miss_count = 0

        self.dict: OrderedDict[CacheEngineKey, LMSMemoryObj] = OrderedDict()

        self.lock = threading.Lock()

        logger.info(
            "Initialized LMSLocalBackend max_cache_size_bytes=%s "
            "cache_policy=%s evict_batch_size=%s touch_on_get=%s "
            "touch_on_exists=%s",
            self.max_cache_size_bytes,
            self.config.cache_policy,
            self.config.evict_batch_size,
            self.config.touch_on_get,
            self.config.touch_on_exists,
        )

    def _is_limited_locked(self) -> bool:
        return self.max_cache_size_bytes is not None

    def _has_capacity_for_locked(self, length: int) -> bool:
        if self.max_cache_size_bytes is None:
            return True
        return (
            self.current_cache_bytes + self.reserved_cache_bytes + length
            <= self.max_cache_size_bytes
        )

    def _drop_existing_locked(self, key: CacheEngineKey) -> LMSMemoryObj | None:
        old_obj = self.dict.pop(key, None)
        if old_obj is None:
            return None
        self.current_cache_bytes -= old_obj.length
        return old_obj

    def _evict_until_capacity_locked(self, length: int) -> list[CacheEngineKey]:
        evicted_keys: list[CacheEngineKey] = []
        if not self._is_limited_locked():
            return evicted_keys

        while not self._has_capacity_for_locked(length) and self.dict:
            batch_size = min(self.config.evict_batch_size, len(self.dict))
            for _ in range(batch_size):
                if self._has_capacity_for_locked(length) or not self.dict:
                    break
                evict_key, evict_obj = self.dict.popitem(last=False)
                self.current_cache_bytes -= evict_obj.length
                evicted_keys.append(evict_key)

        return evicted_keys

    def _record_reject_locked(self, length: int, reason: str) -> None:
        self.rejected_put_count += 1
        self.rejected_put_bytes += max(length, 0)
        logger.warning(
            "Rejected remote lmserver PUT length=%s reason=%s "
            "current_bytes=%s reserved_bytes=%s max_bytes=%s",
            length,
            reason,
            self.current_cache_bytes,
            self.reserved_cache_bytes,
            self.max_cache_size_bytes,
        )

    def _record_evictions_locked(self, evicted_keys: list[CacheEngineKey]) -> None:
        if not evicted_keys:
            return
        self.evict_count += 1
        self.evict_keys_count += len(evicted_keys)
        logger.info(
            "Evicted %s remote lmserver cache entries current_bytes=%s "
            "reserved_bytes=%s max_bytes=%s",
            len(evicted_keys),
            self.current_cache_bytes,
            self.reserved_cache_bytes,
            self.max_cache_size_bytes,
        )

    def _validate_payload_length(self, length: int) -> None:
        if length < 0:
            raise ValueError(f"payload length must be non-negative, got {length}")

    # TODO
    def list_keys(self) -> List[CacheEngineKey]:
        with self.lock:
            return list(self.dict.keys())

    def contains(
        self,
        key: CacheEngineKey,
    ) -> bool:
        with self.lock:
            exists = key in self.dict
            if exists:
                self.exists_hit_count += 1
                if self.config.touch_on_exists:
                    self.dict.move_to_end(key)
            else:
                self.exists_miss_count += 1
            return exists

    def remove(
        self,
        key: CacheEngineKey,
    ) -> bool:
        with self.lock:
            old_obj = self._drop_existing_locked(key)
            return old_obj is not None

    def prepare_put(
        self,
        key: CacheEngineKey,
        length: int,
    ) -> PutReservation:
        with self.lock:
            if length < 0:
                self._record_reject_locked(length, "invalid_length")
                return PutReservation(key, length, False, "invalid_length")

            if (
                self.max_cache_size_bytes is not None
                and length > self.max_cache_size_bytes
            ):
                self._record_reject_locked(length, "oversized")
                return PutReservation(key, length, False, "oversized")

            self._drop_existing_locked(key)
            evicted_keys = self._evict_until_capacity_locked(length)

            if not self._has_capacity_for_locked(length):
                self._record_evictions_locked(evicted_keys)
                self._record_reject_locked(length, "no_space")
                return PutReservation(key, length, False, "no_space")

            self.reserved_cache_bytes += length
            self._record_evictions_locked(evicted_keys)
            return PutReservation(key, length, True)

    def _release_reservation_locked(self, reservation: PutReservation) -> None:
        self.reserved_cache_bytes -= reservation.length
        if self.reserved_cache_bytes < 0:
            logger.warning(
                "Remote lmserver reserved bytes became negative; clamping to 0"
            )
            self.reserved_cache_bytes = 0

    def commit_put(
        self,
        reservation: PutReservation,
        client_meta: ClientMetaMessage,
        kv_chunk_bytes: bytearray,
    ) -> bool:
        if not reservation.admitted:
            return False

        payload_length = len(kv_chunk_bytes)
        invalid_reason = None
        if reservation.key != client_meta.key:
            invalid_reason = "key_mismatch"
        elif payload_length != reservation.length:
            invalid_reason = "payload_length_mismatch"
        elif client_meta.length != reservation.length:
            invalid_reason = "meta_length_mismatch"

        with self.lock:
            self._release_reservation_locked(reservation)
            if invalid_reason is not None:
                self._record_reject_locked(payload_length, invalid_reason)
                return False

            self._drop_existing_locked(client_meta.key)
            evicted_keys = self._evict_until_capacity_locked(client_meta.length)

            if not self._has_capacity_for_locked(client_meta.length):
                self._record_evictions_locked(evicted_keys)
                self._record_reject_locked(client_meta.length, "no_space")
                return False

            self.dict[client_meta.key] = LMSMemoryObj(
                kv_chunk_bytes,
                client_meta.length,
                client_meta.fmt,
                client_meta.dtype,
                client_meta.shape,
            )
            self.current_cache_bytes += client_meta.length
            self.put_count += 1
            self.put_bytes += client_meta.length
            self._record_evictions_locked(evicted_keys)

            return True

    def abort_put(self, reservation: PutReservation) -> None:
        if not reservation.admitted:
            return
        with self.lock:
            self._release_reservation_locked(reservation)

    def put(
        self,
        client_meta: ClientMetaMessage,
        kv_chunk_bytes: bytearray,
    ) -> bool:
        try:
            self._validate_payload_length(len(kv_chunk_bytes))
        except ValueError:
            return False

        reservation = self.prepare_put(client_meta.key, client_meta.length)
        if not reservation.admitted:
            return False

        return self.commit_put(reservation, client_meta, kv_chunk_bytes)

    @_lmcache_nvtx_annotate
    def get(
        self,
        key: CacheEngineKey,
    ) -> Optional[LMSMemoryObj]:
        with self.lock:
            obj = self.dict.get(key, None)
            if obj is not None:
                self.get_hit_count += 1
                if self.config.touch_on_get:
                    self.dict.move_to_end(key)
            else:
                self.get_miss_count += 1
            return obj

    def clear(self) -> int:
        with self.lock:
            num_entries = len(self.dict)
            self.dict.clear()
            self.current_cache_bytes = 0
            return num_entries

    def get_stats(self) -> LMSLocalBackendStats:
        with self.lock:
            return LMSLocalBackendStats(
                current_cache_bytes=self.current_cache_bytes,
                reserved_cache_bytes=self.reserved_cache_bytes,
                max_cache_size_bytes=self.max_cache_size_bytes,
                num_entries=len(self.dict),
                evict_count=self.evict_count,
                evict_keys_count=self.evict_keys_count,
                rejected_put_count=self.rejected_put_count,
                rejected_put_bytes=self.rejected_put_bytes,
                put_count=self.put_count,
                put_bytes=self.put_bytes,
                get_hit_count=self.get_hit_count,
                get_miss_count=self.get_miss_count,
                exists_hit_count=self.exists_hit_count,
                exists_miss_count=self.exists_miss_count,
            )

    def get_current_cache_bytes(self) -> int:
        with self.lock:
            return self.current_cache_bytes

    def get_reserved_cache_bytes(self) -> int:
        with self.lock:
            return self.reserved_cache_bytes

    def close(self):
        pass


# TODO(Jiayi): please implement the remote disk backend
# class LMSLocalDiskBackend(LMSBackendInterface):
#    pass
