# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import Any, List, Optional
import abc

# First Party
from lmcache.logging import init_logger
from lmcache.utils import CacheEngineKey
from lmcache.v1.protocol import ClientMetaMessage
from lmcache.v1.server.utils import LMSMemoryObj

logger = init_logger(__name__)


class LMSBackendInterface(metaclass=abc.ABCMeta):
    @abc.abstractmethod
    def put(
        self,
        client_meta: ClientMetaMessage,
        kv_chunk_bytes: bytearray,
    ) -> bool:
        """
        Store the KV cache of the tokens into the cache server.

        Args:
            key: the key of the token chunk, in the format of CacheEngineKey
            client_meta: metadata sent by the client
            kv_chunk_bytes: the kv cache (bytearray) of the token chunk

        Returns:
            True if the object was stored, False otherwise
        """
        raise NotImplementedError

    @abc.abstractmethod
    def contains(
        self,
        key: CacheEngineKey,
    ) -> bool:
        """
        Query if a key is in the cache or not
        """
        raise NotImplementedError

    @abc.abstractmethod
    def remove(
        self,
        key: CacheEngineKey,
    ) -> bool:
        """
        Remove a key from the cache server.
        """
        raise NotImplementedError

    def prepare_put(
        self,
        key: CacheEngineKey,
        length: int,
    ) -> Any:
        """
        Reserve capacity for a PUT before the server reads the payload.
        """
        raise NotImplementedError

    def commit_put(
        self,
        reservation: Any,
        client_meta: ClientMetaMessage,
        kv_chunk_bytes: bytearray,
    ) -> bool:
        """
        Commit a payload after a successful prepare_put and socket receive.
        """
        raise NotImplementedError

    def abort_put(
        self,
        reservation: Any,
    ) -> None:
        """
        Release an admitted reservation when socket receive fails.
        """
        raise NotImplementedError

    def clear(self) -> int:
        """
        Clear all entries from the cache server.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get(
        self,
        key: CacheEngineKey,
    ) -> Optional[LMSMemoryObj]:
        """
        Retrieve LMSMemoryObj by the given key

        Input:
            key: the CacheEngineKey

        Output:
            An LMSMemoryObj object that contains the KV cache bytearray
            with the some metadata
        """
        raise NotImplementedError

    @abc.abstractmethod
    def list_keys(
        self,
    ) -> List[CacheEngineKey]:
        """
        List all keys in the cache server

        Output:
            All keys in the cache server
        """
        raise NotImplementedError

    @abc.abstractmethod
    def close(self):
        """
        Do the cleanup things
        Children classes should override this method if necessary
        """
        pass
