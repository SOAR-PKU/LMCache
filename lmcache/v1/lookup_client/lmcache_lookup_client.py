# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import TYPE_CHECKING, Optional, Union
import json
import threading
import time

# Third Party
import msgspec
import torch
import zmq

# First Party
from lmcache.integration.vllm.utils import create_lmcache_metadata
from lmcache.integration.vllm.lane_metadata import LaneTokenHashCache
from lmcache.logging import init_logger
from lmcache.v1.cache_engine import LMCacheEngine
from lmcache.v1.lookup_client.abstract_client import LookupClientInterface
from lmcache.v1.rpc_utils import (
    get_zmq_context,
    get_zmq_rpc_path_lmcache,
    get_zmq_socket,
)

if TYPE_CHECKING:
    # Third Party
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class LMCacheLookupClient(LookupClientInterface):
    """
    ZMQ-based lookup client that communicates with a lookup server.

    Related extra_config:
    - mla_lookup_server_worker_id:
        is a flag to control whether to create lookup server only on one worker.
        if mla is not enabled, default is -1;
        if mla is enabled, default is 0;
        - if mla_lookup_server_worker_id < 0, start lookup server on all workers
        - if mla_lookup server_worker_id >= 0, start lookup server on the given worker
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
    ):
        metadata, config = create_lmcache_metadata(vllm_config)

        self.encoder = msgspec.msgpack.Encoder()
        self.ctx = get_zmq_context(use_asyncio=False)
        self.config = config
        rpc_port = vllm_config.kv_transfer_config.get_from_extra_config(
            "lmcache_rpc_port", 0
        )
        self.tensor_parallel_size = vllm_config.parallel_config.tensor_parallel_size
        self.mla_lookup_server_worker_id = config.get_mla_lookup_server_worker_id(
            metadata.use_mla
        )
        assert self.mla_lookup_server_worker_id < metadata.world_size

        self.sockets = []
        if self.mla_lookup_server_worker_id >= 0:
            ranks = [self.mla_lookup_server_worker_id]
        else:
            ranks = [i for i in range(self.tensor_parallel_size)]

        # Set timeout values from config
        timeout_ms = config.lookup_timeout_ms
        self.lookup_timeout_ms = timeout_ms
        self.lookup_lock = threading.Lock()
        self.socket_paths: list[str] = []
        self.socket_ranks: list[int] = []
        extra_config = config.extra_config or {}
        self.reset_lookup_socket_on_timeout = extra_config.get(
            "reset_lookup_socket_on_timeout", True
        )

        # NOTE: map from lookup_id (i.e., req_id) to req's status.
        # int indicates number of hit tokens.
        # The assumption here is that once a request is looked up,
        # the following lookups of the same request must have the
        # same result.
        self.reqs_status: dict[str, int] = {}

        for tp_rank in ranks:
            socket_path = get_zmq_rpc_path_lmcache(
                vllm_config, "lookup", rpc_port, tp_rank
            )
            logger.info(
                f"lmcache lookup client connect to tp_rank {tp_rank} "
                f"with socket path {socket_path}"
            )
            self.socket_paths.append(socket_path)
            self.socket_ranks.append(tp_rank)
            self.sockets.append(self._create_socket(socket_path))

        # First Party
        from lmcache.v1.token_database import (
            ChunkedTokenDatabase,
            SegmentTokenDatabase,
            TokenDatabase,
        )

        self.enable_blending = config.enable_blending
        self.token_database: TokenDatabase
        if self.enable_blending:
            self.token_database = SegmentTokenDatabase(config, metadata)
        else:
            self.token_database = ChunkedTokenDatabase(config, metadata)

    def _create_socket(self, socket_path: str):
        socket = get_zmq_socket(
            self.ctx,
            socket_path,
            "ipc",
            zmq.REQ,
            "connect",
        )
        socket.setsockopt(zmq.RCVTIMEO, self.lookup_timeout_ms)
        socket.setsockopt(zmq.SNDTIMEO, self.lookup_timeout_ms)
        return socket

    def _reset_socket(self, index: int) -> None:
        try:
            self.sockets[index].close(linger=0)
        except Exception as e:
            logger.warning(f"Error closing lookup socket {index}: {e}")
        self.sockets[index] = self._create_socket(self.socket_paths[index])

    def _reset_sockets(self, indices) -> None:
        for index in sorted(set(indices)):
            self._reset_socket(index)

    def _reset_all_sockets(self) -> None:
        self._reset_sockets(range(len(self.sockets)))

    def lookup(
        self,
        token_ids: Union[torch.Tensor, list[int]],
        lookup_id: str,
        request_configs: Optional[dict] = None,
        token_hash_cache: Optional[LaneTokenHashCache] = None,
    ) -> Optional[int]:
        cached_num_hit_toks = self.reqs_status.get(lookup_id, None)
        if cached_num_hit_toks is not None:
            return cached_num_hit_toks

        lookup_id_buf = lookup_id.encode("utf-8")
        request_configs_str = ""
        if request_configs is not None and len(request_configs) != 0:
            request_configs_str = json.dumps(request_configs)
        request_configs_buf = request_configs_str.encode("utf-8")
        ranks = len(self.sockets)

        # NOTE(Jiayi): We cannot only send hashes when blending enabled
        # because the blender need the input embedding.
        if not self.enable_blending:
            if token_hash_cache is not None and isinstance(token_ids, list):
                hashes, offsets = token_hash_cache.get_chunks(
                    token_ids, self.token_database
                )
            else:
                hashes = []
                offsets = []
                for start, end, key in self.token_database.process_tokens(
                    token_ids, make_key=False
                ):
                    hashes.append(key)
                    offsets.append(end - start)
            hash_buf = self.encoder.encode(hashes)
            offset_buf = self.encoder.encode(offsets)
            msg_buf = [
                hash_buf,
                offset_buf,
                lookup_id_buf,
                request_configs_buf,
            ]
        else:
            tokens_buf = self.encoder.encode(token_ids)
            msg_buf = [
                tokens_buf,
                lookup_id_buf,
                request_configs_buf,
            ]

        results = []
        sent_indices = []
        current_rank: Union[int, str] = "unknown"
        with self.lookup_lock:
            cached_num_hit_toks = self.reqs_status.get(lookup_id, None)
            if cached_num_hit_toks is not None:
                return cached_num_hit_toks

            deadline_ns = time.perf_counter_ns() + self.lookup_timeout_ms * 1_000_000
            deadline_buf = deadline_ns.to_bytes(8, "big", signed=False)
            msg_buf_with_deadline = [*msg_buf, deadline_buf]

            try:
                for i in range(ranks):
                    current_rank = self.socket_ranks[i]
                    self.sockets[i].send_multipart(msg_buf_with_deadline, copy=False)
                    sent_indices.append(i)

                # TODO(Jiayi): we can use zmq poll to optimize a bit
                for i in range(ranks):
                    current_rank = self.socket_ranks[i]
                    resp = self.sockets[i].recv()
                    result = int.from_bytes(resp, "big")
                    results.append(result)
            except zmq.Again:
                logger.error(f"Timeout occurred for rank {current_rank}")
                if self.reset_lookup_socket_on_timeout:
                    self._reset_sockets(sent_indices or range(ranks))
                return 0
            except zmq.ZMQError as e:
                logger.error(f"ZMQ error for rank {current_rank}: {str(e)}")
                if self.reset_lookup_socket_on_timeout:
                    self._reset_sockets(sent_indices or range(ranks))
                return 0

            assert len(results) == ranks
            if len(set(results)) > 1:
                logger.warning(
                    f"Lookup results (number of hit tokens) differ "
                    f"across tensor parallel ranks: {results}."
                )
            # NOTE: it is possible that the number of hit tokens is different
            # across TP ranks, so we can use the minimum value as the
            # number of hit tokens.
            num_hit_toks = min(results)
            self.reqs_status[lookup_id] = num_hit_toks

        return num_hit_toks

    def lookup_with_token_cache(
        self,
        token_ids: list[int],
        lookup_id: str,
        request_configs: Optional[dict],
        token_hash_cache: LaneTokenHashCache,
    ) -> Optional[int]:
        """Cache key construction only; retain the normal fresh-presence RPC."""
        return self.lookup(
            token_ids, lookup_id, request_configs, token_hash_cache=token_hash_cache
        )

    def clear_lookup_status(self, lookup_id: str) -> None:
        self.reqs_status.pop(lookup_id, None)

    def supports_producer_reuse(self) -> bool:
        """Return True as LMCacheLookupClient supports producer kvcache reuse"""
        return True

    def close(self):
        for socket in self.sockets:
            try:
                socket.close(linger=0)
            except Exception as e:
                logger.warning(f"Error closing socket: {e}")

        try:
            if self.ctx:
                self.ctx.term()
        except Exception as e:
            logger.warning(f"Error terminating ZMQ context: {e}")


class LMCacheLookupServer:
    """ZMQ-based lookup server that handles lookup requests using LMCacheEngine."""

    def __init__(self, lmcache_engine: LMCacheEngine, vllm_config: "VllmConfig"):
        self.decoder = msgspec.msgpack.Decoder()
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        rpc_port = vllm_config.kv_transfer_config.get_from_extra_config(
            "lmcache_rpc_port", 0
        )
        socket_path = get_zmq_rpc_path_lmcache(
            vllm_config, "lookup", rpc_port, vllm_config.parallel_config.rank
        )
        self.socket = get_zmq_socket(
            self.ctx,
            socket_path,
            "ipc",
            zmq.REP,  # type: ignore[attr-defined]
            "bind",
        )

        self.lmcache_engine = lmcache_engine
        self.config = lmcache_engine.config
        self.running = True

        self.enable_blending = lmcache_engine.config.enable_blending
        extra_config = self.config.extra_config or {}
        self.lookup_deadline_reply_margin_ms = extra_config.get(
            "lookup_deadline_reply_margin_ms", 5
        )
        self.abort_lookup_on_deadline = extra_config.get(
            "abort_lookup_on_deadline", True
        )
        self.lookup_deadline_reply_margin_ns = int(
            self.lookup_deadline_reply_margin_ms * 1_000_000
        )

        def parse_deadline(frames, expected_new_frame_count: int) -> Optional[int]:
            if len(frames) >= expected_new_frame_count:
                return int.from_bytes(frames[expected_new_frame_count - 1].bytes, "big")
            return None

        def build_server_deadline(deadline_ns: Optional[int]) -> Optional[int]:
            if not self.abort_lookup_on_deadline:
                return None
            if deadline_ns is None:
                return None
            return max(0, deadline_ns - self.lookup_deadline_reply_margin_ns)

        def handle_request(frames) -> int:
            if not self.enable_blending:
                hash_frames = frames[0]
                offset_frames = frames[1]
                lookup_id = frames[2].bytes.decode("utf-8")
                request_configs_str = frames[3].bytes.decode("utf-8")
                deadline_ns = parse_deadline(frames, 5)
                request_configs = None
                if request_configs_str != "":
                    request_configs = json.loads(request_configs_str)
                server_deadline_ns = build_server_deadline(deadline_ns)
                if (
                    server_deadline_ns is not None
                    and time.perf_counter_ns() >= server_deadline_ns
                ):
                    return 0

                hashes = self.decoder.decode(hash_frames)
                offsets = self.decoder.decode(offset_frames)
                return self.lmcache_engine.lookup(
                    hashes=hashes,
                    offsets=offsets,
                    lookup_id=lookup_id,
                    pin=True,
                    request_configs=request_configs,
                    deadline_ns=server_deadline_ns,
                )

            token_frames = frames[0]
            lookup_id = frames[1].bytes.decode("utf-8")
            request_configs_str = frames[2].bytes.decode("utf-8")
            deadline_ns = parse_deadline(frames, 4)
            request_configs = None
            if request_configs_str != "":
                request_configs = json.loads(request_configs_str)
            server_deadline_ns = build_server_deadline(deadline_ns)
            if (
                server_deadline_ns is not None
                and time.perf_counter_ns() >= server_deadline_ns
            ):
                return 0

            tokens = self.decoder.decode(token_frames)
            return self.lmcache_engine.lookup(
                tokens=tokens,
                lookup_id=lookup_id,
                pin=True,
                request_configs=request_configs,
                deadline_ns=server_deadline_ns,
            )

        def process_request():
            while self.running:
                try:
                    frames = self.socket.recv_multipart(copy=False)
                except zmq.ZMQError:
                    if self.running:
                        logger.exception("Lookup server failed to receive request")
                    continue

                try:
                    result = handle_request(frames)
                    response = result.to_bytes(4, "big")
                except Exception:
                    logger.exception("Lookup server failed to process request")
                    response = (0).to_bytes(4, "big")

                try:
                    self.socket.send(response)
                except zmq.ZMQError:
                    if self.running:
                        logger.exception("Lookup server failed to send response")

        logger.info(f"lmcache lookup server start on {socket_path}")
        self.thread = threading.Thread(target=process_request, daemon=True)
        self.thread.start()

    def close(self):
        self.socket.close(linger=0)
        # TODO: close the thread!
