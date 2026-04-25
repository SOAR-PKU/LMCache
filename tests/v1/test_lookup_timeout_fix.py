# SPDX-License-Identifier: Apache-2.0
# Standard
from collections import defaultdict
from types import SimpleNamespace
import asyncio
import threading
import time

# Third Party
import msgspec
import zmq

# First Party
from lmcache.utils import CacheEngineKey
from lmcache.v1.cache_engine import LMCacheEngine
from lmcache.v1.lookup_client import lmcache_lookup_client as lookup_mod
from lmcache.v1.storage_backend.remote_backend import RemoteBackend


class _FakeTokenDatabase:
    def process_tokens(self, token_ids, make_key=False):
        yield 0, 1, 123


class _FakeSocket:
    def __init__(self, recv_items=None):
        self.recv_items = list(recv_items or [])
        self.closed = False
        self.sent = []

    def send_multipart(self, msg_buf, copy=False):
        if self.closed:
            raise zmq.ZMQError("socket is closed")
        self.sent.append(msg_buf)

    def recv(self):
        item = self.recv_items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self, linger=0):
        self.closed = True


def _make_lookup_client(socket):
    client = object.__new__(lookup_mod.LMCacheLookupClient)
    client.encoder = msgspec.msgpack.Encoder()
    client.sockets = [socket]
    client.socket_paths = ["fake-path"]
    client.socket_ranks = [0]
    client.lookup_timeout_ms = 1
    client.lookup_lock = threading.Lock()
    client.reqs_status = {}
    client.enable_blending = False
    client.token_database = _FakeTokenDatabase()
    client.reset_lookup_socket_on_timeout = True
    return client


def test_lookup_client_resets_req_socket_after_timeout():
    first_socket = _FakeSocket([zmq.Again()])
    client = _make_lookup_client(first_socket)
    recreated_socket = _FakeSocket([(7).to_bytes(4, "big")])

    def create_socket(socket_path):
        return recreated_socket

    client._create_socket = create_socket

    assert client.lookup([1], "req-1") == 0
    assert first_socket.closed
    assert client.sockets[0] is recreated_socket
    assert "req-1" not in client.reqs_status

    assert client.lookup([1], "req-1") == 7
    assert client.reqs_status["req-1"] == 7


class _FakeConfig:
    enable_blending = False
    extra_config = {
        "lookup_deadline_reply_margin_ms": 1,
        "abort_lookup_on_deadline": True,
    }


class _FakeEngine:
    def __init__(self):
        self.config = _FakeConfig()
        self.lookup_calls = 0

    def lookup(self, **kwargs):
        self.lookup_calls += 1
        assert kwargs["deadline_ns"] is not None
        return 9


class _FakeKVTransferConfig:
    engine_id = "lookup-timeout-test"

    def get_from_extra_config(self, key, default):
        return default


class _FakeParallelConfig:
    rank = 0


class _FakeVllmConfig:
    kv_transfer_config = _FakeKVTransferConfig()
    parallel_config = _FakeParallelConfig()


def test_lookup_server_skips_expired_request_and_recovers(monkeypatch, tmp_path):
    socket_path = str(tmp_path / "lookup.ipc")
    monkeypatch.setattr(
        lookup_mod,
        "get_zmq_rpc_path_lmcache",
        lambda *args, **kwargs: socket_path,
    )

    engine = _FakeEngine()
    server = lookup_mod.LMCacheLookupServer(engine, _FakeVllmConfig())
    ctx = zmq.Context()
    socket = ctx.socket(zmq.REQ)
    socket.setsockopt(zmq.RCVTIMEO, 1000)
    socket.setsockopt(zmq.SNDTIMEO, 1000)
    socket.connect(f"ipc://{socket_path}")
    encoder = msgspec.msgpack.Encoder()

    try:
        expired_deadline = time.perf_counter_ns() - 1
        socket.send_multipart(
            [
                encoder.encode([123]),
                encoder.encode([1]),
                b"expired",
                b"",
                expired_deadline.to_bytes(8, "big"),
            ]
        )
        assert int.from_bytes(socket.recv(), "big") == 0
        assert engine.lookup_calls == 0

        future_deadline = time.perf_counter_ns() + 1_000_000_000
        socket.send_multipart(
            [
                encoder.encode([123]),
                encoder.encode([1]),
                b"fresh",
                b"",
                future_deadline.to_bytes(8, "big"),
            ]
        )
        assert int.from_bytes(socket.recv(), "big") == 9
        assert engine.lookup_calls == 1
    finally:
        socket.close(linger=0)
        ctx.term()
        server.running = False
        server.close()


class _StatsMonitor:
    def on_lookup_request(self, num_tokens):
        return "lookup"

    def on_lookup_finished(self, lookup_request_id, result):
        self.finished = (lookup_request_id, result)


class _EngineTokenDatabase:
    def process_tokens(self, tokens, hashes, offsets, request_configs=None):
        yield 0, 1, CacheEngineKey("v1", "model", 1, 0, 1)


class _StorageManager:
    def __init__(self):
        self.called = False

    def batched_contains(self, *args, **kwargs):
        self.called = True
        return [True]

    def touch_cache(self):
        pass


def test_cache_engine_lookup_returns_zero_when_deadline_expired():
    engine = object.__new__(LMCacheEngine)
    engine.stats_monitor = _StatsMonitor()
    engine.token_database = _EngineTokenDatabase()
    engine.storage_manager = _StorageManager()
    engine.use_layerwise = False
    engine.lookup_pins = defaultdict(list)

    result = LMCacheEngine.lookup(
        engine,
        tokens=[1],
        deadline_ns=time.perf_counter_ns() - 1,
    )

    assert result == 0
    assert not engine.storage_manager.called
    assert engine.stats_monitor.finished == ("lookup", 0)


class _SlowRemoteConnection:
    def __init__(self):
        self.closed_sync = False

    async def exists(self, key):
        await asyncio.sleep(10)
        return True

    async def close(self):
        pass

    def close_sync(self):
        self.closed_sync = True


def test_remote_backend_contains_timeout_resets_connection():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    connection = _SlowRemoteConnection()
    backend = object.__new__(RemoteBackend)
    backend.connection = connection
    backend.config = SimpleNamespace(
        extra_config={"reset_remote_connection_on_exists_timeout": True}
    )
    backend.loop = loop
    backend.lock = threading.Lock()
    backend.min_reconnect_interval = 10
    backend.failure_time = -1000000.0
    backend._mla_worker_id_as0_mode = False
    backend.init_connection = lambda: None

    try:
        result = RemoteBackend.contains(
            backend,
            CacheEngineKey("v1", "model", 1, 0, 1),
            deadline_ns=time.perf_counter_ns() + 1_000_000,
        )
        assert result is False
        assert backend.connection is None
        assert connection.closed_sync
        time.sleep(0.05)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=1)
        loop.close()
