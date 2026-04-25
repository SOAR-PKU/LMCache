# SPDX-License-Identifier: Apache-2.0
# Standard
import socket
import subprocess
import sys
import time

# Third Party
import torch

# First Party
from lmcache.utils import CacheEngineKey
from lmcache.v1.memory_management import MemoryFormat
from lmcache.v1.protocol import (
    ClientCommand,
    ClientMetaMessage,
    ServerMetaMessage,
    ServerReturnCode,
)


def _key(index: int) -> CacheEngineKey:
    return CacheEngineKey("vllm", "test_model", 1, 0, index)


def _meta(
    command: ClientCommand,
    key: CacheEngineKey,
    length: int = 0,
) -> ClientMetaMessage:
    return ClientMetaMessage(
        command,
        key,
        length,
        MemoryFormat.BINARY_BUFFER,
        torch.uint8,
        torch.Size([length, 0, 0, 0]),
    )


def _gb_for_bytes(num_bytes: int) -> str:
    return repr(num_bytes / (1024 * 1024 * 1024))


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("localhost", 0))
        return sock.getsockname()[1]


def _receive_exact(sock: socket.socket, length: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        packet = sock.recv(length - len(chunks))
        if not packet:
            raise ConnectionError("socket closed before expected bytes arrived")
        chunks.extend(packet)
    return bytes(chunks)


def _send_put(sock: socket.socket, key: CacheEngineKey, payload: bytes) -> None:
    sock.sendall(_meta(ClientCommand.PUT, key, len(payload)).serialize())
    sock.sendall(payload)


def _send_server_meta_command(
    sock: socket.socket,
    command: ClientCommand,
    key: CacheEngineKey,
) -> ServerMetaMessage:
    sock.sendall(_meta(command, key).serialize())
    raw = _receive_exact(sock, ServerMetaMessage.packlength())
    return ServerMetaMessage.deserialize(raw)


def _send_health(sock: socket.socket) -> bool:
    response = _send_server_meta_command(sock, ClientCommand.HEALTH, _key(0))
    return response.code == ServerReturnCode.SUCCESS


def _send_exists(sock: socket.socket, key: CacheEngineKey) -> bool:
    response = _send_server_meta_command(sock, ClientCommand.EXIST, key)
    return response.code == ServerReturnCode.SUCCESS


def _send_get(sock: socket.socket, key: CacheEngineKey) -> bytes | None:
    response = _send_server_meta_command(sock, ClientCommand.GET, key)
    if response.code != ServerReturnCode.SUCCESS:
        return None
    return _receive_exact(sock, response.length)


def _start_server(port: int, *extra_args: str) -> subprocess.Popen:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "lmcache.v1.server",
            "localhost",
            str(port),
            "cpu",
            *extra_args,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            _, stderr = proc.communicate(timeout=1.0)
            raise RuntimeError(f"LMCache server exited early: {stderr}")
        try:
            with socket.create_connection(("localhost", port), timeout=0.5) as sock:
                sock.settimeout(1.0)
                if _send_health(sock):
                    return proc
        except OSError:
            time.sleep(0.05)

    proc.terminate()
    _, stderr = proc.communicate(timeout=2.0)
    raise RuntimeError(f"Timed out waiting for LMCache server: {stderr}")


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def test_lmcache_server_put_reject_drains_without_store():
    port = _find_free_port()
    proc = _start_server(port, "--max-cache-size-gb", _gb_for_bytes(4))
    key = _key(1)
    try:
        with socket.create_connection(("localhost", port), timeout=2.0) as sock:
            sock.settimeout(2.0)
            _send_put(sock, key, b"oversized")
            assert _send_health(sock)
            assert not _send_exists(sock, key)
    finally:
        _stop_server(proc)


def test_lmcache_server_lru_evicts_on_put():
    port = _find_free_port()
    proc = _start_server(port, "--max-cache-size-gb", _gb_for_bytes(20))
    k1, k2, k3 = _key(1), _key(2), _key(3)
    payload1 = b"1" * 10
    payload2 = b"2" * 10
    payload3 = b"3" * 10
    try:
        with socket.create_connection(("localhost", port), timeout=2.0) as sock:
            sock.settimeout(2.0)
            _send_put(sock, k1, payload1)
            _send_put(sock, k2, payload2)
            assert _send_get(sock, k1) == payload1
            _send_put(sock, k3, payload3)

            assert _send_exists(sock, k1)
            assert not _send_exists(sock, k2)
            assert _send_exists(sock, k3)
    finally:
        _stop_server(proc)


def test_lmcache_server_cli_old_positional_format_still_works():
    port = _find_free_port()
    proc = _start_server(port)
    try:
        with socket.create_connection(("localhost", port), timeout=2.0) as sock:
            sock.settimeout(2.0)
            assert _send_health(sock)
    finally:
        _stop_server(proc)
