# SPDX-License-Identifier: Apache-2.0
# Standard
import argparse
import socket
import threading
import time

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.v1.memory_management import MemoryFormat
from lmcache.v1.protocol import (
    ClientCommand,
    ClientMetaMessage,
    ServerMetaMessage,
    ServerReturnCode,
)
from lmcache.v1.server.storage_backend import CreateStorageBackend
from lmcache.v1.server.storage_backend.local_backend import LMSLocalBackendConfig

logger = init_logger(__name__)


class LMCacheServer:
    def __init__(
        self,
        host,
        port,
        device,
        backend_config: LMSLocalBackendConfig | None = None,
    ):
        self.host = host
        self.port = port
        self.data_store = CreateStorageBackend(device, backend_config)
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((host, port))
        self.server_socket.listen()

    def receive_all(self, client_socket, n):
        data = bytearray()
        while len(data) < n:
            packet = client_socket.recv(n - len(data))
            if not packet:
                return None
            data.extend(packet)
        return data

    def drain_all(self, client_socket, n, chunk_size=4 * 1024 * 1024):
        remaining = n
        while remaining > 0:
            packet = client_socket.recv(min(chunk_size, remaining))
            if not packet:
                return False
            remaining -= len(packet)
        return True

    def handle_client(self, client_socket):
        try:
            while True:
                logger.debug("Waiting for command")
                header = self.receive_all(client_socket, ClientMetaMessage.packlength())
                if not header:
                    break
                meta = ClientMetaMessage.deserialize(header)
                logger.debug(f"Received command: {meta.command}")
                match meta.command:
                    case ClientCommand.PUT:
                        t0 = time.perf_counter()
                        reservation = self.data_store.prepare_put(
                            meta.key, meta.length
                        )
                        if not reservation.admitted:
                            drained = self.drain_all(client_socket, meta.length)
                            t1 = time.perf_counter()
                            logger.warning(
                                "Rejected PUT key=%s length=%s reason=%s "
                                "drained=%s drain_time=%s",
                                meta.key.to_string(),
                                meta.length,
                                reservation.reject_reason,
                                drained,
                                t1 - t0,
                            )
                            if not drained:
                                break
                            continue

                        s = self.receive_all(client_socket, meta.length)
                        t1 = time.perf_counter()
                        if s is None:
                            self.data_store.abort_put(reservation)
                            break
                        committed = self.data_store.commit_put(reservation, meta, s)
                        t2 = time.perf_counter()
                        logger.debug(
                            f"Time to receive data: {t1 - t0}, time to store "
                            f"data: {t2 - t1}, committed: {committed}"
                        )

                    case ClientCommand.GET:
                        t0 = time.perf_counter()
                        lms_memory_obj = self.data_store.get(meta.key)
                        t1 = time.perf_counter()
                        if lms_memory_obj is not None:
                            client_socket.sendall(
                                ServerMetaMessage(
                                    ServerReturnCode.SUCCESS,
                                    lms_memory_obj.length,
                                    lms_memory_obj.fmt,
                                    lms_memory_obj.dtype,
                                    lms_memory_obj.shape,
                                ).serialize()
                            )
                            t2 = time.perf_counter()
                            client_socket.sendall(lms_memory_obj.data)
                            t3 = time.perf_counter()
                            logger.debug(
                                f"Time to get data: {t1 - t0}, time to send "
                                f"meta: {t2 - t1}, time to send data: {t3 - t2}"
                            )
                        else:
                            client_socket.sendall(
                                ServerMetaMessage(
                                    ServerReturnCode.FAIL,
                                    0,
                                    MemoryFormat(1),
                                    torch.float16,
                                    torch.Size((0, 0, 0, 0)),
                                ).serialize()
                            )

                    case ClientCommand.EXIST:
                        code = (
                            ServerReturnCode.SUCCESS
                            if self.data_store.contains(meta.key)
                            else ServerReturnCode.FAIL
                        )
                        logger.debug(f"Key exists: {code}")
                        client_socket.sendall(
                            ServerMetaMessage(
                                code,
                                0,
                                MemoryFormat(1),
                                torch.float16,
                                torch.Size((0, 0, 0, 0)),
                            ).serialize()
                        )
                    case ClientCommand.HEALTH:
                        client_socket.sendall(
                            ServerMetaMessage(
                                ServerReturnCode.SUCCESS,
                                0,
                                MemoryFormat(1),
                                torch.float16,
                                torch.Size((0, 0, 0, 0)),
                            ).serialize()
                        )
                        logger.debug("Health check successful")

                    # TODO(Jiayi): Implement List
                    # case ClientCommand.LIST:
                    #     keys = list(self.data_store.list_keys())
                    #     data = "\n".join(keys).encode()
                    #     client_socket.sendall(
                    #         ServerMetaMessage(ServerReturnCode.SUCCESS,
                    #                           len(data)).serialize())
                    #     client_socket.sendall(data)

        finally:
            logger.info("Client disconnected")
            client_socket.close()

    def run(self):
        logger.info(f"Server started at {self.host}:{self.port}")
        try:
            while True:
                client_socket, addr = self.server_socket.accept()
                logger.info(f"Connected by {addr}")
                threading.Thread(
                    target=self.handle_client, args=(client_socket,)
                ).start()
        finally:
            self.server_socket.close()


def main():
    parser = argparse.ArgumentParser(description="Run LMCache v1 server")
    parser.add_argument("host")
    parser.add_argument("port", type=int)
    parser.add_argument("storage", nargs="?", default="cpu")
    parser.add_argument("--max-cache-size-gb", type=float, default=None)
    parser.add_argument("--cache-policy", default="LRU")
    parser.add_argument("--evict-batch-size", type=int, default=16)
    touch_on_get_group = parser.add_mutually_exclusive_group()
    touch_on_get_group.add_argument(
        "--touch-on-get", dest="touch_on_get", action="store_true"
    )
    touch_on_get_group.add_argument(
        "--no-touch-on-get", dest="touch_on_get", action="store_false"
    )
    touch_on_exists_group = parser.add_mutually_exclusive_group()
    touch_on_exists_group.add_argument(
        "--touch-on-exists", dest="touch_on_exists", action="store_true"
    )
    touch_on_exists_group.add_argument(
        "--no-touch-on-exists", dest="touch_on_exists", action="store_false"
    )
    parser.set_defaults(touch_on_get=True, touch_on_exists=False)
    args = parser.parse_args()

    backend_config = LMSLocalBackendConfig.from_gb(
        args.max_cache_size_gb,
        cache_policy=args.cache_policy,
        evict_batch_size=args.evict_batch_size,
        touch_on_get=args.touch_on_get,
        touch_on_exists=args.touch_on_exists,
    )

    server = LMCacheServer(args.host, args.port, args.storage, backend_config)
    server.run()


if __name__ == "__main__":
    main()
