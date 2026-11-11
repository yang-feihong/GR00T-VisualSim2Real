"""Small JSON wholebody/v2 client; no model or external checkout dependency.

Wire contract follows vla_wholebody_closed_loop/common/wholebody_protocol.py.
Each rollout owns a session; the server resolves model-specific action decoding.
"""

import json
import socket
import struct
import threading
import uuid
from urllib.parse import urlparse

MAX_FRAME_BYTES = 16 * 1024 * 1024


def receive_exact(stream, count):
    result = bytearray()
    while len(result) < count:
        part = stream.recv(count - len(result))
        if not part:
            raise ConnectionError("Truncated wholebody TCP frame")
        result.extend(part)
    return bytes(result)


class WholebodyJSONClient:
    def __init__(self, endpoint, timeout=30.0, *, mode="RTC"):
        parsed = urlparse(endpoint)
        if parsed.scheme != "tcp" or not parsed.hostname or not parsed.port:
            raise ValueError("DAgger endpoint must be tcp://host:port")
        self.address = parsed.hostname, parsed.port
        self.discovery_address = self.address
        self._route_token = None
        self._negotiated = False
        self._negotiation_lock = threading.Lock()
        self.timeout = timeout
        self.session = uuid.uuid4().hex
        self.closed = False
        self.mode = mode
        self.lock = threading.Lock()
        self.streams = set()

    def negotiate(self):
        """Follow reference SDK discovery, with fallback only before observations.

        JSON keeps the standard row targets; binary column targets are opt-in
        and deliberately not requested by this client.
        """
        with self._negotiation_lock:
            if self._negotiated:
                return
            result = self._exchange(
                self.discovery_address,
                dict(version=2, session=self.session, op="capabilities"),
                check_ok=False,
            )
            if not result.get("ok") and result.get("code") == "request_rejected":
                raise RuntimeError(str(result.get("error", "Model is not ready")))
            route = result.get("direct_worker")
            address, token = self.discovery_address, None
            if route is not None:
                if (
                    not result.get("ok")
                    or not isinstance(route, dict)
                    or type(route.get("port")) is not int
                    or not 1 <= route["port"] <= 65535
                    or not isinstance(route.get("token"), str)
                    or len(route["token"]) != 32
                ):
                    raise ValueError("Invalid wholebody worker route")
                worker_address = self.discovery_address[0], route["port"]
                try:
                    with socket.create_connection(worker_address, timeout=min(self.timeout, 2.0)):
                        pass
                except OSError:
                    pass  # Reference fallback: no observation has been sent yet.
                else:
                    address, token = worker_address, route["token"]
            with self.lock:
                if self.closed:
                    raise RuntimeError("DAgger model session is closed")
                self.address, self._route_token = address, token
                self._negotiated = True

    def call(self, op, **values):
        if self.closed:
            raise RuntimeError("DAgger model session is closed")
        self.negotiate()
        message = dict(
            version=2,
            session=self.session,
            op=op,
            mode=self.mode,
            client={"kind": "simulation"},
            **values,
        )
        if self._route_token is not None:
            message["route"] = self._route_token
        return self._exchange(self.address, message)

    def _exchange(self, address, message, *, check_ok=True):
        payload = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
        if not 0 < len(payload) <= MAX_FRAME_BYTES:
            raise ValueError("Wholebody request exceeds frame limit")
        with socket.create_connection(address, timeout=self.timeout) as stream:
            with self.lock:
                if self.closed:
                    raise RuntimeError("DAgger model session is closed")
                self.streams.add(stream)
            try:
                stream.settimeout(self.timeout)
                stream.sendall(struct.pack("!Q", len(payload)) + payload)
                size = struct.unpack("!Q", receive_exact(stream, 8))[0]
                if not 0 < size <= MAX_FRAME_BYTES:
                    raise ValueError("Wholebody response exceeds frame limit")
                result = json.loads(receive_exact(stream, size))
            finally:
                with self.lock:
                    self.streams.discard(stream)
        if self.closed:
            raise RuntimeError("Discarded response from cancelled session")
        if (
            not isinstance(result, dict)
            or result.get("version") != 2
            or result.get("session") != self.session
        ):
            raise ValueError("Wholebody response identity mismatch")
        if check_ok and not result.get("ok"):
            raise RuntimeError(f"Wholebody {result.get('code')}: {result.get('error')}")
        return result

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            streams = list(self.streams)
        for stream in streams:
            try:
                stream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            stream.close()
        # Closing the local result gate is immediate; server release is cleanup.
        threading.Thread(target=self._release, name="dagger-release", daemon=True).start()

    def _release(self):
        message = json.dumps(
            dict(
                version=2,
                session=self.session,
                op="release",
                route=self._route_token,
            )
        ).encode()
        try:
            with socket.create_connection(self.address, timeout=min(self.timeout, 2.0)) as stream:
                stream.settimeout(min(self.timeout, 2.0))
                stream.sendall(struct.pack("!Q", len(message)) + message)
                receive_exact(stream, 8)
        except (OSError, ValueError):
            pass
