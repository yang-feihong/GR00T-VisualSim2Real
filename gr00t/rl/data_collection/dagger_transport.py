"""Small JSON wholebody/v2 client; no model or external checkout dependency.

Wire contract follows vla_wholebody_closed_loop/common/wholebody_protocol.py.
Each rollout owns a session; the server resolves model-specific action decoding.
"""

import json
from gr00t.rl.startup_timing import get_startup_timing, timed_call
import socket
import struct
import threading
import uuid
import time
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
    def __init__(self, endpoint, timeout=30.0, *, mode="SYNC"):
        parsed = urlparse(endpoint)
        if parsed.scheme != "tcp" or not parsed.hostname or not parsed.port:
            raise ValueError("DAgger endpoint must be tcp://host:port")
        self.address = parsed.hostname, parsed.port
        self.discovery_address = self.address
        self._route_token = None
        self._negotiated = False
        self._negotiation_lock = threading.Lock()
        self.capabilities = {}
        self.result_wait_ms = 0
        self.timeout = timeout
        self.session = uuid.uuid4().hex
        self.closed = False
        self.mode = mode
        self.lock = threading.Lock()
        self.streams = set()
        self.release_complete = threading.Event()
        self.predecessor = None
        self._channels = {key:[threading.Lock(),None,0.] for key in ("actions","clock","admission","upload")}

    def negotiate(self):
        """Follow reference SDK discovery, with fallback only before observations.

        JSON keeps the standard row targets; binary column targets are opt-in
        and deliberately not requested by this client.
        """
        with self._negotiation_lock:
            if self._negotiated:
                return
            if self.predecessor is not None:
                while not self.predecessor.release_complete.wait(.02):
                    if self.closed:
                        raise RuntimeError('DAgger model session is closed')
                self.predecessor = None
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
                self.capabilities = result if result.get("ok") else {}
                required = getattr(self, 'required_sessions', 1)
                if required > 1 and (result.get('multi_session') is not True
                        or (result.get('max_sessions') is not None and result.get('max_sessions',0) < required)):
                    raise RuntimeError('Model worker does not advertise enough independent batch sessions')
                if result.get("result_wait_ms") == 20 and self.timeout > 0.1:
                    self.result_wait_ms = 20
                self._negotiated = True

    def call(self, op, **values):
        if self.closed:
            raise RuntimeError("DAgger model session is closed")
        self.negotiate()
        if op == "poll":
            if self.result_wait_ms:
                values.setdefault("wait_ms", self.result_wait_ms)
            if self.capabilities.get("inference_timing_format") == "host-boundaries-v1":
                values["timing_format"] = "host-boundaries-v1"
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
        result = self._exchange(self.address, message)
        if op == "poll" and result.get("result_wait_supported") is False:
            self.result_wait_ms = 0
        return result

    def _exchange(self, address, message, *, check_ok=True):
        timing=get_startup_timing()
        operation=message.get('batch_op') if message['op']=='batch' else message['op']
        with timing.phase('model.serialize_request',operation=operation):
            payload = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
        if not 0 < len(payload) <= MAX_FRAME_BYTES:
            raise ValueError("Wholebody request exceeds frame limit")
        persistent=self.capabilities.get('persistent_tcp') is True and message['op']!='capabilities'
        name=('actions' if operation=='poll' else 'clock' if operation in ('clock','clock_status')
              else 'admission' if operation in ('select_input','commit_input','cancel_input') else 'upload')
        channel=self._channels[name]
        with timing.phase('model.channel_lock_wait',operation=operation,channel=name):
            if persistent:channel[0].acquire()
        try:
            stream=channel[1] if persistent else None
            if stream is not None and time.monotonic()-channel[2]>10.:
                with self.lock:self.streams.discard(stream)
                stream.close();channel[1]=stream=None
            if stream is None:
                # Elapsed network time is not a model-to-expert transition.
                # Retry only connections that have not sent any request bytes.
                while True:
                    if self.closed:
                        raise RuntimeError('DAgger model session is closed')
                    try:
                        stream=timed_call('model.tcp_connect',socket.create_connection,address,timeout=min(self.timeout,1.))
                        break
                    except socket.timeout:
                        continue
                # A slow reply stays on this stream: never resend an uncertain
                # observation. close() interrupts blocked I/O on cancellation.
                stream.settimeout(None)
                stream.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                with self.lock:
                    if self.closed:
                        stream.close()
                        raise RuntimeError('DAgger model session is closed')
                    self.streams.add(stream)
                    if persistent:channel[1]=stream
            try:
                with timing.phase('model.send_request',operation=operation,bytes=len(payload),persistent=persistent):
                    stream.sendall(struct.pack('!Q',len(payload))+payload)
                with timing.phase('model.wait_response_header',operation=operation):
                    size=struct.unpack('!Q',receive_exact(stream,8))[0]
                if not 0<size<=MAX_FRAME_BYTES:
                    raise ValueError('Wholebody response exceeds frame limit')
                with timing.phase('model.receive_response_body',operation=operation,bytes=size):
                    response_payload=receive_exact(stream,size)
                with timing.phase('model.decode_response',operation=operation,bytes=size):
                    result=json.loads(response_payload)
                channel[2]=time.monotonic()
            except BaseException:
                channel[1]=None
                with self.lock:self.streams.discard(stream)
                stream.close()
                raise
            finally:
                if not persistent:
                    with self.lock:self.streams.discard(stream)
                    stream.close()
        finally:
            if persistent:channel[0].release()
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
        finally:
            self.release_complete.set()
