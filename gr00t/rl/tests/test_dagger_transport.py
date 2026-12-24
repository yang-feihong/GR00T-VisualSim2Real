"""Framing and asynchronous cancellation against an actual local TCP peer."""

import json
import socket
import socketserver
import struct
import threading
import time
from contextlib import contextmanager

import pytest

from gr00t.rl.data_collection.dagger_async import AsyncModelClient
from gr00t.rl.data_collection.dagger_transport import WholebodyJSONClient, receive_exact


def test_json_v2_framing_and_session_identity():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        address = listener.getsockname()
        requests = []

        def server():
            for index in range(3):
                stream, _ = listener.accept()
                with stream:
                    size = struct.unpack("!Q", receive_exact(stream, 8))[0]
                    request = json.loads(receive_exact(stream, size))
                    requests.append(request)
                    result = dict(
                        version=2,
                        session=request["session"] if index < 2 else "wrong",
                        ok=True,
                        chunk=None,
                    )
                    payload = json.dumps(result).encode()
                    # Deliberately fragmented header and body.
                    wire = struct.pack("!Q", len(payload)) + payload
                    for start in range(0, len(wire), 3):
                        stream.sendall(wire[start : start + 3])

        thread = threading.Thread(target=server)
        thread.start()
        client = WholebodyJSONClient(f"tcp://{address[0]}:{address[1]}", mode="SYNC")
        assert client.call("poll", after=-1)["chunk"] is None
        with pytest.raises(ValueError, match="identity"):
            client.call("poll", after=-1)
        thread.join(timeout=2)
        assert requests[1]["mode"] == "SYNC"
        assert requests[0]["version"] == 2
        # Avoid an unrelated cleanup connection to this test-only listener.
        client.closed = True


def test_async_upload_does_not_block_poll_and_cancel_discards_late_chunk():
    uploaded, allow_reply = threading.Event(), threading.Event()

    class Client:
        def __init__(self):
            self.closed = False
            self.polled = threading.Event()

        def call(self, op, **values):
            if op == "observe":
                uploaded.set()
                allow_reply.wait(timeout=2)
                return {"accepted_step": 0}
            self.polled.set()
            allow_reply.wait(timeout=2)
            return {"chunk": {"sequence": 1}}

        def close(self):
            self.closed = True

    client = Client()
    worker = AsyncModelClient(client)
    worker.submit_latest(dict(samples=[{"step": 0}], frames=[dict(base_time_ns=1, wrist_time_ns=1)]))
    assert uploaded.wait(1)
    assert client.polled.wait(1)  # Poll runs while observe is still blocked.
    worker.close()
    allow_reply.set()
    for thread in worker.threads:
        thread.join(timeout=2)
    assert client.closed
    assert worker.pop_latest() is None
    assert worker.sequence == -1


def test_ambiguous_observe_is_not_retried():
    failed = threading.Event()

    class Client:
        def __init__(self):
            self.uploads = 0

        def call(self, op, **values):
            if op == "observe":
                self.uploads += 1
                failed.set()
                raise TimeoutError("delivery uncertain")
            return {"chunk": None}

        def close(self):
            pass

    client = Client()
    worker = AsyncModelClient(client)
    try:
        worker.submit_latest(dict(samples=[{"step": 0}], frames=[dict(base_time_ns=1, wrist_time_ns=1)]))
        assert failed.wait(1)
        assert worker.stop.wait(1)
        with pytest.raises(RuntimeError, match="delivery uncertain"):
            worker.pop_latest()
        assert client.uploads == 1
    finally:
        worker.close()


@contextmanager
def tcp_peer(respond):
    requests = []

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                size = struct.unpack("!Q", receive_exact(self.request, 8))[0]
                message = json.loads(receive_exact(self.request, size))
            except ConnectionError:
                return  # Reference route reachability probe sends no payload.
            requests.append(message)
            values = respond(message)
            if values is None:
                return
            result = dict(version=2, session=message["session"], ok=True) | values
            payload = json.dumps(result).encode()
            self.request.sendall(struct.pack("!Q", len(payload)) + payload)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(
            target=lambda: server.serve_forever(poll_interval=0.01), daemon=True
        )
        thread.start()
        try:
            yield server.server_address, requests
        finally:
            server.shutdown()
            thread.join(timeout=2)


@pytest.mark.parametrize('mode', ['SYNC', 'RTC'])
def test_slow_reply_stays_on_original_connection(mode):
    def respond(message):
        if message['op'] == 'observe':
            time.sleep(.1)
            return dict(accepted_step=0)
        return dict(chunk=None)
    with tcp_peer(respond) as (address, requests):
        client=WholebodyJSONClient(f'tcp://{address[0]}:{address[1]}', timeout=.02, mode=mode)
        try:
            assert client.call('observe')['accepted_step']==0
            assert sum(r['op']=='observe' for r in requests)==1
        finally:
            client.close()
            assert client.release_complete.wait(1)


def test_connection_timeout_retries_before_sending_request(monkeypatch):
    connect=socket.create_connection
    attempts=[]
    def delayed_connection(*args,**kwargs):
        attempts.append(args[0])
        if len(attempts)==1:raise socket.timeout('slow initial connection')
        return connect(*args,**kwargs)
    with tcp_peer(lambda message:dict(chunk=None)) as (address,requests):
        monkeypatch.setattr(socket,'create_connection',delayed_connection)
        client=WholebodyJSONClient(f'tcp://{address[0]}:{address[1]}', timeout=.02)
        try:
            assert client.call('poll')['chunk'] is None
            assert len(attempts)==3
            assert [r['op'] for r in requests]==['capabilities','poll']
        finally:
            client.close()
            assert client.release_complete.wait(1)


def test_cancellation_interrupts_a_reply_without_a_time_limit():
    polling,release_reply=threading.Event(),threading.Event()
    def respond(message):
        if message['op']=='poll':
            polling.set()
            release_reply.wait(2)
            return None
        return {}
    with tcp_peer(respond) as (address,requests):
        client=WholebodyJSONClient(f'tcp://{address[0]}:{address[1]}', timeout=.02)
        errors=[]
        def poll():
            try:client.call('poll')
            except Exception as error:errors.append(error)
        thread=threading.Thread(target=poll)
        try:
            thread.start()
            assert polling.wait(1)
            thread.join(.1)
            assert thread.is_alive() and not errors
            client.close()
            thread.join(1)
            assert not thread.is_alive() and errors
            assert sum(r['op']=='poll' for r in requests)==1
        finally:
            client.close()
            release_reply.set()
            thread.join(1)
            assert client.release_complete.wait(1)


@pytest.mark.parametrize("mode", ["SYNC", "RTC"])
def test_new_gateway_discovers_worker_and_routes_release(mode):
    token = "a" * 32
    released = threading.Event()

    def respond(message):
        if message["op"] == "release":
            released.set()
        return dict(accepted_step=0) if message["op"] == "observe" else dict(chunk=None)

    with tcp_peer(respond) as (worker, worker_requests):
        capabilities = dict(
            direct_worker=dict(port=worker[1], token=token),
            wire_formats=["binary", "json"],
            target_formats=["physical-target-columns-v1"],
        )
        with tcp_peer(lambda message: capabilities) as (gateway, discovery_requests):
            client = WholebodyJSONClient(f"tcp://{gateway[0]}:{gateway[1]}", mode=mode)
            try:
                # Exercise concurrent first upload/poll, as used by AsyncModelClient.
                errors = []

                def call(op):
                    try:
                        client.call(op)
                    except Exception as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=call, args=(op,)) for op in ("observe", "poll")]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=2)
                assert not errors
                assert all(not thread.is_alive() for thread in threads)
                assert [r["op"] for r in discovery_requests] == ["capabilities"]
                assert client.address == worker
                assert {r["op"] for r in worker_requests} == {"observe", "poll"}
                assert all(r["mode"] == mode and r["route"] == token for r in worker_requests)
                assert all("target_format" not in r for r in worker_requests)
            finally:
                client.close()
            assert released.wait(1)
            assert worker_requests[-1]["op"] == "release"
            assert worker_requests[-1]["route"] == token


def test_unreachable_worker_falls_back_before_observe(monkeypatch):
    with tcp_peer(
        lambda message: (
            dict(direct_worker=dict(port=1, token="b" * 32))
            if message["op"] == "capabilities"
            else dict(accepted_step=0)
        )
    ) as (gateway, requests):
        connect = socket.create_connection

        def connection(address, *args, **kwargs):
            if address == (gateway[0], 1):
                raise ConnectionRefusedError("worker port blocked")
            return connect(address, *args, **kwargs)

        monkeypatch.setattr(socket, "create_connection", connection)
        client = WholebodyJSONClient(f"tcp://{gateway[0]}:{gateway[1]}")
        client.call("observe", source_step=0)
        client.call("poll", after=-1)
        assert client.address == gateway
        assert [r["op"] for r in requests] == ["capabilities", "observe", "poll"]
        assert all("route" not in r for r in requests)
        client.closed = True


@pytest.mark.parametrize(
    "route",
    [
        dict(port=True, token="a" * 32),
        dict(port=0, token="a" * 32),
        dict(port=54323, token="bad"),
        [],
    ],
)
def test_invalid_worker_route_rejected_before_observe(route):
    with tcp_peer(lambda message: dict(direct_worker=route)) as (gateway, requests):
        client = WholebodyJSONClient(f"tcp://{gateway[0]}:{gateway[1]}")
        with pytest.raises(ValueError, match="worker route"):
            client.call("observe")
        assert [r["op"] for r in requests] == ["capabilities"]
        client.closed = True


def test_observe_delivery_failure_never_reselects_gateway():
    with tcp_peer(lambda message: None) as (worker, worker_requests):
        with tcp_peer(lambda message: dict(direct_worker=dict(port=worker[1], token="c" * 32))) as (
            gateway,
            gateway_requests,
        ):
            client = WholebodyJSONClient(f"tcp://{gateway[0]}:{gateway[1]}")
            with pytest.raises(ConnectionError, match="Truncated"):
                client.call("observe")
            assert client.address == worker
            assert [r["op"] for r in worker_requests] == ["observe"]
            assert [r["op"] for r in gateway_requests] == ["capabilities"]
            client.closed = True


def test_model_route_revocation_does_not_rediscover_or_replay():
    def worker_reply(message):
        if message["op"] == "observe":
            return dict(accepted_step=0)
        return dict(ok=False, code="session_lost", error="model_changed: start a new session")

    with tcp_peer(worker_reply) as (worker, worker_requests):
        with tcp_peer(lambda message: dict(direct_worker=dict(port=worker[1], token="d" * 32))) as (
            gateway,
            gateway_requests,
        ):
            client = WholebodyJSONClient(f"tcp://{gateway[0]}:{gateway[1]}")
            client.call("observe")
            with pytest.raises(RuntimeError, match="model_changed"):
                client.call("poll")
            assert [r["op"] for r in worker_requests] == ["observe", "poll"]
            assert [r["op"] for r in gateway_requests] == ["capabilities"]
            client.closed = True


def test_model_not_ready_rejected_before_observe():
    with tcp_peer(
        lambda message: dict(ok=False, code="request_rejected", error="model_not_ready")
    ) as (gateway, requests):
        client = WholebodyJSONClient(f"tcp://{gateway[0]}:{gateway[1]}")
        with pytest.raises(RuntimeError, match="model_not_ready"):
            client.call("observe")
        assert [r["op"] for r in requests] == ["capabilities"]
        client.closed = True


def test_long_poll_and_timing_negotiation_can_fall_back_to_nonblocking():
    def response(message):
        if message['op'] == 'capabilities':
            return dict(result_wait_ms=20, inference_timing_format='host-boundaries-v1')
        return dict(chunk=None, result_wait_supported=False)

    with tcp_peer(response) as (address, requests):
        client = WholebodyJSONClient(f'tcp://{address[0]}:{address[1]}')
        client.call('poll', after=-1)
        client.call('poll', after=-1)
        assert requests[1]['wait_ms'] == 20
        assert requests[1]['timing_format'] == 'host-boundaries-v1'
        assert 'wait_ms' not in requests[2]
        client.closed = True


def test_sync_rejected_inference_retries_on_fresh_observation():
    acknowledged = threading.Event()
    submitted = threading.Event()

    class Client:
        mode = 'SYNC'
        def __init__(self):
            self.observations = []

        def call(self, op, **values):
            if op == 'poll':
                return dict(chunk=None)
            self.observations.append(values)
            if len(self.observations) == 1:
                acknowledged.set()
                return dict(accepted_step=0, inference_submitted=False)
            submitted.set()
            return dict(accepted_step=1, inference_submitted=True)

        def close(self):
            pass

    client = Client()
    worker = AsyncModelClient(client)
    try:
        frame = dict(base_time_ns=1, wrist_time_ns=1)
        worker.submit_latest(dict(samples=[dict(step=0)], frames=[frame], infer=True))
        assert acknowledged.wait(1)
        # This queue item arrives before the first ACK is processed; upload
        # order still has to preserve the outstanding SYNC inference attempt.
        worker.submit_latest(dict(samples=[dict(step=1)], frames=[dict(frame, base_time_ns=2)], infer=False))
        assert submitted.wait(1)
        assert client.observations[1]['infer'] is True
    finally:
        worker.close()


def test_model_owned_results_remain_in_predecessor_order_until_consumed():
    from gr00t.rl.data_collection.vla_reference.execution_clock import PublishedClock

    delivered = threading.Event()

    class Client:
        mode = 'RTC'
        capabilities = dict(runtime_rtc_parameters=True,
            execution_clock_format='execution-clock-v1',
            inference_timing_format='host-boundaries-v1',
            prepared_input_admission='latest-ready-v1')

        def negotiate(self):
            pass

        def call(self, op, **values):
            after = values['after']
            if after >= 2:
                delivered.set()
                return dict(chunk=None)
            sequence = after + 1 if after >= 1 else 1
            return dict(chunk=dict(epoch=1, sequence=sequence, source_step=0,
                request_id=sequence, targets=[{}]*50, rtc_execution_horizon=10,
                inference_timing=dict(rtc_reference_sequence=-1 if sequence==1 else 1)),
                execution_timing=dict(clock_id=clock.snapshot().clock_id, clock_epoch=1,
                                      started_ns=1, generated_ns=1))

        def close(self):
            pass

    clock = PublishedClock()
    clock.publish(1, 0, 1)
    worker = AsyncModelClient(Client(), execution_clock=clock)
    try:
        assert delivered.wait(1)
        assert worker.pop_latest()['sequence'] == 1
        assert worker.pop_latest()['sequence'] == 2
        assert worker.pop_latest() is None
    finally:
        worker.close()


def test_persistent_tcp_reuses_independent_upload_poll_and_clock_channels():
    accepted=[]
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            accepted.append(self.request)
            while True:
                try:
                    count=struct.unpack('!Q',receive_exact(self.request,8))[0]
                    request=json.loads(receive_exact(self.request,count))
                except (OSError,ConnectionError):return
                response=dict(version=2,session=request['session'],ok=True,chunk=None)
                if request['op']=='capabilities':response['persistent_tcp']=True
                encoded=json.dumps(response).encode()
                try:self.request.sendall(struct.pack('!Q',len(encoded))+encoded)
                except OSError:return
    server=socketserver.ThreadingTCPServer(('127.0.0.1',0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    client=WholebodyJSONClient('tcp://127.0.0.1:'+str(server.server_address[1]))
    try:
        for operation in ('observe','poll','clock'):
            client.call(operation);client.call(operation)
        assert len(accepted)==4  # Discovery plus three reused channels.
    finally:
        client.close();client.release_complete.wait(2)
        server.shutdown();server.server_close();thread.join(2)


def test_async_poll_follows_execution_revision_instead_of_idle_rpc_storm():
    from types import SimpleNamespace as NS
    worker=object.__new__(AsyncModelClient)
    worker.stop=threading.Event();worker.sequence=-1;worker._negotiate=lambda:None
    worker._failed=lambda error:pytest.fail(str(error))
    revision=[0];calls=[];first=threading.Event();second=threading.Event()
    def call(*args,**kw):
        calls.append(revision[0]);first.set()
        if len(calls)>1:second.set()
        return dict(chunk=None)
    worker.client=NS(mode='RTC',call=call,result_wait_ms=20)
    worker.runtime=NS(clock=NS(snapshot=lambda:NS(revision=revision[0])),received=lambda result:None)
    thread=threading.Thread(target=worker._poll);thread.start()
    try:
        assert first.wait(1)
        assert not second.wait(.03)
        revision[0]=1
        assert second.wait(1)
        assert calls[:2]==[0,1]
    finally:worker.stop.set();thread.join(1)
