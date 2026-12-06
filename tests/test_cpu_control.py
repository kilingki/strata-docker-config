import asyncio

import pytest

from controller.lifecycle import WorkerFailure
from tests.fakes import CHAT, FakeUpstream, FakeWorker, build, client_for


@pytest.mark.cpu_control
def test_initial_status_and_health() -> None:
    async def scenario() -> None:
        worker = FakeWorker()
        app, _ = build(worker)
        async with client_for(app) as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"controller": "ok"}

            status = await client.get("/control/status")
            assert status.status_code == 200
            assert status.json() == {
                "state": "unloaded",
                "residency": "not_resident",
                "active_requests": 0,
                "last_error": None,
            }

            infer = await client.post("/v1/chat/completions", json=CHAT)
            assert infer.status_code == 503

    asyncio.run(scenario())


@pytest.mark.cpu_control
def test_control_body_validation() -> None:
    async def scenario() -> None:
        app, _ = build(FakeWorker())
        async with client_for(app) as client:
            for endpoint in ("/control/load", "/control/unload"):
                bad_json = await client.post(endpoint, content=b"{invalid", headers={"content-type": "application/json"})
                assert bad_json.status_code == 400
                assert bad_json.json()["error"]["code"] == "BAD_REQUEST"

                non_empty = await client.post(endpoint, json={"model": "x"})
                assert non_empty.status_code == 400
                assert non_empty.json()["error"]["code"] == "BAD_REQUEST"

                empty_obj = await client.post(endpoint, json={})
                assert empty_obj.status_code == 200

    asyncio.run(scenario())


@pytest.mark.cpu_control
def test_load_unload_idempotency_and_concurrent_coalescing() -> None:
    async def scenario() -> None:
        worker = FakeWorker()
        worker.start_gate = asyncio.Event()
        app, _ = build(worker)
        async with client_for(app) as client:
            t1 = asyncio.create_task(client.post("/control/load"))
            await worker.entered_start.wait()
            status_loading = await client.get("/control/status")
            assert status_loading.json()["state"] == "loading"

            t2 = asyncio.create_task(client.post("/control/load", json={}))
            conflict_unload = await client.post("/control/unload")
            assert conflict_unload.status_code == 409
            assert conflict_unload.json()["error"]["code"] == "LIFECYCLE_CONFLICT"

            worker.start_gate.set()
            r1, r2 = await asyncio.gather(t1, t2)
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r1.json()["state"] == "ready"
            assert r1.json()["residency"] == "resident"
            assert worker.start_count == 1

            # Idempotent load when already ready
            r3 = await client.post("/control/load")
            assert r3.status_code == 200
            assert worker.start_count == 1

            # Unload coalescing & conflict with load
            worker.stop_gate = asyncio.Event()
            u1 = asyncio.create_task(client.post("/control/unload"))
            await worker.entered_stop.wait()
            status_unloading = await client.get("/control/status")
            assert status_unloading.json()["state"] == "unloading"

            u2 = asyncio.create_task(client.post("/control/unload"))
            conflict_load = await client.post("/control/load")
            assert conflict_load.status_code == 409
            assert conflict_load.json()["error"]["code"] == "LIFECYCLE_CONFLICT"

            worker.stop_gate.set()
            ur1, ur2 = await asyncio.gather(u1, u2)
            assert ur1.status_code == 200
            assert ur2.status_code == 200
            assert ur1.json()["state"] == "unloaded"
            assert ur1.json()["residency"] == "not_resident"
            assert worker.stop_count == 1

    asyncio.run(scenario())


@pytest.mark.cpu_control
def test_busy_protection_body_limits_and_active_accounting() -> None:
    async def scenario() -> None:
        worker = FakeWorker()
        upstream = FakeUpstream()
        upstream.hold = asyncio.Event()
        app, lifecycle = build(worker, upstream, max_body_bytes=256, max_output_tokens=64)
        async with client_for(app) as client:
            assert (await client.post("/control/load")).status_code == 200

            # GET /v1/models does not increment active_requests
            models = await client.get("/v1/models")
            assert models.status_code == 200
            assert (await client.get("/control/status")).json()["active_requests"] == 0

            # Oversized body rejected before inference
            too_big = await client.post("/v1/chat/completions", content=b"x" * 300)
            assert too_big.status_code == 413

            # Output limit enforced across chat/responses/messages
            over_out = await client.post(
                "/v1/messages",
                json={"max_tokens": 128, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert over_out.status_code == 400

            # Start active inference request and verify 409 BUSY on unload
            upstream.opened.clear()
            req_task = asyncio.create_task(client.post("/v1/chat/completions", json=CHAT))
            await upstream.opened.wait()
            status_busy = (await client.get("/control/status")).json()
            assert status_busy["active_requests"] == 1

            unload_busy = await client.post("/control/unload")
            assert unload_busy.status_code == 409
            assert unload_busy.json()["error"]["code"] == "BUSY"

            upstream.hold.set()
            resp = await req_task
            assert resp.status_code == 200
            # Let background release finish
            await asyncio.sleep(0.02)
            assert (await client.get("/control/status")).json()["active_requests"] == 0

            assert (await client.post("/control/unload")).status_code == 200
            await lifecycle.shutdown()

    asyncio.run(scenario())


@pytest.mark.cpu_control
def test_client_disconnect_keeps_active_requests_until_upstream_finishes() -> None:
    async def scenario() -> None:
        worker = FakeWorker()
        upstream = FakeUpstream()
        upstream.hold = asyncio.Event()
        app, lifecycle = build(worker, upstream)
        async with client_for(app) as client:
            assert (await client.post("/control/load")).status_code == 200

            req_task = asyncio.create_task(client.post("/v1/chat/completions", json=CHAT))
            await upstream.opened.wait()
            req_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await req_task

            # Still active because upstream stream has not completed
            assert (await client.get("/control/status")).json()["active_requests"] == 1
            busy_unload = await client.post("/control/unload")
            assert busy_unload.status_code == 409
            assert busy_unload.json()["error"]["code"] == "BUSY"

            upstream.hold.set()
            await asyncio.sleep(0.03)
            assert (await client.get("/control/status")).json()["active_requests"] == 0
            assert (await client.post("/control/unload")).status_code == 200
            await lifecycle.shutdown()

    asyncio.run(scenario())


@pytest.mark.cpu_control
def test_failure_recovery_and_shutdown() -> None:
    async def scenario() -> None:
        worker = FakeWorker()
        worker.fail_start = WorkerFailure("CUDA out of memory", "not_resident")
        app, lifecycle = build(worker)
        async with client_for(app) as client:
            failed_load = await client.post("/control/load")
            assert failed_load.status_code == 500
            status = (await client.get("/control/status")).json()
            assert status["state"] == "failed"
            assert status["residency"] == "not_resident"
            assert status["last_error"]["code"] == "LOAD_FAILED"

            # Retry load succeeds when residency=not_resident
            worker.fail_start = None
            ok_load = await client.post("/control/load")
            assert ok_load.status_code == 200
            assert ok_load.json()["state"] == "ready"
            assert ok_load.json()["last_error"] is None

            # Failed unload leaves failed + resident and blocks reload until recovery unload succeeds
            worker.stop_failure = WorkerFailure("still alive", "resident")
            failed_unload = await client.post("/control/unload")
            assert failed_unload.status_code == 500
            assert (await client.get("/control/status")).json()["residency"] == "resident"

            blocked_load = await client.post("/control/load")
            assert blocked_load.status_code == 409
            assert blocked_load.json()["error"]["code"] == "LIFECYCLE_CONFLICT"

            worker.stop_failure = None
            recovered = await client.post("/control/unload")
            assert recovered.status_code == 200
            assert recovered.json() == {
                "state": "unloaded",
                "residency": "not_resident",
                "active_requests": 0,
                "last_error": None,
            }

            # Unexpected worker exit transitions ready -> failed
            assert (await client.post("/control/load")).status_code == 200
            worker.alive = False
            worker.ownership_value = "all_dead"
            await lifecycle.note_worker_exit(lifecycle._generation, "all_dead")
            exited_status = (await client.get("/control/status")).json()
            assert exited_status["state"] == "failed"
            assert exited_status["residency"] == "not_resident"
            assert exited_status["last_error"]["code"] == "WORKER_EXITED"

            # Reload and verify shutdown stops worker
            assert (await client.post("/control/load")).status_code == 200
            await lifecycle.shutdown()
            assert worker.alive is False
            assert (await client.get("/control/status")).json()["state"] == "unloaded"

    asyncio.run(scenario())
