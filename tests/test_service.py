import asyncio
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from experiments.hw3.artifacts import EXPERIMENT
from experiments.hw4.fetch_model import fetch_model
from experiments.hw4.load_test import CLIENTS, latency, length_group, signature
from experiments.hw4.plot import pairs
from scripts.data.sources import ROOT
from src.pii_improver.detector.common import load
from src.pii_improver.detector.rules import RegexDetector
from src.pii_improver.service import __main__ as cli
from src.pii_improver.service.app import create_app
from src.pii_improver.service.runtime import BusyError, LoadedPolicy, Runtime, mask
from src.pii_improver.service.schemas import TARGETS

HOST = "http://127.0.0.1"


def test_model_download_checks_hash_and_reuses_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    weights = b"model"
    protocol = {
        "base_checkpoint": "revision",
        "base_files_sha256": {"encoder_config/config.json": hashlib.sha256(weights).hexdigest()},
    }
    for path, data in (
        (tmp_path / "experiments/hw3/protocol.json", protocol),
        (tmp_path / "src/pii_improver/detector/config.json", {"guard": {"model": "test/model"}}),
    ):
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    target = tmp_path / "models/guard-uni/encoder_config/config.json"
    with patch("experiments.hw4.fetch_model.urlopen") as download:
        download.side_effect = [BytesIO(b"partial"), BytesIO(weights)]
        with pytest.raises(ValueError, match="Контрольная сумма"):
            fetch_model()
        assert not list(target.parent.iterdir())
        fetch_model()
        fetch_model()
        assert target.read_bytes() == weights
        assert download.call_count == 2
        assert download.call_args.args[0].endswith(
            "/test/model/resolve/revision/encoder_config/config.json"
        )


@pytest.mark.parametrize("container", [False, True])
def test_service_launch_parameters(container, tmp_path, monkeypatch):
    (tmp_path / "model.safetensors").touch()
    args = ["service", "--base", str(tmp_path)]
    monkeypatch.delenv("PII_TRAINED", raising=False)
    if container:
        args.extend(["--host", "0.0.0.0"])
        monkeypatch.setenv("PII_TRAINED", str(tmp_path))
    monkeypatch.setattr("sys.argv", args)
    with (
        patch.object(cli, "find_spec", return_value=True),
        patch.object(cli, "create_app") as create,
        patch.object(cli.uvicorn, "run") as run,
        patch.dict(cli.os.environ),
    ):
        cli.main()
    create.assert_called_once_with(tmp_path, tmp_path if container else None, "cpu", 32)
    assert run.call_args.kwargs["host"] == ("0.0.0.0" if container else "127.0.0.1")


@pytest.fixture
def policies():
    return {
        "baseline": LoadedPolicy(RegexDetector(), "a" * 64),
        "finetuned": LoadedPolicy(Mock(predict=Mock(return_value=[])), "b" * 64),
    }


@pytest.fixture
def client(policies):
    with (
        patch("src.pii_improver.service.app.load_policies", return_value=policies) as load,
        TestClient(create_app(), base_url=HOST) as http,
    ):
        yield http
        load.assert_called_once()


def test_ready_requires_models():
    http = TestClient(create_app(), base_url=HOST)
    assert http.get("/health").status_code == 200
    assert http.get("/ready").status_code == 503
    assert http.post("/predict", json={"text": "Привет"}).status_code == 503


def test_swagger_and_models_are_local(client):
    assert client.get("/ready").json()["ready"]
    html = client.get("/docs").text
    for path in ("/swagger/swagger-ui-bundle.js", "/swagger/swagger-ui.css"):
        assert path in html
        assert client.get(path).status_code == 200
    assert "cdn." not in html
    assert set(client.get("/openapi.json").json()["paths"]) == {
        "/health",
        "/ready",
        "/predict",
        "/policy",
        "/policy/switch",
        "/policy/rollback",
    }


def test_mask_uses_original_offsets_and_excludes_non_target_types(client):
    text = "  🧑 Почта demo@example.org и test@example.org.\n"
    rsp = client.post("/predict", json={"text": text})
    assert rsp.status_code == 200
    assert rsp.headers["cache-control"] == "no-store"
    result = rsp.json()
    assert result["masked_text"] == "  🧑 Почта [EMAIL] и [EMAIL].\n"
    assert [text[e["start"] : e["end"]] for e in result["entities"]] == [
        "demo@example.org",
        "test@example.org",
    ]
    assert len(signature(text, result)) == 2
    assert "demo@example.org" not in rsp.text
    assert result["queue_ms"] >= 0 and result["inference_ms"] >= 0
    assert len(TARGETS) == 13
    assert mask("127.0.0.1", [{"type": "IP_ADDRESS", "start": 0, "end": 9}]) == ("127.0.0.1", [])


def test_policy_is_selected_only_from_loaded_versions(client, policies):
    assert client.post("/policy/rollback").status_code == 409
    assert client.post("/policy/switch", json={"policy": "external"}).status_code == 422
    assert client.get("/policy").json()["active"] == "baseline"
    switch = {"policy": "finetuned"}
    for _ in range(2):
        state = client.post("/policy/switch", json=switch).json()
        assert (state["active"], state["previous"], state["revision"]) == (
            "finetuned",
            "baseline",
            2,
        )
    msg = {"text": "demo@example.org"}
    assert client.post("/predict", json=msg).json()["masked_text"] == msg["text"]
    assert client.post("/policy/rollback").json()["revision"] == 3
    assert client.post("/predict", json=msg).json()["masked_text"] == "[EMAIL]"
    assert client.post("/policy/rollback").status_code == 409
    del policies["finetuned"]
    assert client.post("/policy/switch", json=switch).status_code == 409
    assert client.get("/policy").json()["active"] == "baseline"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"text": ""},
        {"text": " \t"},
        {"text": "a" * 4097},
        {"text": 1},
        {"text": "demo@example.org", "policy": "baseline"},
    ],
)
def test_invalid_payloads_do_not_echo_inputs(client, body):
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert "demo@example.org" not in response.text
    assert not client.get("/policy").json()["accepted"]


def test_body_limit_and_origin(client):
    assert client.post("/predict", content=b"a" * 65537).status_code == 413
    response = client.post(
        "/policy/switch", json={"policy": "finetuned"}, headers={"origin": "http://example.org"}
    )
    assert response.status_code == 403
    assert client.get("/policy").json()["active"] == "baseline"


def test_full_queue_rejects_excess_requests_and_recovers(policies):
    entered, finish = Event(), Event()

    def wait(text):
        entered.set()
        assert finish.wait(5)
        return []

    policies["baseline"] = LoadedPolicy(Mock(predict=wait), "a" * 64)
    with (
        patch("src.pii_improver.service.app.load_policies", return_value=policies),
        TestClient(create_app(capacity=1), base_url=HOST) as http,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        try:
            first = pool.submit(http.post, "/predict", json={"text": "Первый"})
            assert entered.wait(3)
            assert http.get("/ready").json()["in_flight"] == 1
            busy = http.post("/predict", json={"text": "Второй"})
            assert busy.status_code == 429 and busy.headers["Retry-After"] == "1"
        finally:
            finish.set()
        assert first.result().json()["request_id"] == 1
        assert http.post("/predict", json={"text": "Повтор"}).json()["request_id"] == 2


def test_cancelled_request_keeps_slot_until_inference_finishes(policies):
    entered, finish = Event(), Event()

    def wait(text):
        entered.set()
        assert finish.wait(5)
        return []

    policies["baseline"] = LoadedPolicy(Mock(predict=wait), "a" * 64)

    async def scenario(pool):
        service = Runtime(policies, pool, capacity=1)
        request = asyncio.create_task(service.predict("Первый"))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            with pytest.raises(BusyError):
                await service.predict("Второй")
        finally:
            finish.set()
        await asyncio.get_running_loop().run_in_executor(pool, finish.wait)
        assert service.in_flight == 0
        assert (await service.predict("Повтор")).request_id == 2

    with ThreadPoolExecutor(max_workers=1) as pool:
        asyncio.run(scenario(pool))


def test_bad_model_offsets_do_not_expose_input_or_block_queue(client, policies, caplog):
    text = "demo@example.org"
    client.post("/policy/switch", json={"policy": "finetuned"})
    model = policies["finetuned"].detector
    model.predict.side_effect = [
        [{"start": 0, "end": 99, "type": "EMAIL", "text": text}],
        [{"start": 0, "end": 5, "type": "EMAIL"}, {"start": 2, "end": 6, "type": "EMAIL"}],
        RuntimeError(text),
        [],
    ]
    for _ in range(3):
        result = client.post("/predict", json={"text": text})
        assert result.status_code == 500
        assert text not in result.text and text not in caplog.text
    assert not client.get("/ready").json()["in_flight"]
    assert client.post("/predict", json={"text": "Привет"}).status_code == 200


def test_queued_requests_keep_their_policy_after_switch_and_rollback(policies):
    started, release = Event(), Event()

    def wait_for_switch(text):
        started.set()
        assert release.wait(5)
        return [{"start": 0, "end": len(text), "type": "EMAIL"}]

    policies["baseline"] = LoadedPolicy(Mock(predict=wait_for_switch), "a" * 64)

    async def scenario(pool):
        service = Runtime(policies, pool, capacity=3)
        try:
            first = asyncio.create_task(service.predict("Первый"))
            assert await asyncio.to_thread(started.wait, 3)
            queued = asyncio.create_task(service.predict("Второй"))
            await asyncio.sleep(0)
            assert service.switch("finetuned").in_flight == 2
            last = asyncio.create_task(service.predict("Третий"))
            await asyncio.sleep(0)
            assert service.rollback().in_flight == 3
            with pytest.raises(BusyError):
                await service.predict("Перегрузка")
        finally:
            release.set()
        results = await asyncio.gather(first, queued, last)
        assert [(r.request_id, r.revision, r.masked_text) for r in results] == [
            (1, 1, "[EMAIL]"),
            (2, 1, "[EMAIL]"),
            (3, 2, "Третий"),
        ]
        assert service.in_flight == 0 and service.active == "baseline"

    with ThreadPoolExecutor(max_workers=1) as pool:
        asyncio.run(scenario(pool))


def test_benchmark_checks_masks_and_computes_percentiles():
    assert latency([1, 11]) == {"p50": 6, "p95": 10.5, "p99": 10.9}
    assert [length_group("а" * n) for n in (100, 101, 400, 401)] == [
        "short",
        "medium",
        "medium",
        "long",
    ]
    with pytest.raises(ValueError):
        signature("Тест", {"entities": [], "masked_text": "Изменённый текст"})


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_published_load_test_uses_matching_models_and_counts(device):
    data = load(ROOT / "eda/development_manifest.json")
    weights = load(EXPERIMENT / "results/final.json")
    report = load(ROOT / f"experiments/hw4/results/{device}.json")
    assert report["device"] == device
    assert report["opt_train_sha256"] == data["outputs"]["opt_train.jsonl"]["sha256"]
    assert report["weights_sha256"] == {
        "baseline": weights["base_weights_sha256"],
        "finetuned": weights["weights_sha256"],
    }
    assert [n for n, _, _ in pairs(report)] == list(CLIENTS)
    count = sum(report["lengths"].values())
    assert count == 600
    for row in report["trials"]:
        assert row["sent"] == count == row["received"]
        assert row["rps"] == pytest.approx(row["received"] / row["seconds"], abs=0.002)
        assert not row["errors"] and not row["id_errors"] and not row["mismatches"]
        for field in ("http_ms", "queue_ms", "inference_ms"):
            times = row[field]
            assert 0 <= times["p50"] <= times["p95"] <= times["p99"]

    (switch,) = (r for r in report["trials"] if r["policy"] == "switch")
    start, rollback = switch["changes"]
    assert (start["policy"], rollback["policy"]) == ("finetuned", "baseline")
    assert start["in_flight"] > 0 and rollback["in_flight"] > 0
    a, b = start["accepted_before"], rollback["accepted_before"]
    rev = start["revision"]
    assert switch["responses_by_revision"] == {
        str(rev - 1): a,
        str(rev): b - a,
        str(rev + 1): count - b,
    }
