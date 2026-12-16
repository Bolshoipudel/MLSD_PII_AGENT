import argparse
import json
import os
import platform
import random
import socket
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
from importlib.metadata import version
from pathlib import Path
from statistics import quantiles
from time import perf_counter, sleep

from experiments.hw3.artifacts import digest, write_json
from experiments.hw3.prepare import DEVELOPMENT, development_rows
from src.pii_improver.service.schemas import TARGETS

ADDRESS = "127.0.0.1"
SEED = 42
TIMEOUT = 60
WARMUP = 12
CLIENTS = (1, 2, 4, 8, 16, 32)
POLICIES = ("baseline", "finetuned")


def request(conn, path, body=None):
    payload = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    headers = {"Content-Type": "application/json"}
    if path != "/predict":
        headers["Connection"] = "close"
    conn.request("GET" if body is None else "POST", path, payload, headers)
    response = conn.getresponse()
    raw = response.read()
    if response.status != 200:
        raise HTTPException(f"HTTP {response.status}")
    return json.loads(raw)


@contextmanager
def server(args):
    with socket.socket() as sock:
        sock.bind((ADDRESS, 0))
        port = sock.getsockname()[1]
    command = [
        sys.executable,
        "-m",
        "src.pii_improver.service",
        "--port",
        str(port),
        "--device",
        args.device,
        "--base",
        str(args.base),
        "--trained",
        str(args.trained),
        "--capacity",
        str(max(CLIENTS)),
    ]
    started = perf_counter()
    with subprocess.Popen(command, env=dict(os.environ, OMP_NUM_THREADS="4")) as process:
        try:
            while process.poll() is None and perf_counter() - started < 240:
                conn = HTTPConnection(ADDRESS, port, timeout=TIMEOUT)
                try:
                    info = request(conn, "/ready")
                except ConnectionRefusedError:
                    sleep(0.1)
                    continue
                finally:
                    conn.close()
                if info["pid"] != process.pid or not info["ready"]:
                    raise RuntimeError("На порту другой процесс или сервис не готов")
                yield port, info, round(perf_counter() - started, 3)
                return
            raise RuntimeError("Сервис не запустился")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()


def latency(values):
    if not values:
        return {}
    q = quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
    return {f"p{p}": round(q[p - 1], 2) for p in (50, 95, 99)}


def length_group(text):
    if len(text) <= 100:
        return "short"
    return "medium" if len(text) <= 400 else "long"


def signature(text, response):
    # Сверяем маски с исходными границами без записи текстов в отчёт.
    spans = []
    cursor, parts = 0, []
    for entity in response["entities"]:
        a, b, label = entity["start"], entity["end"], entity["type"]
        if not cursor <= a < b <= len(text) or label not in TARGETS:
            raise ValueError("Некорректный фрагмент")
        parts.extend((text[cursor:a], f"[{label}]"))
        spans.append((a, b, label))
        cursor = b
    if "".join(parts) + text[cursor:] != response["masked_text"]:
        raise ValueError("Текст не совпадает с масками")
    return tuple(spans)


def trial(port, texts, clients, policy, reference):
    control = HTTPConnection(ADDRESS, port, timeout=TIMEOUT)
    switching = policy == "switch"
    initial = "baseline" if switching else policy
    state = request(control, "/policy/switch", {"policy": initial})
    if state["active"] != initial or state["in_flight"]:
        raise RuntimeError("Начальная политика не выбрана или остались незавершённые запросы")
    before = request(control, "/ready")
    errors = Counter()
    boundaries = [state]
    changes = []
    results = []
    worker = threading.local()
    connections = []

    def initialize():
        worker.conn = HTTPConnection(ADDRESS, port, timeout=TIMEOUT)
        connections.append(worker.conn)

    def predict(i):
        begin = perf_counter()
        try:
            answer = request(worker.conn, "/predict", {"text": texts[i]})
        except TimeoutError:
            worker.conn.close()
            return "timeout"
        except (OSError, HTTPException) as exc:
            worker.conn.close()
            return str(exc) if type(exc) is HTTPException else type(exc).__name__
        elapsed = (perf_counter() - begin) * 1000
        spans = signature(texts[i], answer)
        return {
            "index": i,
            "id": answer["request_id"],
            "policy": answer["policy"],
            "revision": answer["revision"],
            "spans": spans,
            "elapsed": elapsed,
            "queue": answer["queue_ms"],
            "inference": answer["inference_ms"],
        }

    with ThreadPoolExecutor(max_workers=clients, initializer=initialize) as pool:
        started = perf_counter()
        futures = [pool.submit(predict, i) for i in range(len(texts))]
        for done, future in enumerate(as_completed(futures), 1):
            item = future.result()
            if isinstance(item, str):
                errors[item] += 1
            else:
                results.append(item)
            if switching and done in (len(texts) // 3, 2 * len(texts) // 3):
                change_start = perf_counter()
                if not changes:
                    snapshot = request(control, "/policy/switch", {"policy": "finetuned"})
                else:
                    snapshot = request(control, "/policy/rollback", {})
                changes.append(
                    {
                        "policy": snapshot["active"],
                        "revision": snapshot["revision"],
                        "accepted_before": snapshot["accepted"] - state["accepted"],
                        "in_flight": snapshot["in_flight"],
                        "elapsed_ms": round(1000 * (perf_counter() - change_start), 2),
                    }
                )
                boundaries.append(snapshot)
        seconds = perf_counter() - started

    for conn in connections:
        conn.close()
    after = request(control, "/ready")
    final = request(control, "/policy")
    control.close()
    ids = {r["id"] for r in results}
    expected = set(range(state["accepted"] + 1, final["accepted"] + 1))
    mismatches = 0
    for row in results:
        expected_policy = next(s for s in reversed(boundaries) if row["id"] > s["accepted"])
        key = (expected_policy["active"], row["index"])
        if clients == 1 and not switching:
            reference[key] = row["spans"]
        if (
            row["policy"] != expected_policy["active"]
            or row["revision"] != expected_policy["revision"]
            or row["spans"] != reference.get(key)
        ):
            mismatches += 1

    report = {
        "policy": policy,
        "clients": clients,
        "sent": len(texts),
        "received": len(results),
        "errors": dict(errors),
        "id_errors": len(expected ^ ids) + len(results) - len(ids),
        "mismatches": mismatches,
        "seconds": round(seconds, 3),
        "rps": round(len(results) / seconds, 3),
        "http_ms": latency([r["elapsed"] for r in results]),
        "queue_ms": latency([r["queue"] for r in results]),
        "inference_ms": latency([r["inference"] for r in results]),
        "cpu_seconds": round(after["cpu_seconds"] - before["cpu_seconds"], 3),
    }
    if clients == 1:
        report["length_ms"] = {
            name: latency(
                [r["elapsed"] for r in results if length_group(texts[r["index"]]) == name]
            )
            for name in ("short", "medium", "long")
        }
    if switching:
        if [s["active"] for s in boundaries] != ["baseline", "finetuned", "baseline"]:
            raise RuntimeError("Не удалось переключить версию или выполнить откат")
        if any(not c["in_flight"] for c in changes):
            raise RuntimeError("Во время переключения не было нагрузки")
        report["changes"] = changes
        report["responses_by_revision"] = dict(
            sorted(Counter(r["revision"] for r in results).items())
        )
    print(
        policy, clients, report["rps"], "req/s", report["http_ms"], "ms", dict(errors), flush=True
    )
    return report


def benchmark(args):
    source = DEVELOPMENT / "opt_train.jsonl"
    rows = development_rows(source, "opt_train")
    texts = [row["text"] for row in random.Random(SEED).sample(rows, args.requests)]
    with server(args) as (port, info, startup):
        conn = HTTPConnection(ADDRESS, port, timeout=TIMEOUT)
        for policy in POLICIES:
            state = request(conn, "/policy/switch", {"policy": policy})
            for text in texts[:WARMUP]:
                request(conn, "/predict", {"text": text})
        conn.close()
        print(args.device, "ready in", startup, "s, warmup complete", flush=True)
        trials, reference = [], {}
        for i, clients in enumerate(CLIENTS):
            for policy in POLICIES if i % 2 == 0 else reversed(POLICIES):
                trials.append(trial(port, texts, clients, policy, reference))
        trials.append(trial(port, texts, 8, "switch", reference))
        peak = request(conn, "/ready")["peak_cuda_bytes"]
        conn.close()
        status = Path(f"/proc/{info['pid']}/status").read_text()
        peak_rss = int(status.split("VmHWM:")[1].split()[0]) * 1024
    return {
        "device": args.device,
        "cpu": next(
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        "gpu": info["gpu"],
        "omp_threads": 4,
        "capacity": info["capacity"],
        "python": platform.python_version(),
        "packages": {
            k: version(k) for k in ("torch", "gliner2", "transformers", "fastapi", "uvicorn")
        },
        "weights_sha256": state["weights_sha256"],
        "opt_train_sha256": digest(source),
        "seed": SEED,
        "lengths": dict(Counter(map(length_group, texts))),
        "warmup_per_policy": WARMUP,
        "timeout_seconds": TIMEOUT,
        "startup_seconds": startup,
        "peak_rss_bytes": peak_rss,
        "peak_cuda_bytes": peak,
        "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description="Сравнить две версии Guard через локальный HTTP")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--base", type=Path, default=Path("models/guard-uni"))
    parser.add_argument(
        "--trained", type=Path, default=Path("runs/hw3-local/final/checkpoints/final")
    )
    parser.add_argument("--requests", type=int, default=600)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.requests < 48 or args.out.exists():
        parser.error("Нужны минимум 48 запросов на режим и новый путь для отчёта")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = benchmark(args)
    write_json(args.out, result)
    if any(t["errors"] or t["id_errors"] or t["mismatches"] for t in result["trials"]):
        raise SystemExit("В отчёте есть ошибки HTTP или расхождения результатов")


if __name__ == "__main__":
    main()
