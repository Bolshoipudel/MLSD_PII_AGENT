import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

from experiments.hw3.artifacts import PROTOCOL, verify_base, verify_trained
from src.pii_improver.detector.common import HERE, check_spans, load
from src.pii_improver.detector.guard import GuardDetector
from src.pii_improver.detector.hybrid import HybridDetector
from src.pii_improver.detector.rules import RegexDetector

from .schemas import TARGETS, PolicyState, Prediction, Span


@dataclass(frozen=True)
class LoadedPolicy:
    detector: HybridDetector
    weights_sha256: str


def load_policies(base, trained, device):
    protocol = load(PROTOCOL)
    snapshots = {"baseline": (base, verify_base(base, protocol))}
    if trained is not None:
        manifest = verify_trained(trained, "final", protocol)
        snapshots["finetuned"] = (trained, manifest["weights_sha256"])
    policies = {}
    for name, (path, sha256) in snapshots.items():
        config = dict(load(HERE / "config.json"), device=device)
        model = GuardDetector(config, local_snapshot=path)
        detector = HybridDetector(model, RegexDetector())
        probe = "Почта demo@example.org"
        masked, _ = mask(probe, detector.predict(probe))
        if "demo@example.org" in masked:
            raise RuntimeError(f"Модель {name} не прошла пробный запрос")
        policies[name] = LoadedPolicy(detector, sha256)
    return policies


def mask(text, entities):
    check_spans(text, entities)
    parts, spans = [], []
    cursor = 0
    for entity in entities:
        if entity["type"] not in TARGETS:
            continue
        span = Span(type=entity["type"], start=entity["start"], end=entity["end"])
        if span.start < cursor:
            raise ValueError("Нарушен порядок границ ПД")
        parts.extend((text[cursor : span.start], f"[{span.type}]"))
        cursor = span.end
        spans.append(span)
    parts.append(text[cursor:])
    return "".join(parts), spans


class BusyError(Exception):
    pass


class Runtime:
    def __init__(self, policies, executor: ThreadPoolExecutor, capacity):
        if capacity < 1:
            raise ValueError("Нужен хотя бы один слот для инференса")
        self.policies = policies
        self.executor = executor
        self.capacity = capacity
        self.active = "baseline"
        self.previous = None
        self.revision = 1
        self.accepted = 0
        self.in_flight = 0

    def state(self):
        return PolicyState(
            active=self.active,
            previous=self.previous,
            revision=self.revision,
            weights_sha256={k: v.weights_sha256 for k, v in self.policies.items()},
            accepted=self.accepted,
            in_flight=self.in_flight,
        )

    def switch(self, policy):
        if policy not in self.policies:
            raise ValueError("Версия не загружена")
        if self.active != policy:
            self.previous, self.active = self.active, policy
            self.revision += 1
        return self.state()

    def rollback(self):
        if self.previous is None:
            raise ValueError("Нет предыдущей версии")
        self.active, self.previous = self.previous, None
        self.revision += 1
        return self.state()

    def _finished(self, future):
        self.in_flight -= 1
        if not future.cancelled():
            future.exception()

    async def predict(self, text):
        # Фиксируем версию в цикле событий до первого await, включая ожидание в очереди.
        if self.in_flight >= self.capacity:
            raise BusyError
        self.accepted += 1
        self.in_flight += 1
        name, revision, request_id = self.active, self.revision, self.accepted
        detector = self.policies[name].detector
        submitted = perf_counter()

        def run():
            started = perf_counter()
            masked, spans = mask(text, detector.predict(text))
            return Prediction(
                request_id=request_id,
                policy=name,
                revision=revision,
                masked_text=masked,
                entities=spans,
                queue_ms=round((started - submitted) * 1000, 3),
                inference_ms=round((perf_counter() - started) * 1000, 3),
            )

        task = asyncio.get_running_loop().run_in_executor(self.executor, run)
        task.add_done_callback(self._finished)
        # Отключение клиента не освобождает слот до завершения инференса.
        return await asyncio.shield(task)
