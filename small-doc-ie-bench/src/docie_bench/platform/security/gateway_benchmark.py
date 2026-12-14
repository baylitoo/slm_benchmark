"""Latency the privacy gateway adds, measured by context length.

Times the gateway's own work only (guardrails, detection + masking, restore)
on deterministic synthetic conversations, for every analyzer configuration this
server offers. No provider is ever called: restore runs on an echo of the
masked text. Encoder configurations go through the real deployments.

Token counts are estimates (characters / 4). Results hold durations and counts,
never text.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import random
import threading
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import httpx
from pydantic import BaseModel, Field

from docie_bench.platform.security import gateway
from docie_bench.platform.security import gateway_benchmark_store as store
from docie_bench.platform.security.gateway import (
    CHARS_PER_TOKEN,
    AnalyzeFn,
    GatewayOptions,
    GuardrailOptions,
)

logger = logging.getLogger(__name__)

DEFAULT_SIZES = (1_000, 4_000, 16_000, 32_000, 64_000, 128_000)
MIN_TOKENS, MAX_TOKENS = 100, 1_000_000
MESSAGE_TOKENS = 2_000
PROBE_SECONDS = 20.0
# The guardrails classifier surface accepts at most this much text per call.
CLASSIFIER_MAX_CHARS = 200_000
PROBE_TEXT = "Camille Martin (camille.martin@acme.fr) asked for the March invoice."

GuardrailMode = Literal["off", "heuristics", "classifier"]


class BenchmarkParams(BaseModel):
    sizes: list[Annotated[int, Field(ge=MIN_TOKENS, le=MAX_TOKENS)]] = Field(
        default_factory=lambda: list(DEFAULT_SIZES), min_length=1, max_length=12
    )
    repetitions: int = Field(default=5, ge=1, le=50)
    warmup: int = Field(default=1, ge=0, le=5)
    budget_seconds: float = Field(default=120.0, ge=5.0, le=900.0)
    seed: int = 761


@dataclass(frozen=True)
class Configuration:
    """One way the gateway can be asked to inspect a request."""

    guard_model: str | None = None
    guardrails: GuardrailMode = "off"
    classifier: str | None = None

    @property
    def id(self) -> str:
        analyzer = f"model:{self.guard_model}" if self.guard_model else "rules"
        guard = f"classifier:{self.classifier}" if self.classifier else self.guardrails
        return f"{analyzer}|{guard}"

    @property
    def max_tokens(self) -> int | None:
        return CLASSIFIER_MAX_CHARS // CHARS_PER_TOKEN if self.classifier else None

    def options(self) -> GatewayOptions:
        analyzers = ["regex", "model"] if self.guard_model else ["regex"]
        return GatewayOptions(analyzers=analyzers, guard_model=self.guard_model)

    def view(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "analyzer": "rules+model" if self.guard_model else "rules",
            "guard_model": self.guard_model,
            "guardrails": self.guardrails,
            "classifier": self.classifier,
            "max_tokens": self.max_tokens,
            # The chat route runs heuristic guardrails only; classifier rows show
            # what the classifier layer of /v1/security/guardrails/check costs.
            "applies_to_chat": self.classifier is None,
        }


def configurations(
    pii_guards: Sequence[str] = (), classifiers: Sequence[str] = ()
) -> list[Configuration]:
    """Rules only, then rules + each PII guard; each with every guardrails mode."""
    out: list[Configuration] = []
    for guard_model in (None, *pii_guards):
        out.append(Configuration(guard_model))
        out.append(Configuration(guard_model, "heuristics"))
        out.extend(Configuration(guard_model, "classifier", name) for name in classifiers)
    return out


# ---------------------------------------------------------------------------
# Synthetic conversations
# ---------------------------------------------------------------------------

_FIRST = (
    "Camille", "Julien", "Sophie", "Thomas", "Claire", "Antoine",
    "Emma", "Lucas", "Sarah", "James", "Olivia", "Daniel",
)  # fmt: skip
_LAST = (
    "Martin", "Bernard", "Dubois", "Moreau", "Laurent", "Lefebvre",
    "Garcia", "Roux", "Smith", "Walker", "Bennett", "Hughes",
)  # fmt: skip
_COMPANIES = (
    "Acme Logistique", "Nordia Conseil", "Helios Energie", "Brightwater Ltd",
    "Atelier Verdier", "Kestrel Analytics", "Maison Delcourt", "Orion Freight",
)  # fmt: skip
_DOMAINS = ("acme.fr", "nordia.eu", "helios-energie.fr", "brightwater.co.uk", "kestrel.io")

_PII_PARAGRAPHS = (
    "Bonjour, je vous confirme que {name} de {company} a bien reçu la facture {ref} d'un montant "
    "de {amount} euros. Pour toute question, vous pouvez lui écrire à {email} ou l'appeler au "
    "{phone} avant la fin de la semaine. Le règlement est attendu sous trente jours.",
    "Le virement doit être effectué sur le compte {iban} ouvert au nom de {company} "
    "(SIRET {siret}). Merci d'indiquer la référence {ref} dans le libellé afin que notre service "
    "comptable puisse rapprocher le paiement sans délai.",
    "Suite à notre échange, {name} demande le remboursement de la commande {ref}. La carte "
    "utilisée lors de l'achat se termine ainsi : {card}. Le service client peut le joindre au "
    "{phone} pour confirmer l'adresse de retour.",
    "Hello, this is a reminder that {name} from {company} is still waiting for purchase order "
    "{ref}. Please send the signed copy to {email} and call {phone} if the delivery date of the "
    "shipment has to change again this month.",
    "The refund of {amount} euros for contract {ref} will be paid to IBAN {iban}. {name} asked us "
    "to copy {email} on the confirmation, and to keep the original invoice attached to the file "
    "for the auditors.",
    "Our records show that {company} (SIRET {siret}) renewed its subscription under reference "
    "{ref}. The account owner is {name}; billing questions go to {email}. The card on file is "
    "{card} and expires next year.",
)
_FILLER_PARAGRAPHS = (
    "Le comité de pilotage s'est réuni pour examiner l'avancement du projet de migration. Les "
    "équipes ont terminé la phase de recette et préparent la mise en production. Les principaux "
    "risques concernent la reprise des données historiques et la formation des utilisateurs.",
    "Les ventes du trimestre progressent de sept pour cent par rapport à l'an dernier, portées "
    "par la région ouest. La marge reste stable malgré la hausse des coûts de transport. Le "
    "budget marketing sera révisé lors du prochain comité de direction.",
    "Conformément au contrat, le prestataire s'engage à livrer les rapports mensuels avant le "
    "cinq de chaque mois. Tout retard supérieur à dix jours ouvrés donne lieu à une pénalité "
    "calculée sur le montant de la prestation concernée.",
    "The quarterly review covered delivery times, supplier quality and open support tickets. "
    "Average resolution time improved, although two escalations are still pending. The team "
    "agreed to publish a short status update every Friday until the backlog is cleared.",
    "Please summarise the attached minutes in five bullet points, keep the tone neutral, and "
    "list the decisions separately from the open questions. Mention the deadlines exactly as "
    "written and do not add recommendations that were not discussed.",
    "The new warehouse process reduces manual handling by scanning every pallet at the dock. "
    "Exceptions are routed to a supervisor queue and reviewed twice a day. Early results show "
    "fewer mislabelled shipments and a shorter time between receipt and invoicing.",
)
_SYSTEM = (
    "You are an assistant for a finance and operations team. Answer in the language of the "
    "request, keep answers factual and short."
)


def _luhn_digit(digits: str) -> str:
    total = 0
    for index, char in enumerate(reversed(digits + "0")):
        digit = int(char) * (2 if index % 2 else 1)
        total += digit - 9 if digit > 9 else digit
    return str((10 - total % 10) % 10)


def _digits(rng: random.Random, count: int) -> str:
    return "".join(str(rng.randrange(10)) for _ in range(count))


def _iban(rng: random.Random) -> str:
    bban = _digits(rng, 23)
    check = 98 - int(bban + "152700") % 97  # "FR00" as digits
    compact = f"FR{check:02d}{bban}"
    return " ".join(compact[i : i + 4] for i in range(0, len(compact), 4))


def _identity(rng: random.Random, index: int) -> dict[str, str]:
    first, last = rng.choice(_FIRST), rng.choice(_LAST)
    card = "4" + _digits(rng, 14)
    card += _luhn_digit(card)
    siret = _digits(rng, 13)
    return {
        "name": f"{first} {last}",
        "company": rng.choice(_COMPANIES),
        "email": f"{first}.{last}{index}@{rng.choice(_DOMAINS)}".lower(),
        "phone": "0"
        + str(rng.choice((1, 2, 4, 6, 7)))
        + "".join(f" {rng.randrange(100):02d}" for _ in range(4)),
        "iban": _iban(rng),
        "siret": siret + _luhn_digit(siret),
        "card": " ".join(card[i : i + 4] for i in range(0, 16, 4)),
    }


def conversation(target_tokens: int, seed: int = 761) -> list[dict[str, str]]:
    """A deterministic FR/EN business conversation of ``target_tokens`` (chars / 4).

    About half the paragraphs carry personal data (names, emails, phones, IBAN,
    SIRET, card numbers, all checksum-valid), drawn from a pool that grows by
    one person per 1k tokens so longer contexts hold more distinct values.
    """
    rng = random.Random(f"{seed}:{target_tokens}")  # noqa: S311 - synthetic text, not secrets
    people = [_identity(rng, i) for i in range(max(4, target_tokens // 1000))]
    remaining = target_tokens * CHARS_PER_TOKEN
    messages = [{"role": "system", "content": _SYSTEM[:remaining]}]
    remaining -= len(messages[0]["content"])
    per_message = MESSAGE_TOKENS * CHARS_PER_TOKEN
    role = "user"
    while remaining > 0:
        budget = min(per_message, remaining)
        paragraphs: list[str] = []
        size = 0
        while size < budget:
            if rng.random() < 0.5:
                template = rng.choice(_PII_PARAGRAPHS)
                text = template.format(
                    **rng.choice(people),
                    ref=f"REF-{rng.randrange(10_000, 99_999)}",
                    amount=f"{rng.randrange(120, 98_000)},00",
                )
            else:
                text = rng.choice(_FILLER_PARAGRAPHS)
            paragraphs.append(text)
            size += len(text) + 2
        content = "\n\n".join(paragraphs)[:budget]
        messages.append({"role": role, "content": content})
        remaining -= len(content)
        role = "assistant" if role == "user" else "user"
    return messages


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (``q`` in 0..100)."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = (len(ordered) - 1) * q / 100
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def linear_fit(points: Sequence[tuple[float, float]]) -> dict[str, float] | None:
    """Least squares ``ms = intercept + slope * (tokens / 1000)``.

    One point gives a line through the origin; none gives no fit.
    """
    if not points:
        return None
    if len(points) == 1:
        x, y = points[0]
        return {"intercept_ms": 0.0, "slope_ms_per_1k": round(y / x, 4) if x else 0.0}
    n = len(points)
    mean_x = sum(x for x, _ in points) / n
    mean_y = sum(y for _, y in points) / n
    spread = sum((x - mean_x) ** 2 for x, _ in points)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / spread if spread else 0.0
    return {
        "intercept_ms": round(mean_y - slope * mean_x, 4),
        "slope_ms_per_1k": round(slope, 4),
    }


# ---------------------------------------------------------------------------
# Encoder discovery
# ---------------------------------------------------------------------------

ClassifyFn = Callable[[str, str], Awaitable[None]]
AnalyzerFactory = Callable[[GatewayOptions], AnalyzeFn]


def _classifier(client: httpx.AsyncClient) -> ClassifyFn:
    """Heuristics + one classifier call, as /v1/security/guardrails/check does."""
    from docie_bench.platform.security import guardrails
    from docie_bench.serving.profile_resolver import resolve_extraction_profile

    checks = list(GuardrailOptions().checks)

    async def classify(text: str, model: str) -> None:
        results = guardrails.heuristic_checks(text, checks, denylist=[])  # type: ignore[arg-type]
        profile = resolve_extraction_profile(model_profile=model)
        signals = await guardrails.classify_with_model(
            text,
            profile=profile,
            http_client=client,
            checks=checks,  # type: ignore[arg-type]
        )
        guardrails.merge_model(results, signals)
        guardrails.apply_thresholds(results, None)

    return classify


async def discover(
    classify: ClassifyFn,
    notes: list[str],
    *,
    deadline: float | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> list[Configuration]:
    """Configurations this server can run: one short probe per live encoder
    deployment decides whether it works as a PII guard and/or a classifier.
    Probes stop at ``deadline`` (gateway clock) or on cancel."""

    async def probe(call: Awaitable[Any]) -> None:
        left = PROBE_SECONDS if deadline is None else min(PROBE_SECONDS, deadline - gateway.now())
        await asyncio.wait_for(call, timeout=max(left, 0.001))

    from docie_bench.platform.security import detection

    try:
        models = [m["name"] for m in detection.list_guard_models()]
    except Exception as exc:  # noqa: BLE001 - discovery must not fail the run
        notes.append(f"Encoder deployments could not be listed ({type(exc).__name__}).")
        models = []
    if not models:
        notes.append(
            "No encoder model is deployed on this server: rows that need one "
            "(PII guard model, guardrails classifier) are omitted."
        )
    guards: list[str] = []
    classifiers: list[str] = []
    for name in models:
        if (should_cancel is not None and should_cancel()) or (
            deadline is not None and gateway.now() >= deadline
        ):
            notes.append(f"{name} was not probed: the run stopped first.")
            continue
        try:
            await probe(
                detection.detect_async(PROBE_TEXT, analyzers=("model",), guard_model=name)
            )
            guards.append(name)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"{name} is not usable as a PII guard ({type(exc).__name__}).")
        if gateway.guardrails_available():
            try:
                await probe(classify(PROBE_TEXT, name))
                classifiers.append(name)
            except Exception as exc:  # noqa: BLE001
                notes.append(
                    f"{name} is not usable as a guardrails classifier ({type(exc).__name__})."
                )
    if not gateway.guardrails_available():
        notes.append("Guardrails are not installed on this server: those rows are omitted.")
        return [c for c in configurations(guards) if c.guardrails == "off"]
    return configurations(guards, classifiers)


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


@dataclass
class _Sample:
    guardrails: float
    mask: float
    restore: float
    spans: int

    @property
    def overhead(self) -> float:
        return self.guardrails + self.mask + self.restore


async def measure_once(
    config: Configuration,
    messages: list[dict[str, str]],
    *,
    analyze: AnalyzeFn,
    classify: ClassifyFn,
) -> _Sample:
    """One request's worth of gateway work, in the order the chat route does it."""
    body = {"messages": messages}
    text = gateway.input_text(messages)

    begun = gateway.now()
    if config.classifier:
        await classify(text, config.classifier)
    elif config.guardrails == "heuristics":
        gateway.run_guardrails(text, GuardrailOptions())
    guarded = gateway.now()

    mask = await gateway.mask_request(body, analyze)
    masked = gateway.now()

    echo = {"choices": [{"message": {"content": gateway.input_text(mask.messages)}}]}
    echoed = gateway.now()
    gateway.restore_completion(echo, mask.placeholders)
    restored = gateway.now()
    return _Sample(guarded - begun, masked - guarded, restored - echoed, sum(mask.counts.values()))


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 3)


def _measured(
    target: int, messages: list[dict[str, str]], samples: list[_Sample]
) -> dict[str, Any]:
    chars = sum(len(m["content"]) for m in messages)
    tokens = chars // CHARS_PER_TOKEN
    overheads = [s.overhead for s in samples]
    p50 = percentile(overheads, 50)
    return {
        "target_tokens": target,
        "status": "measured",
        "tokens": tokens,
        "chars": chars,
        "messages": len(messages),
        "repetitions": len(samples),
        "p50_ms": _ms(p50),
        "p95_ms": _ms(percentile(overheads, 95)),
        "ms_per_1k_tokens": _ms(p50 / (tokens / 1000)) if tokens else None,
        "tokens_per_second": round(tokens / p50) if p50 > 0 else None,
        "spans": samples[-1].spans,
        "phases_ms": {
            "guardrails": _ms(percentile([s.guardrails for s in samples], 50)),
            "mask": _ms(percentile([s.mask for s in samples], 50)),
            "restore": _ms(percentile([s.restore for s in samples], 50)),
        },
    }


def _skipped(target: int, reason: str, status: str = "not_measured") -> dict[str, Any]:
    return {"target_tokens": target, "status": status, "reason": reason}


@dataclass
class _Run:
    params: BenchmarkParams
    configs: list[Configuration]
    notes: list[str]
    rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    done: int = 0
    budget_exhausted: bool = False
    cancelled: bool = False

    @property
    def total(self) -> int:
        return len(self.configs) * len(self.params.sizes)

    def progress(self, current: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"done": self.done, "total": self.total, "current": current}


def _fit(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    measured = [r for r in rows if r["status"] == "measured"]
    if not measured:
        return None
    return {
        "p50": linear_fit([(r["tokens"] / 1000, r["p50_ms"]) for r in measured]),
        "p95": linear_fit([(r["tokens"] / 1000, r["p95_ms"]) for r in measured]),
        "points": len(measured),
        "max_tokens": max(r["tokens"] for r in measured),
    }


def _result(run: _Run, duration: float) -> dict[str, Any]:
    return {
        "token_estimate": f"characters / {CHARS_PER_TOKEN}",
        "measures": "guardrails + detection and masking + restore; no provider call",
        "duration_seconds": round(duration, 3),
        "budget_exhausted": run.budget_exhausted,
        "cancelled": run.cancelled,
        "cpu_count": os.cpu_count(),
        "notes": run.notes,
        "sizes": list(run.params.sizes),
        "configurations": [
            {**c.view(), "fit": _fit(run.rows.get(c.id, [])), "results": run.rows.get(c.id, [])}
            for c in run.configs
        ],
    }


async def run_benchmark(
    params: BenchmarkParams,
    *,
    configs: list[Configuration] | None = None,
    analyzer_factory: AnalyzerFactory | None = None,
    classify: ClassifyFn | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Measure every configuration at every size, smallest size first so a
    budget stop still leaves each configuration with its short contexts.

    Sequential. A size is skipped (``not_measured``) when the time budget is
    spent or the previous size predicts it cannot finish within it.
    """
    started = gateway.now()
    deadline = started + params.budget_seconds
    build = analyzer_factory or gateway.build_analyzer
    sizes = sorted(set(params.sizes))
    notes: list[str] = []
    async with httpx.AsyncClient() as client:
        classify = classify or _classifier(client)
        if configs is None:
            configs = await discover(
                classify, notes, deadline=deadline, should_cancel=should_cancel
            )
        run = _Run(params.model_copy(update={"sizes": sizes}), configs, notes)
        per_token: dict[str, float] = {}
        stopped: dict[str, str] = {}

        def cancelled() -> bool:
            if not run.cancelled and should_cancel is not None and should_cancel():
                run.cancelled = True
            return run.cancelled

        for size in sizes:
            messages: list[dict[str, str]] | None = None
            for config in configs:
                rows = run.rows.setdefault(config.id, [])
                attempts = params.warmup + params.repetitions
                remaining = deadline - gateway.now()
                predicted = per_token.get(config.id, 0.0) * size * attempts
                if cancelled():
                    rows.append(_skipped(size, "cancelled"))
                elif config.id in stopped:
                    rows.append(_skipped(size, stopped[config.id]))
                elif config.max_tokens is not None and size > config.max_tokens:
                    rows.append(
                        _skipped(
                            size, f"above this configuration's {config.max_tokens:,} token limit"
                        )
                    )
                elif remaining <= 0 or predicted > remaining:
                    run.budget_exhausted = True
                    rows.append(_skipped(size, "time budget reached"))
                else:
                    if on_progress is not None:
                        on_progress(run.progress({"configuration": config.id, "tokens": size}))
                    if messages is None:
                        messages = conversation(size, params.seed)
                    analyze = build(config.options())
                    samples: list[_Sample] = []
                    try:
                        for attempt in range(attempts):
                            left = deadline - gateway.now()
                            if cancelled() or (left <= 0 and attempt > 0):
                                run.budget_exhausted = run.budget_exhausted or not run.cancelled
                                break
                            sample = await asyncio.wait_for(
                                measure_once(config, messages, analyze=analyze, classify=classify),
                                timeout=max(left, 0.0) + 5.0,
                            )
                            if attempt >= params.warmup:
                                samples.append(sample)
                            per_token[config.id] = sample.overhead / size
                    except TimeoutError:
                        run.budget_exhausted = True
                        stopped[config.id] = "time budget reached"
                    except Exception as exc:  # noqa: BLE001 - one configuration failing must not end the run
                        logger.warning(
                            "gateway benchmark: %s failed (%s)", config.id, type(exc).__name__
                        )
                        stopped[config.id] = f"failed at {size:,} tokens ({type(exc).__name__})"
                    if samples:
                        rows.append(_measured(size, messages, samples))
                    elif config.id in stopped and "failed" in stopped[config.id]:
                        rows.append(_skipped(size, stopped[config.id], "failed"))
                    else:
                        rows.append(
                            _skipped(size, "cancelled" if run.cancelled else "time budget reached")
                        )
                run.done += 1
                if on_progress is not None:
                    on_progress(run.progress())
    return _result(run, gateway.now() - started)


# ---------------------------------------------------------------------------
# Background job
# ---------------------------------------------------------------------------


class BenchmarkBusyError(RuntimeError):
    """Another benchmark is still running on this server."""


_threads: dict[str, threading.Thread] = {}
_cancel_events: dict[str, threading.Event] = {}


def _execute(
    run_id: str, params: BenchmarkParams, event: threading.Event, **overrides: Any
) -> None:
    checks = 0

    def should_cancel() -> bool:
        nonlocal checks
        checks += 1
        # The stored flag is how a cancel reaches a run owned by another worker.
        if not event.is_set() and checks % 5 == 1 and store.cancel_requested(run_id):
            event.set()
        return event.is_set()

    try:
        result = asyncio.run(
            run_benchmark(
                params,
                on_progress=lambda progress: store.update_run(run_id, progress=progress),
                should_cancel=should_cancel,
                **overrides,
            )
        )
        status = "cancelled" if result["cancelled"] else "completed"
        store.update_run(run_id, status=status, result=result)
    except Exception as exc:  # noqa: BLE001 - recorded on the run
        logger.exception("gateway benchmark %s failed", run_id)
        store.update_run(run_id, status="failed", error=type(exc).__name__)
    finally:
        _threads.pop(run_id, None)
        _cancel_events.pop(run_id, None)


def start(params: BenchmarkParams, *, requested_by: str | None, **overrides: Any) -> dict[str, Any]:
    """Start a run on its own thread (the regex work would block the event
    loop); raises :class:`BenchmarkBusyError` when one is already going."""
    view = store.create_run(params.model_dump(), requested_by=requested_by)
    if view is None:
        raise BenchmarkBusyError("a gateway benchmark is already running")
    event = threading.Event()
    thread = threading.Thread(
        target=_execute,
        args=(view["id"], params, event),
        kwargs=overrides,
        name=f"gateway-benchmark-{view['id'][:8]}",
        daemon=True,
    )
    _cancel_events[view["id"]] = event
    _threads[view["id"]] = thread
    thread.start()
    return view


def cancel(run_id: str) -> dict[str, Any] | None:
    view = store.request_cancel(run_id)
    event = _cancel_events.get(run_id)
    if view is not None and event is not None:
        event.set()
    return view


def wait(run_id: str, timeout: float = 30.0) -> None:
    """Block until the run's thread ends (tests)."""
    thread = _threads.get(run_id)
    if thread is not None:
        thread.join(timeout)
