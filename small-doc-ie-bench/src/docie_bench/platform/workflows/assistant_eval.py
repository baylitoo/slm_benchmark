"""Offline eval of the workflow assistant: 25 requests (EN and FR, new
workflows and edits) with deterministic checks.

Run it against a deployed server, once per model choice, and compare::

    python -m docie_bench.platform.workflows.assistant_eval \\
        --base-url https://inference.example.com --api-key $KEY --model local:lfm3-1-7b
    python -m docie_bench.platform.workflows.assistant_eval \\
        --base-url ... --api-key $KEY --model frontier:anthropic:claude-sonnet-5-5

``--model local`` uses the server's default local model. Each case calls
``POST /v1/workflows/assistant`` (non-stream) ``--repeat`` times. Reported:
first-try validity, final validity (no finding the model could fix),
completeness (no finding at all), check pass rate, mean attempts, mean
deterministic fixes and latency p50/p95. Validity is measured after the plan
compiler's deterministic fixes; ``mean_fixes`` shows how much it helped.
``--out`` writes one JSON line per call.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from docie_bench.platform.workflows.templates import get_template

Kinds = tuple[str, ...]


@dataclass(frozen=True)
class Case:
    id: str
    lang: str
    prompt: str
    # Each entry: at least one step of one of these kinds.
    require: tuple[Kinds, ...] = ()
    # (a, b): some step of a kind in ``a`` runs before (is an ancestor of)
    # some step of a kind in ``b``.
    before: tuple[tuple[Kinds, Kinds], ...] = ()
    # Minimum number of conditional steps (a ``when``, or a branching kind).
    branches: int = 0
    absent: Kinds = ()
    # Template whose workflow is the canvas being edited.
    current: str | None = None


OUT: Kinds = ("http", "deliver")
DECIDE: Kinds = ("agent", "chat", "http", "deliver")

CASES: tuple[Case, ...] = (
    Case("invoice-fields", "en", "Parse an invoice and extract its fields.",
         require=(("parse",), ("extract",)), before=((("parse",), ("extract",)),)),
    Case("contract-risks", "en",
         "Parse a contract, extract the key terms, then summarize the risks with a chat model.",
         require=(("parse",), ("extract",), ("chat",)),
         before=((("extract",), ("chat",)),)),
    Case("mask-then-webhook", "en",
         "Detect personal data in the incoming text, anonymize it, then post the result to a "
         "webhook.",
         require=(("anonymize",), OUT), before=((("anonymize",), OUT),)),
    Case("rag-ingest", "en", "Chunk and embed a PDF so it can be searched.",
         require=(("parse",), ("chunk",), ("embed",)),
         before=((("parse",), ("chunk",)), (("chunk",), ("embed",)))),
    Case("guarded-answer", "en",
         "Check the user's message for prompt injection, then answer it with an LLM.",
         require=(("guardrails",), ("chat",)), before=((("guardrails",), ("chat",)),)),
    Case("invoice-approval", "en",
         "Parse an invoice and extract the amount. If the amount is above 10k, ask for "
         "approval, else send it to the ERP.",
         require=(("extract",), DECIDE), before=((("extract",), DECIDE),), branches=2),
    Case("blind-cv", "en", "Extract skills from a CV after masking the candidate's personal data.",
         require=(("anonymize",), ("extract",)), before=((("anonymize",), ("extract",)),)),
    Case("delivery-to-s3", "en",
         "OCR scanned delivery notes, extract the delivered items and deliver the data to our "
         "S3 connector.",
         require=(("parse",), ("extract",), ("deliver",)),
         before=((("extract",), ("deliver",)),)),
    Case("ticket-escalation", "en",
         "Classify a support ticket's priority; if it is high priority, post it to a webhook.",
         require=(("extract", "chat"), OUT), branches=1),
    Case("agent-email", "en",
         "Run the triage agent on the incoming email text and send its answer through the "
         "email connector.",
         require=(("agent",), ("deliver",)), before=((("agent",), ("deliver",)),)),
    Case("bank-categorize", "en",
         "Parse a bank statement, extract the transactions and categorize them with a chat model.",
         require=(("parse",), ("extract",), ("chat",))),
    Case("meeting-actions", "en", "Turn raw meeting notes into a list of action items.",
         require=(("chat", "extract"),)),
    Case("kyc", "en",
         "Parse an ID document, extract the identity fields and list the personal data it holds.",
         require=(("parse",), ("extract",), ("pii_detect",))),
    Case("guardrail-alert", "en",
         "Run guardrails on the text. If the verdict is flag, notify security through a "
         "webhook; otherwise summarize the text.",
         require=(("guardrails",), OUT, ("chat",)), branches=1),
    Case("po-match", "en",
         "Parse a purchase order and an invoice, extract both and compare them line by line.",
         require=(("parse",), ("extract",), ("chat",))),
    Case("fr-invoice", "fr", "Analyse une facture et extrais ses champs.",
         require=(("parse",), ("extract",)), before=((("parse",), ("extract",)),)),
    Case("fr-approval", "fr",
         "Extrais le montant de la facture. Si le montant dépasse 10 000 €, demande une "
         "approbation, sinon envoie-la à l'ERP.",
         require=(("extract",), DECIDE), branches=2),
    Case("fr-blind-cv", "fr", "Anonymise les CV avant d'en extraire les compétences.",
         require=(("anonymize",), ("extract",)), before=((("anonymize",), ("extract",)),)),
    Case("fr-embed", "fr", "Découpe le document en morceaux et calcule leurs embeddings.",
         require=(("chunk",), ("embed",)), before=((("chunk",), ("embed",)),)),
    Case("fr-guarded", "fr",
         "Vérifie que le message ne contient pas d'injection de prompt, puis réponds avec un "
         "modèle de chat.",
         require=(("guardrails",), ("chat",)), before=((("guardrails",), ("chat",)),)),
    Case("fr-pii-report", "fr",
         "Détecte les données personnelles dans un courriel et envoie le rapport par webhook.",
         require=(("pii_detect",), OUT), before=((("pii_detect",), OUT),)),
    Case("fr-claim-fraud", "fr",
         "Extrais les données d'une déclaration de sinistre et, si le montant est supérieur à "
         "5000, envoie-la au service fraude.",
         require=(("extract",), ("http", "deliver", "agent")), branches=1),
    Case("edit-mask", "en", "Add a PII masking step before the check.",
         require=(("anonymize",), ("extract",), ("chat",)),
         before=((("anonymize",), ("chat",)),), current="invoice-intake"),
    Case("edit-deliver", "fr",
         "Ajoute à la fin une étape qui livre le brouillon via un connecteur.",
         require=(("guardrails",), ("deliver",)), before=((("chat",), ("deliver",)),),
         current="ticket-triage"),
    Case("edit-remove", "en", "Remove the risk summary step.",
         require=(("parse",), ("extract",)), absent=("chat",), current="contract-review"),
)

BRANCH_KINDS = frozenset({"condition"})


def _needs(steps: list[dict[str, Any]]) -> dict[str, list[str]]:
    needs: dict[str, list[str]] = {}
    previous = None
    for step in steps:
        explicit = step.get("needs")
        implicit: list[str] = [previous] if previous else []
        needs[step["id"]] = list(explicit) if explicit is not None else implicit
        previous = step["id"]
    return needs


def _ancestors(needs: dict[str, list[str]], sid: str) -> set[str]:
    seen: set[str] = set()
    stack = list(needs.get(sid, []))
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            stack.extend(needs.get(node, []))
    return seen


def check(case: Case, spec: dict[str, Any] | None) -> list[str]:
    """The case's failed checks (empty = all passed)."""
    if not spec or not spec.get("steps"):
        return ["no spec"]
    steps = spec["steps"]
    kinds = [s["kind"] for s in steps]
    failures = [f"missing {'|'.join(alts)}" for alts in case.require if not set(alts) & set(kinds)]
    failures += [f"unexpected {k}" for k in case.absent if k in kinds]
    needs = _needs(steps)
    for first, then in case.before:
        ok = any(
            a["kind"] in first and a["id"] in _ancestors(needs, b["id"])
            for b in steps if b["kind"] in then
            for a in steps
        )
        if not ok:
            failures.append(f"{'|'.join(first)} not before {'|'.join(then)}")
    # Branches are parallel: a conditional step behind another one would only
    # run when both conditions hold.
    gated = {s["id"] for s in steps if s.get("when") or s["kind"] in BRANCH_KINDS}
    conditional = sum(1 for sid in gated if not _ancestors(needs, sid) & gated)
    if conditional < case.branches:
        failures.append(f"{conditional} conditional steps, expected {case.branches}")
    return failures


def request_for(case: Case, model: dict[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {
        "messages": [{"role": "user", "content": case.prompt}],
        "model": model,
        "stream": False,
    }
    if case.current:
        template = get_template(case.current)
        assert template is not None, case.current
        body["current_spec"] = template.workflow.model_dump(mode="json", exclude_none=True)
    return body


def score(case: Case, result: dict[str, Any]) -> dict[str, Any]:
    usage = result.get("usage") or {}
    spec = (result.get("spec") or {}).get("spec")
    failures = check(case, spec)
    return {
        "case": case.id,
        "lang": case.lang,
        "valid_first_try": bool(usage.get("valid_first_try")),
        "final_valid": bool(usage.get("final_valid")),
        "complete": bool(usage.get("complete")),
        "checks_passed": not failures,
        "failures": failures,
        "attempts": usage.get("attempts", 0),
        "fixes": usage.get("fixes", 0),
        "latency_ms": usage.get("latency_ms", 0),
        "model": usage.get("model"),
        "error": (result.get("error") or {}).get("message"),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"calls": 0}
    latencies = sorted(r["latency_ms"] for r in rows)

    def rate(key: str) -> float:
        return round(sum(1 for r in rows if r[key]) / len(rows), 3)

    return {
        "calls": len(rows),
        "model": rows[0].get("model"),
        "valid_first_try": rate("valid_first_try"),
        "final_valid": rate("final_valid"),
        "complete": rate("complete"),
        "checks_passed": rate("checks_passed"),
        "mean_attempts": round(statistics.mean(r["attempts"] for r in rows), 2),
        "mean_fixes": round(statistics.mean(r["fixes"] for r in rows), 2),
        "latency_p50_ms": latencies[len(latencies) // 2],
        "latency_p95_ms": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))],
    }


Call = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


async def run_cases(
    call: Call, model: dict[str, Any], repeat: int = 1, cases: tuple[Case, ...] = CASES
) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        for _ in range(repeat):
            rows.append(score(case, await call(request_for(case, model))))
    return rows


def parse_model(text: str) -> dict[str, Any]:
    """``local``, ``local:<deployment>``, ``frontier:<upstream>[:<model>]``."""
    source, _, rest = text.partition(":")
    if source == "local":
        return {"source": "local", "deployment": rest or None}
    if source == "frontier" and rest:
        upstream, _, model = rest.partition(":")
        return {"source": "frontier", "upstream": upstream, "model": model or None}
    raise argparse.ArgumentTypeError("use local[:deployment] or frontier:upstream[:model]")


def main(argv: list[str] | None = None) -> int:
    import asyncio

    import httpx

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", type=parse_model, default=parse_model("local"))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--case", action="append", help="run only these case ids")
    parser.add_argument("--out", default=None, help="JSONL file, one line per call")
    args = parser.parse_args(argv)
    cases = tuple(c for c in CASES if not args.case or c.id in args.case)
    headers = {"X-API-Key": args.api_key} if args.api_key else {}

    async def go() -> list[dict[str, Any]]:
        async with httpx.AsyncClient(
            base_url=args.base_url, headers=headers, timeout=900
        ) as client:

            async def call(body: dict[str, Any]) -> dict[str, Any]:
                started = time.perf_counter()
                response = await client.post("/v1/workflows/assistant", json=body)
                if response.status_code >= 400:
                    detail = response.json().get("detail", {})
                    message = detail.get("message") if isinstance(detail, dict) else str(detail)
                    return {"error": {"message": message},
                            "usage": {"latency_ms": int((time.perf_counter() - started) * 1000)}}
                result: dict[str, Any] = response.json()
                return result

            return await run_cases(call, args.model, args.repeat, cases)

    rows = asyncio.run(go())
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    for row in rows:
        mark = "ok  " if row["checks_passed"] and row["final_valid"] else "FAIL"
        print(f"{mark} {row['case']:<20} attempts={row['attempts']} "
              f"{row['latency_ms']}ms {'; '.join(row['failures']) or ''} {row['error'] or ''}")
    print(json.dumps(summarize(rows), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
