"""Price the usage ledger at frontier rates and compare with the self-hosted cost.

Rows without recorded token counts (streamed chat, some upstreams) are priced
with the mean measured tokens of the same deployment+surface (else the
surface-wide mean) and counted as ``estimated_requests``; with no measured
mean at all they are counted as unpriced. The self-hosted cost (server-month x nodes, prorated
to the window) is spread across groups by request share.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
from dataclasses import dataclass, field
from typing import Any, Literal

from sqlalchemy import select

from docie_bench.platform.inference.pricing import FrontierPrice, PriceBook
from docie_bench.storage.db import session_scope
from docie_bench.studio.models import UsageRecord, utcnow

GroupBy = Literal["model", "key", "day", "surface"]
GROUP_BYS: tuple[str, ...] = ("model", "key", "day", "surface")
HOURS_PER_MONTH = 730.0
UNATTRIBUTED = "unattributed"

# Surfaces whose frontier equivalent bills no output tokens.
_INPUT_ONLY = {"embed", "rerank"}


@dataclass(frozen=True)
class UsageRow:
    deployment: str
    surface: str
    api_key_id: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    created_at: dt.datetime | None


@dataclass
class _Group:
    key: str
    label: str
    requests: int = 0
    priced_requests: int = 0
    estimated_requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    frontier_usd: float = 0.0
    references: set[str] = field(default_factory=set)


def price_for(book: PriceBook, deployment: str, surface: str) -> FrontierPrice | None:
    by_id = {p.id: p for p in book.prices}
    ref = book.deployment_map.get(deployment) or book.surface_map.get(surface)
    return by_id.get(ref) if ref else None


Means = dict[tuple[str, ...], tuple[float | None, float | None]]


def _means(rows: list[UsageRow]) -> Means:
    """Mean measured prompt/completion tokens per (deployment, surface) and per (surface,)."""
    sums: dict[tuple[str, ...], list[int]] = {}
    for row in rows:
        for key in ((row.deployment, row.surface), (row.surface,)):
            acc = sums.setdefault(key, [0, 0, 0, 0])
            if row.prompt_tokens is not None:
                acc[0] += row.prompt_tokens
                acc[1] += 1
            if row.completion_tokens is not None:
                acc[2] += row.completion_tokens
                acc[3] += 1
    return {
        key: (acc[0] / acc[1] if acc[1] else None, acc[2] / acc[3] if acc[3] else None)
        for key, acc in sums.items()
    }


def _tokens(row: UsageRow, means: Means) -> tuple[int, int, bool] | None:
    """(prompt, completion, estimated); None when a missing count has no measured mean."""
    local = means.get((row.deployment, row.surface), (None, None))
    wide = means.get((row.surface,), (None, None))
    estimated = False
    prompt = row.prompt_tokens
    if prompt is None:
        mean = local[0] if local[0] is not None else wide[0]
        if mean is None:
            return None
        prompt, estimated = round(mean), True
    completion = row.completion_tokens
    if completion is None:
        if row.surface in _INPUT_ONLY:
            completion = 0
        else:
            mean = local[1] if local[1] is not None else wide[1]
            if mean is None:
                return None
            completion, estimated = round(mean), True
    return prompt, completion, estimated


def _group_key(row: UsageRow, group_by: str, key_labels: dict[str, str]) -> tuple[str, str]:
    if group_by == "model":
        return row.deployment, row.deployment
    if group_by == "surface":
        return row.surface, row.surface
    if group_by == "key":
        if row.api_key_id is None:
            return UNATTRIBUTED, UNATTRIBUTED
        return row.api_key_id, key_labels.get(row.api_key_id, row.api_key_id)
    stamp = row.created_at or utcnow()
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=dt.UTC)
    day = stamp.astimezone(dt.UTC).date().isoformat()
    return day, day


def compute_savings(
    rows: list[UsageRow],
    book: PriceBook,
    *,
    window_hours: int,
    group_by: str = "model",
    key_labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Pure: successful usage rows + price book -> totals and per-group savings."""
    labels = key_labels or {}
    means = _means(rows)
    groups: dict[str, _Group] = {}
    for row in rows:
        gkey, glabel = _group_key(row, group_by, labels)
        group = groups.setdefault(gkey, _Group(key=gkey, label=glabel))
        group.requests += 1
        price = price_for(book, row.deployment, row.surface)
        if price is None:
            continue
        if price.unit == "requests":
            group.references.add(price.label)
            group.priced_requests += 1
            group.frontier_usd += price.input_usd / 1000.0
            continue
        tokens = _tokens(row, means)
        if tokens is None:
            continue
        prompt, completion, estimated = tokens
        group.references.add(price.label)
        group.priced_requests += 1
        if estimated:
            group.estimated_requests += 1
        group.prompt_tokens += prompt
        group.completion_tokens += completion
        group.frontier_usd += (prompt * price.input_usd + completion * price.output_usd) / 1e6

    rate = book.usd_per_unit
    hosted = book.self_hosted
    self_hosted_total = hosted.server_month * hosted.nodes * window_hours / HOURS_PER_MONTH
    total_requests = sum(g.requests for g in groups.values())
    out_groups: list[dict[str, Any]] = []
    for group in groups.values():
        frontier = group.frontier_usd / rate
        share = group.requests / total_requests if total_requests else 0.0
        self_hosted = self_hosted_total * share
        out_groups.append(
            {
                "key": group.key,
                "label": group.label,
                "requests": group.requests,
                "priced_requests": group.priced_requests,
                "estimated_requests": group.estimated_requests,
                "unpriced_requests": group.requests - group.priced_requests,
                "prompt_tokens": group.prompt_tokens,
                "completion_tokens": group.completion_tokens,
                "references": sorted(group.references),
                "frontier_cost": round(frontier, 6),
                "self_hosted_cost": round(self_hosted, 6),
                "savings": round(frontier - self_hosted, 6),
            }
        )
    if group_by == "day":
        out_groups.sort(key=lambda g: g["key"])
    else:
        out_groups.sort(key=lambda g: (-g["frontier_cost"], g["key"]))

    frontier_total = sum(g.frontier_usd for g in groups.values()) / rate
    savings_total = frontier_total - self_hosted_total
    per_month = HOURS_PER_MONTH / window_hours if window_hours else 0.0
    return {
        "currency": book.currency,
        "window_hours": window_hours,
        "group_by": group_by,
        "self_hosted_configured": book.self_hosted.server_month > 0,
        "totals": {
            "requests": total_requests,
            "priced_requests": sum(g.priced_requests for g in groups.values()),
            "estimated_requests": sum(g.estimated_requests for g in groups.values()),
            "unpriced_requests": sum(g.requests - g.priced_requests for g in groups.values()),
            "prompt_tokens": sum(g.prompt_tokens for g in groups.values()),
            "completion_tokens": sum(g.completion_tokens for g in groups.values()),
            "frontier_cost": round(frontier_total, 6),
            "self_hosted_cost": round(self_hosted_total, 6),
            "savings": round(savings_total, 6),
            "monthly_savings": round(savings_total * per_month, 2),
            "annual_savings": round(savings_total * per_month * 12, 2),
        },
        "groups": out_groups,
    }


def load_usage_rows(*, tenant_id: str, window_hours: int) -> list[UsageRow]:
    """Successful ledger rows for one tenant over the window; [] without a database."""
    since = utcnow() - dt.timedelta(hours=window_hours)
    with session_scope() as session:
        if session is None:
            return []
        result = session.execute(
            select(
                UsageRecord.deployment,
                UsageRecord.surface,
                UsageRecord.api_key_id,
                UsageRecord.prompt_tokens,
                UsageRecord.completion_tokens,
                UsageRecord.created_at,
            )
            .where(UsageRecord.tenant_id == tenant_id)
            .where(UsageRecord.status == "ok")
            .where(UsageRecord.created_at >= since)
        ).all()
        return [UsageRow(*row) for row in result]


CSV_COLUMNS = (
    "key",
    "label",
    "requests",
    "priced_requests",
    "estimated_requests",
    "unpriced_requests",
    "prompt_tokens",
    "completion_tokens",
    "references",
    "frontier_cost",
    "self_hosted_cost",
    "savings",
)


def savings_csv(report: dict[str, Any]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([*CSV_COLUMNS, "currency"])
    for group in report["groups"]:
        writer.writerow(
            [
                *(
                    ";".join(group[col]) if col == "references" else group[col]
                    for col in CSV_COLUMNS
                ),
                report["currency"],
            ]
        )
    totals = report["totals"]
    writer.writerow(
        [
            "TOTAL",
            "",
            totals["requests"],
            totals["priced_requests"],
            totals["estimated_requests"],
            totals["unpriced_requests"],
            totals["prompt_tokens"],
            totals["completion_tokens"],
            "",
            totals["frontier_cost"],
            totals["self_hosted_cost"],
            totals["savings"],
            report["currency"],
        ]
    )
    return buffer.getvalue()
