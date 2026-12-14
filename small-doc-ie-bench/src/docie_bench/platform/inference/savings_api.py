"""GET /v1/inference/savings: self-hosted usage priced at frontier API rates."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel

from docie_bench.platform.inference.pricing import (
    PriceBook,
    PriceBookUnavailableError,
    load_price_book,
    reset_price_book,
    save_price_book,
)
from docie_bench.platform.inference.savings import (
    GROUP_BYS,
    compute_savings,
    load_usage_rows,
    savings_csv,
)
from docie_bench.security import TenantDependency
from docie_bench.studio.usage_store import WINDOW_HOURS

router = APIRouter(prefix="/v1/inference", tags=["Inference"])


class PriceBookView(BaseModel):
    persisted: bool
    book: PriceBook


def _report(tenant_id: str, window: str, group_by: str) -> dict[str, Any]:
    hours = WINDOW_HOURS.get(window)
    if hours is None:
        allowed = ", ".join(WINDOW_HOURS)
        raise HTTPException(400, f"window must be one of {allowed} (got {window!r})")
    if group_by not in GROUP_BYS:
        allowed = ", ".join(GROUP_BYS)
        raise HTTPException(400, f"group_by must be one of {allowed} (got {group_by!r})")
    book, _ = load_price_book(tenant_id)
    key_labels: dict[str, str] = {}
    if group_by == "key":
        from docie_bench.studio.api_key_store import list_keys

        key_labels = {k["id"]: k["label"] or k["prefix"] for k in list_keys(tenant_id=tenant_id)}
    rows = load_usage_rows(tenant_id=tenant_id, window_hours=hours)
    report = compute_savings(
        rows, book, window_hours=hours, group_by=group_by, key_labels=key_labels
    )
    report["window"] = window
    return report


@router.get("/savings")
def get_savings(
    tenant: TenantDependency,
    window: str = Query(default="30d"),
    group_by: str = Query(default="model"),
) -> dict[str, Any]:
    """This tenant's successful requests priced at the price book's frontier rates,
    minus the prorated self-hosted cost, grouped by model, key, day or surface."""
    return _report(tenant.tenant_id, window, group_by)


@router.get("/savings/report.csv")
def get_savings_csv(
    tenant: TenantDependency,
    window: str = Query(default="30d"),
    group_by: str = Query(default="model"),
) -> Response:
    report = _report(tenant.tenant_id, window, group_by)
    filename = f"savings-{window}-by-{group_by}.csv"
    return Response(
        content=savings_csv(report),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/pricing", response_model=PriceBookView)
def get_pricing(tenant: TenantDependency) -> PriceBookView:
    book, persisted = load_price_book(tenant.tenant_id)
    return PriceBookView(persisted=persisted, book=book)


@router.put("/pricing", response_model=PriceBookView)
def put_pricing(book: PriceBook, tenant: TenantDependency) -> PriceBookView:
    try:
        saved = save_price_book(tenant.tenant_id, book)
    except PriceBookUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    return PriceBookView(persisted=True, book=saved)


@router.delete("/pricing", response_model=PriceBookView)
def delete_pricing(tenant: TenantDependency) -> PriceBookView:
    """Drop the tenant's edits and return the reference defaults."""
    return PriceBookView(persisted=False, book=reset_price_book(tenant.tenant_id))
