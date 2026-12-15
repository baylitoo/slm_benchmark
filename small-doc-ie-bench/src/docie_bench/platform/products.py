"""The product manifest served at ``GET /v1/platform/products``."""

from __future__ import annotations

from pydantic import BaseModel


class ProductView(BaseModel):
    id: str
    name: str
    tagline: str
    api_prefix: str


PRODUCTS: list[ProductView] = [
    ProductView(
        id="inference",
        name="Inference",
        tagline="Serve, route and benchmark small models on your own servers.",
        api_prefix="/v1",
    ),
    ProductView(
        id="documents",
        name="Document Intelligence",
        tagline="Parse, chunk, embed and extract from any document.",
        api_prefix="/v1/documents",
    ),
    ProductView(
        id="security",
        name="AI Security",
        tagline="Detect and anonymize personal data, guard every prompt.",
        api_prefix="/v1/security",
    ),
    ProductView(
        id="workflows",
        name="Workflows",
        tagline="Chain document and model steps, schedule them, watch every run.",
        api_prefix="/v1/workflows",
    ),
]
