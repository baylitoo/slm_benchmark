"""Ready-made workflows by use case (invoices, KYC, contracts, CVs, tickets...)."""

from docie_bench.platform.workflows.templates.catalog import TEMPLATES, get_template
from docie_bench.platform.workflows.templates.install import (
    InstallError,
    InstallResult,
    install_template,
)
from docie_bench.platform.workflows.templates.models import TemplateSummary, WorkflowTemplate

__all__ = [
    "TEMPLATES",
    "InstallError",
    "InstallResult",
    "TemplateSummary",
    "WorkflowTemplate",
    "get_template",
    "install_template",
]
