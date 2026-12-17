from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Hermetic-test escape hatch: the suite sets this in tests/conftest.py before any
# docie_bench import so a developer's local .env can never change test behavior.
_ENV_FILE = None if os.environ.get("DOCIE_IGNORE_ENV_FILE") == "1" else ".env"


_SIZE_SUFFIXES = {"k": 1024, "m": 1024**2, "g": 1024**3, "t": 1024**4}


def _parse_size_bytes(value: str) -> int:
    """A byte count or a ``k``/``m``/``g``/``t``-suffixed size; 0 if unusable.

    Mirrors how an operator already writes ``mem_limit: 8g`` in the compose
    file, so the soft budget beside it does not need different units.
    """
    text = str(value or "").strip().lower().removesuffix("ib").removesuffix("b")
    if not text:
        return 0
    multiplier = 1
    if text[-1] in _SIZE_SUFFIXES:
        multiplier = _SIZE_SUFFIXES[text[-1]]
        text = text[:-1].strip()
    try:
        parsed = float(text)
    except ValueError:
        return 0
    return int(parsed * multiplier) if parsed > 0 else 0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=_ENV_FILE, extra="ignore", case_sensitive=False)

    app_env: str = "local"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"  # noqa: S104 - container service bind default
    api_port: int = 8080
    max_request_body_mb: int = Field(default=26, ge=1, le=1_025)
    max_upload_mb: int = Field(default=25, ge=1, le=1_024)
    max_text_chars: int = Field(default=1_000_000, ge=1, le=100_000_000)
    max_ocr_blocks: int = Field(default=1_000, ge=1, le=100_000)
    max_ocr_block_chars: int = Field(default=20_000, ge=1, le=10_000_000)
    max_metadata_entries: int = Field(default=50, ge=0, le=10_000)
    raw_document_storage: Literal["disabled", "enabled"] = "disabled"
    allowed_upload_mime_types: str = (
        "application/pdf,text/plain,image/png,image/jpeg,image/tiff"
    )

    # Fail closed by default (B3). Local dev sets AUTH_REQUIRED=false in .env;
    # any networked deployment must populate API_KEYS and leave this on.
    auth_required: bool = True
    # Role-based permissions (#724). ``shadow`` keeps every existing gate's
    # verdict and logs where the role model would decide differently; ``off``
    # skips it. ``enforce`` is not offered until role bindings exist: without
    # them no signed-in user could hold the fleet operator role.
    rbac_mode: Literal["off", "shadow"] = "shadow"
    api_keys: SecretStr = Field(default=SecretStr(""))
    # Encrypts the secret of every Studio-ISSUED key at rest (studio.
    # key_crypto), so an operator can recover one after its one-time reveal.
    # Unset means Studio-issued keys cannot be created or revealed at all --
    # a deliberate hard failure rather than a silent downgrade to storing
    # credentials in cleartext. API_KEYS above is unaffected and keeps working
    # without this. Must live in the environment only: a database dump plus
    # this value exposes live keys.
    api_key_encryption_key: SecretStr = Field(default=SecretStr(""))
    # Signs the short-lived Studio session tokens handed out when a user has
    # proved a company sign-in (studio_session.py). Unset => the exchange is
    # off and the Studio keeps asking for an operator API key, which is the
    # pre-existing behaviour. Any high-entropy string; rotating it invalidates
    # live Studio sessions (users sign in again) and nothing else.
    studio_session_secret: SecretStr = Field(default=SecretStr(""))
    # Server-side base of the company auth API -- the same value the browser
    # gets as NEXT_PUBLIC_AUTH_BASE_URL, e.g.
    # https://newapp.cynov.com/Facturation-api/rest/v2. Needed because the
    # exchange verifies a company session by calling that server's own
    # /auth/refresh; the browser's copy is build-time and never reaches Python.
    company_auth_base_url: str = ""
    # GET/HEAD traffic has its own budget because the authenticated Studio
    # continuously polls several control-plane views. Counting those reads
    # against inference/mutations makes the default 60/min quota self-deny
    # during ordinary use (Deployments alone can issue ~45 reads/minute).
    rate_limit_requests: int = Field(default=60, ge=0)
    tenant_read_rate_limit_requests: int = Field(default=600, ge=0)
    rate_limit_window_seconds: int = Field(default=60, ge=1)
    tenant_max_concurrent_requests: int = Field(default=4, ge=0)
    # Limits for UNAUTHENTICATED callers (auth_required=false), bucketed per
    # client IP. Deliberately generous — the Studio UI is chatty (auto-refresh,
    # realtime tokens, polling) — but never zero: turning auth off must not also
    # turn off request bounding. 0 disables the respective check.
    anonymous_rate_limit_requests: int = Field(default=600, ge=0)
    anonymous_max_concurrent_requests: int = Field(default=16, ge=0)
    # #448: a WRONG/missing API key used to short-circuit straight to a 401,
    # before the tenant rate limiter (below it) was ever reached -- unlimited
    # concurrent guesses at full network throughput. Bucketed per client IP,
    # over the same rate_limit_window_seconds. 0 disables the check.
    auth_failure_rate_limit_requests: int = Field(default=20, ge=0)
    enable_benchmark_api: bool = False

    redacted_response_fields: str = ""
    redacted_audit_fields: str = ""
    log_document_content: bool = False
    # INFO-level trace of every model call: the exact messages sent, template
    # kwargs, budget, then content / reasoning / usage / timings back. Carries
    # document text; debugging only.
    llm_trace: bool = False

    database_url: str | None = None
    review_claim_lease_seconds: int = Field(default=900, ge=30, le=86400)
    review_confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    review_evidence_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    # Whether a review task's OCR blocks (text + bounding box + page, no raster
    # pixels) are persisted alongside it for the Evidence panel. "disabled"
    # keeps today's behavior (no evidence, never persisted); "ocr_text" writes
    # the blocks that were already grounded against the prediction. Page
    # images are deliberately not an option here -- the OCR pipeline never
    # rasterizes pages today, and adding that is a separate, larger change.
    review_evidence_retention: Literal["disabled", "ocr_text"] = "ocr_text"
    annotation_export_dir: Path = Path("annotations")

    default_schema_name: str = "invoice"
    # Repair UTF-8 mojibake in model output ("universitÃ©" -> "université"): small
    # OCR/vision models emit double-encoded UTF-8 on accented (esp. French) text.
    # ftfy's encoding-only fix, applied to completion + extraction content. Set
    # False for a byte-faithful proxy (the transport itself is already clean).
    fix_mojibake: bool = True
    # Studio-friendly default: strongest structured style declared, with the
    # serving negotiation ladder auto-downgrading per runtime so the Playground
    # returns valid JSON out-of-box even on small models.
    default_model_profile: str = "studio_default"
    default_ocr_backend: str = "pdf_text"
    # Validity gate: fail a benchmark run loudly when a profile's valid_rate is
    # below this threshold instead of silently scoring zeros. 0.0 disables it.
    valid_rate_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    # Constrained-decode downgrade view: flag (report-only) a profile whose
    # constrained_rate — the fraction of rows decoded with the requested strong
    # style rather than silently downgraded — is below this threshold. 0.0
    # disables it; unlike valid_rate_threshold it never fails a run.
    constrained_rate_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    ocr_cache_dir: Path = Path(".cache/ocr")
    ocr_cache_max_mb: int = Field(default=2048, ge=0)
    ocr_cache_enabled: bool = True
    # PDF/image ingestion via liteparse (PDFium spatial text + pluggable OCR).
    ocr_dpi: int = Field(default=150, ge=72, le=600)
    # Which deployment the `xiaomi` OCR backend transcribes through. A name,
    # not a URL: it goes through the placement resolver, so on a fleet the
    # request lands on whichever node holds a live replica.
    ocr_xiaomi_model: str = Field(
        default="xiaomi-ocr-0",
        validation_alias=AliasChoices("DOCIE_OCR_XIAOMI_MODEL", "ocr_xiaomi_model"),
    )
    ocr_minicpm_model: str = Field(
        default="minicpm-ocr-1.0",
        validation_alias=AliasChoices("DOCIE_OCR_MINICPM_MODEL", "ocr_minicpm_model"),
    )
    # Which of MiniCPM-OCR's five documented recognition tasks the backend
    # asks for: text | table | formula | seal | chart. One deployment answers
    # all of them, so this is the prompt rather than a different model.
    ocr_minicpm_mode: str = Field(
        default="text",
        validation_alias=AliasChoices("DOCIE_OCR_MINICPM_MODE", "ocr_minicpm_mode"),
    )
    # Optional VLM-backed OCR server implementing the liteparse OCR API spec. When
    # set, the pdf_text backend routes text-poor/scanned pages through it instead
    # of the built-in Tesseract. Relevant only for text-only extraction models that
    # cannot read the page image themselves; vision-capable profiles receive page
    # images directly and never hit this path.
    ocr_server_url: str | None = None
    ocr_language: str | None = None
    runs_dir: Path = Path("runs")

    # MCP tool sources for served chat models (docie_bench.mcp_tools): the
    # operator-owned registry of reachable MCP servers. Callers of
    # /v1/chat/completions pick servers from this file BY NAME via the
    # request's "mcp_servers" field — a request can never supply its own URL
    # or command line. A missing file simply means "no servers registered".
    mcp_servers_config: Path = Path("configs/mcp-servers.json")
    # Upper bound on model<->tool rounds per chat request: a model stuck
    # re-calling tools forever must terminate deterministically (502) instead
    # of burning upstream tokens unbounded.
    mcp_max_tool_iterations: int = Field(default=8, ge=1, le=64)
    # Per-response read timeout for MCP client sessions (list_tools/call_tool).
    mcp_tool_timeout_seconds: float = Field(default=30.0, gt=0.0, le=600.0)
    # Fraction of the resolved deployment's context_length at which
    # run_tool_loop's on_context_budget warning fires (#344) -- a long
    # agentic exchange otherwise runs several real rounds before a LATER
    # round's cumulative usage exceeds the deployment's context window and
    # llama-server 400s, losing the whole in-progress exchange with no prior
    # warning. Fires once per exchange, the first round cumulative usage
    # crosses this fraction; never truncates or summarizes.
    mcp_context_budget_warn_fraction: float = Field(default=0.8, gt=0.0, le=1.0)
    # Human-in-the-loop pause/resume (#383): how long run_tool_loop waits for
    # an answer -- to the synthetic ask_user tool, or a user-initiated pause --
    # before giving up. A paused exchange with a closed tab or an abandoned
    # session must not hold its in-memory registry entry (or the request)
    # open forever; on timeout the exchange fails cleanly with an "error" SSE
    # event instead of hanging. Same plain mcp_* naming as the other MCP
    # knobs above (mcp_tool_timeout_seconds, mcp_max_tool_iterations) --
    # neither carries a DOCIE_-prefixed alias, that convention is reserved
    # for the serving_* knobs below.
    mcp_ask_user_timeout_seconds: float = Field(default=300.0, gt=0.0, le=3600.0)

    # Session-scoped document uploads (#296): a Playground attachment is written
    # here under a server-issued session id, isolated per conversation -- docs-search
    # is pointed at THIS directory for that request instead of the shared operator
    # corpus, so it can search a file the model wasn't otherwise given no way to
    # discover. Size/MIME caps reuse max_upload_mb/allowed_upload_mime_types (the
    # existing generic upload limits); max_files and max_age bound disk usage
    # across many uploads within one session and across abandoned sessions.
    mcp_session_documents_root: Path = Path("data/session-docs")
    mcp_session_documents_max_files: int = Field(default=20, ge=1, le=500)
    mcp_session_documents_max_age_hours: int = Field(default=24, ge=1, le=720)

    # Upload-time rolling summarization (#430): fires when a session document
    # is saved, so docs-search's list_files can pair a filename with a quick
    # description instead of the model (or the Playground's attachment
    # thumbnail) needing to open the file cold. Defaults to the 350M profile
    # (cheap enough to fire on every upload; doc_summarization's own
    # load-on-demand seam brings it up on the first request if it isn't
    # already live) -- set to "" to disable, or to a different store:/
    # models.yaml profile (e.g. a bigger deployed model) to use that instead.
    # Sized in pages, not characters, so the loop reads with the same
    # page-anchored unit the rest of docs-search already uses.
    doc_summary_model: str | None = "store:lfm2.5-350m"
    doc_summary_chunk_pages: int = Field(default=4, ge=1, le=20)
    # A more extensive running summary (~2000 chars, ~500 tokens) than a
    # one-line description -- enough room to actually cover an invoice's line
    # items or a contract's clauses across chunks, not just name the document.
    doc_summary_max_chars: int = Field(default=2000, ge=100, le=4000)

    # Durable, addressable artifact store for Studio benchmark runs. Must resolve
    # to the SAME location on every replica that reads it (a shared volume or an
    # S3/MinIO mount) — the worker writes here and the api/web replicas read back
    # by artifact id, never by a worker-local path. Metrics summaries live in
    # Postgres (small); report.html / predictions.jsonl live only in this store.
    artifact_store_dir: Path = Path("artifacts")
    # Retention/GC for the Studio run index (see docie_bench.studio.store.RunStore.gc
    # and docs/operations/studio.md). Age wins first, then a hard cap on run count.
    studio_run_retention_days: int = Field(default=30, ge=1, le=3650)
    studio_run_retention_max: int = Field(default=500, ge=1, le=1_000_000)
    # Grace window for the orphan-blob mark-and-sweep: a blob physically present
    # in the store but referenced by no artifact row is only reclaimed once it is
    # older than this, so a blob an in-flight job just ``put()`` (before its run
    # ``complete()``-commits the artifact row) is never swept out from under it.
    studio_orphan_grace_hours: int = Field(default=24, ge=0, le=8760)

    # Cross-container serving reachability (PR-1). A deployed runtime's process
    # binds ``serving_bind_host`` (all interfaces inside its container) while the
    # DeploymentRecord advertises ``serving_advertise_host`` — a name every replica
    # resolves to the node that runs the runtime. The two are split so the recorded
    # endpoint (read by the api/other replicas via profile_resolver) is
    # cross-container reachable instead of a worker-local loopback. Local CLI keeps
    # 127.0.0.1 (same host); Docker sets DOCIE_SERVING_ADVERTISE_HOST to the deploy
    # service name (see docker-compose.yml). DOCIE_-prefixed aliases mirror
    # DOCIE_SERVING_HOME so all serving knobs share one namespace.
    #
    # Both default to the SAFE local value 127.0.0.1 (loopback). `docie up` /
    # `docie serve` run same-host, so a loopback bind never exposes the unauth
    # runtime on the LAN. The Docker path deliberately opts INTO an all-interfaces
    # bind by setting DOCIE_SERVING_BIND_HOST=0.0.0.0 in compose (paired with the
    # advertise service name) so sibling containers can reach it over the compose
    # network — see docker-compose.yml / .env.example.
    serving_advertise_host: str = Field(
        default="127.0.0.1",
        validation_alias=AliasChoices("DOCIE_SERVING_ADVERTISE_HOST", "serving_advertise_host"),
    )
    serving_bind_host: str = Field(
        default="127.0.0.1",
        validation_alias=AliasChoices("DOCIE_SERVING_BIND_HOST", "serving_bind_host"),
    )

    # Per-deploy port allocation window. When a deploy supplies no explicit port
    # the control plane picks the first free port in [start, end] that is neither
    # held by a non-removed deployment record nor bound by a live socket, so two
    # concurrent store deploys land on distinct ports with no operator input.
    # 8088 stays the first pick, so single-deploy behavior is unchanged. Widen
    # the window (or stop a deployment) if it exhausts. DOCIE_-prefixed aliases
    # mirror the other serving knobs.
    serving_port_range_start: int = Field(
        default=8088,
        ge=1,
        le=65535,
        validation_alias=AliasChoices(
            "DOCIE_SERVING_PORT_RANGE_START", "serving_port_range_start"
        ),
    )
    serving_port_range_end: int = Field(
        default=8188,
        ge=1,
        le=65535,
        validation_alias=AliasChoices(
            "DOCIE_SERVING_PORT_RANGE_END", "serving_port_range_end"
        ),
    )

    # The shared model repository (#595). Its own namespace, separate from
    # the Studio artifact store: different data, different lifecycle, and
    # plausibly a different bucket. Unset = no repository, and every path that
    # would use one degrades to node-local behaviour rather than failing.
    model_store_s3_bucket: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "DOCIE_MODEL_STORE_S3_BUCKET", "model_store_s3_bucket"
        ),
    )
    # Set for a self-hosted server (RustFS, Garage, SeaweedFS) or for R2 or
    # B2; left unset for AWS S3 itself.
    model_store_s3_endpoint_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "DOCIE_MODEL_STORE_S3_ENDPOINT_URL", "model_store_s3_endpoint_url"
        ),
    )
    model_store_s3_region: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "DOCIE_MODEL_STORE_S3_REGION", "model_store_s3_region"
        ),
    )
    # Namespaces one bucket across fleets or environments.
    model_store_s3_prefix: str = Field(
        default="",
        validation_alias=AliasChoices(
            "DOCIE_MODEL_STORE_S3_PREFIX", "model_store_s3_prefix"
        ),
    )
    # Publish every Hugging Face / Ollama download to the repository once it
    # lands. Set it only where the credentials can write (central); serving
    # nodes keep read-only credentials and leave it off.
    model_store_auto_publish: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "DOCIE_MODEL_STORE_AUTO_PUBLISH", "model_store_auto_publish"
        ),
    )

    # Sizing safety margin (PR-3): the slice of node TOTAL RAM the fit table
    # holds back before pricing prospective instances — explicit and surfaced
    # in the API/UI, never a hidden fudge factor. Design doc §3 brackets it at
    # 10-15%; default the low end. DOCIE_-prefixed alias mirrors the other
    # serving knobs.
    # DocIE's own share of a SHARED host (#539). The serving nodes run other
    # applications too, so free host RAM is not DocIE's to take: whatever is
    # free now belongs to whichever co-tenant asks for it next. Accepts a byte
    # count or a size suffix ("6g", "6144m"); empty disables.
    #
    # This is the soft budget, enforced by DocIE's own admission. The hard
    # ceiling stays `mem_limit` (cgroup memory.max), which is what stops a
    # DocIE bug from eating a neighbour's memory. Admission sizes against
    # min(budget, cgroup free).
    serving_mem_budget: str = Field(
        default="",
        validation_alias=AliasChoices("DOCIE_SERVING_MEM_BUDGET", "serving_mem_budget"),
    )

    serving_sizing_margin_fraction: float = Field(
        default=0.10,
        ge=0.0,
        lt=1.0,
        validation_alias=AliasChoices(
            "DOCIE_SIZING_MARGIN_FRACTION", "serving_sizing_margin_fraction"
        ),
    )

    # How long a successfully resolved `store:` target stays usable after the
    # catalog becomes unreachable (#532). The node side already keeps serving
    # without Postgres -- the reconciler repairs and saves deployments.json and
    # just skips the publish -- so without this the models are alive and only
    # the central resolver is dead, which #527 forbids.
    #
    # Deliberately much longer than the node-staleness window (3x the reconcile
    # interval): that window answers "has this node stopped reporting", a
    # per-node question answered by fresh data. This one answers "is the
    # central catalog down", during which there is no fresh data at all, and
    # the cost of an over-long entry is a failed connection to a removed
    # deployment -- loud and recoverable -- not a wrong answer. 0 disables the
    # cache and restores the pre-#532 behaviour of refusing to resolve.
    serving_placement_cache_ttl_seconds: float = Field(
        default=900.0,
        ge=0.0,
        validation_alias=AliasChoices(
            "DOCIE_SERVING_PLACEMENT_CACHE_TTL", "serving_placement_cache_ttl_seconds"
        ),
    )

    # Dynamic lifecycle knobs (PR-4, design doc §4). All DOCIE_-prefixed like
    # the other serving knobs.
    #
    # Idle-TTL unload: a hot, unpinned deployment that served nothing for this
    # long is unloaded by the reconciler (record + port kept, phase=evicted,
    # auto-reloadable on the next request). 0 disables idle unload entirely.
    serving_idle_ttl_seconds: float = Field(
        default=900.0,
        ge=0.0,
        validation_alias=AliasChoices(
            "DOCIE_SERVING_IDLE_TTL_SECONDS", "serving_idle_ttl_seconds"
        ),
    )
    # Minimum hot time before a deployment may be idle-unloaded or chosen as an
    # eviction victim — the anti-thrash guard: a just-loaded model must not be
    # immediately re-evicted by the load that follows it.
    serving_min_hot_seconds: float = Field(
        default=120.0,
        ge=0.0,
        validation_alias=AliasChoices(
            "DOCIE_SERVING_MIN_HOT_SECONDS", "serving_min_hot_seconds"
        ),
    )
    # Eviction rate limit (storm guard): at most this many victims per load
    # attempt / reconcile cycle. If the allowed victims cannot make the
    # candidate fit, NOTHING is evicted (never evict-to-not-fit).
    serving_max_evictions_per_cycle: int = Field(
        default=2,
        ge=1,
        le=100,
        validation_alias=AliasChoices(
            "DOCIE_SERVING_MAX_EVICTIONS_PER_CYCLE", "serving_max_evictions_per_cycle"
        ),
    )

    openai_compat_base_url: str = "http://llm-llamacpp:8000/v1"
    openai_compat_api_key: SecretStr = Field(default=SecretStr("local-not-used"))
    openai_compat_model: str = "local-model"
    openai_compat_timeout_seconds: float = 180.0
    openai_compat_response_format_style: str = "openai_json_schema"

    prometheus_multiproc_dir: str | None = None

    @property
    def serving_mem_budget_bytes(self) -> int:
        """``serving_mem_budget`` in bytes; 0 when unset or unparseable.

        Unparseable reads as unset rather than raising: a typo in an optional
        knob must not stop a node from serving. It is surfaced by the doctor's
        sizing view instead, where an operator will see the budget missing.
        """
        return _parse_size_bytes(self.serving_mem_budget)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_request_body_bytes(self) -> int:
        return self.max_request_body_mb * 1024 * 1024

    @property
    def allowed_mime_types(self) -> set[str]:
        return {
            value.strip().lower()
            for value in self.allowed_upload_mime_types.split(",")
            if value.strip()
        }

    @property
    def response_redaction_fields(self) -> set[str]:
        return {
            value.strip()
            for value in self.redacted_response_fields.split(",")
            if value.strip()
        }

    @property
    def audit_redaction_fields(self) -> set[str]:
        return {value.strip() for value in self.redacted_audit_fields.split(",") if value.strip()}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
