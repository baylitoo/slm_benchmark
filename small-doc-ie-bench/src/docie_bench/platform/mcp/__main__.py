"""``python -m docie_bench.platform.mcp [--stdio | --http]``."""

from __future__ import annotations

import argparse
import logging
import sys

from docie_bench.platform.mcp.client import API_KEY_ENV, BASE_URL_ENV, PlatformConfig

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m docie_bench.platform.mcp",
        description=f"ADBI platform MCP server. Reads {BASE_URL_ENV} and {API_KEY_ENV}.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stdio", action="store_true", help="serve over stdio (default)")
    mode.add_argument("--http", action="store_true", help="serve streamable HTTP at /mcp")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        metavar="HOST",
        help="Host header to accept behind a reverse proxy (repeatable), e.g. mcp.example.com",
    )
    parser.add_argument(
        "--allow-local-files",
        action="store_true",
        help="over HTTP, let callers pass file_path (reads files on this machine)",
    )
    args = parser.parse_args(argv)
    # stdout carries the stdio protocol: logs go to stderr only.
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

    from docie_bench.platform.mcp.server import build_http_app, build_server

    config = PlatformConfig.from_env()
    if not args.http:
        build_server(config=config, allow_local_files=True).run(transport="stdio")
        return
    if args.host not in _LOOPBACK and config.api_key:
        logging.getLogger(__name__).warning(
            "%s is set and the server listens on %s: callers without their own key "
            "act with it. Send X-API-Key per client or unset it.",
            API_KEY_ENV,
            args.host,
        )
    import uvicorn

    server = build_server(config=config, allow_local_files=args.allow_local_files)
    app = build_http_app(server, allowed_hosts=args.allowed_host)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
