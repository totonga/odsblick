"""Command-line launcher serving the odsblick Panel application on the local machine."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="odsblick", description="Browse ASAM ODS servers and plot submatrices.")
    parser.add_argument("--address", default="127.0.0.1", help="bind address (default: loopback only)")
    parser.add_argument("--port", type=int, default=5006)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    parser.add_argument("--budget-gb", type=float, default=3.0, help="retained signal/plot data budget in GB")
    parser.add_argument("--workspace", type=Path, default=None, help="workspace state file (default: per-user)")
    parser.add_argument("--page-size", type=int, default=200, help="children shown per hierarchy window")
    parser.add_argument("--batch-size", type=int, default=2000, help="rows per hierarchy query batch")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.budget_gb <= 0 or args.page_size <= 0 or args.batch_size <= 0:
        raise SystemExit("--budget-gb, --page-size and --batch-size must be positive")

    import panel as pn

    from .app import create_app

    def session() -> object:
        return create_app(
            workspace_path=args.workspace,
            budget_bytes=int(args.budget_gb * 1_000_000_000),
            page_size=args.page_size,
            query_batch_size=args.batch_size,
        ).layout

    origins = [f"{args.address}:{args.port}"]
    if args.address == "127.0.0.1":
        origins.append(f"localhost:{args.port}")
    pn.serve(
        {"odsblick": session},
        address=args.address,
        port=args.port,
        show=not args.no_browser,
        title="odsblick",
        websocket_origin=origins,
    )


if __name__ == "__main__":
    main()
