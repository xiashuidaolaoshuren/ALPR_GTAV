"""Command-line entry point for the ALPR server."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    """Build the server command-line parser."""
    parser = argparse.ArgumentParser(description="ALPR web server")
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Detection and OCR device (default: cuda)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port (default: 8000)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Load models through the app lifespan and serve the web UI."""
    args = build_parser().parse_args(argv)

    import uvicorn

    from server.app import create_app

    uvicorn.run(
        create_app(device=args.device),
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
