"""Serve the caching proxy with uvicorn."""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the semantic cache proxy.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--ttl", type=float, default=300.0)
    args = ap.parse_args()

    import uvicorn

    from scache.app import create_app

    uvicorn.run(create_app(threshold=args.threshold, ttl_seconds=args.ttl),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main()
