"""Start the processing server: ``python -m calibfreehands.server [--port 8765] [--token T | --no-token]``.

Run this on the computer with the GPU (the project room's PC). It prints the address and the token the client needs.
Nothing is shown in a window: stop it with Ctrl+C.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

from calibfreehands.remote import protocol as P
from calibfreehands.remote.server import (
    JobManager, ProcessingServer, describe_device, lan_addresses, new_token, real_focal_runner, real_process_runner,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="calibfreehands.server", description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="0.0.0.0", help="address to listen on (default: all, so the client can reach it)")
    parser.add_argument("--port", type=int, default=P.DEFAULT_PORT, help=f"port (default {P.DEFAULT_PORT})")
    parser.add_argument("--data-dir", type=Path, default=Path.home() / ".calibfreehands" / "server",
                        help="where uploaded videos and job results are kept")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--token", help="access token the client must send (default: a random one that is created "
                                       "once and kept in the data folder, so it stays the same after a restart)")
    group.add_argument("--no-token", action="store_true", help="no access token: anybody on the network may use the GPU")
    parser.add_argument("--handcalib-python", default="", help="Python of HandCalib's environment (default: .venv_bench)")
    parser.add_argument("--max-upload-mb", type=int, default=8192, help="largest video accepted (MiB)")
    parser.add_argument("--keep-hours", type=float, default=6.0, help="how long finished jobs are kept")
    return parser


def saved_token(data_dir: Path) -> str:
    """The token of this server: created on the first start, then reused so clients need not be told again."""
    path = data_dir / "token.txt"
    try:
        token = path.read_text(encoding="utf-8").strip()
        if token:
            return token
    except OSError:
        pass
    token = new_token()
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(token + "\n", encoding="utf-8")
    except OSError:
        pass  # not writable: the token is only valid for this run
    return token


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    token = None if args.no_token else (args.token or saved_token(args.data_dir))
    device: dict = {"device": "checking ...", "gpu": False}

    def look_at_the_device() -> None:  # importing torch takes a few seconds: not before the server answers
        device.update(describe_device())
        print(f"Device: {device['device']}{'' if device['gpu'] else '  (no GPU: processing will be slow or fail)'}",
              flush=True)

    manager = JobManager(
        args.data_dir, real_focal_runner(args.handcalib_python or None), real_process_runner(),
        device=lambda: dict(device), keep_seconds=args.keep_hours * 3600, max_upload_bytes=args.max_upload_mb << 20,
    )
    try:
        server = ProcessingServer(manager, args.host, args.port, token,
                                  log=lambda line: print(time.strftime("%H:%M:%S"), line, flush=True))
    except OSError as exc:
        print(f"The server could not listen on {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1
    server.start()
    threading.Thread(target=look_at_the_device, daemon=True).start()
    print("CalibFreeHands processing server", flush=True)
    print(f"  data     : {args.data_dir}", flush=True)
    shown = lan_addresses() if args.host in ("0.0.0.0", "::") else [args.host]
    for address in shown:
        print(f"  address  : http://{address}:{server.port}", flush=True)
    print(f"  token    : {token if token else '(none: open to the whole network)'}", flush=True)
    first = f"http://{shown[0]}:{server.port}"
    print(f"\nOn the client computer:\n  python -m calibfreehands.client --server {first}"
          + (f" --token {token}" if token else ""), flush=True)
    print(f"Or paste this one-line code into the client's start window:\n  {shown[0]}:{server.port}"
          + (f"#{token}" if token else ""), flush=True)
    print("\nCtrl+C stops the server.", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping ...", flush=True)
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
