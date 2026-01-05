#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

from mad_framework.huggingface_lib import load_model, get_output, _rpc_queue_dirs, _rpc_write_json_atomic


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve MAD RPC requests from a filesystem queue.")
    parser.add_argument("--model", required=True, help="Hugging Face model ID to load.")
    parser.add_argument("--rpc-dir", default=None, help="Base RPC queue directory (env MAD_RPC_DIR).")
    parser.add_argument("--hf-token", default=None, help="Optional Hugging Face token.")
    parser.add_argument("--poll-interval", type=float, default=None, help="Queue poll interval in seconds.")
    parser.add_argument("--keep-files", action="store_true", help="Keep response files after client reads them.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    rpc_dir = args.rpc_dir or os.environ.get("MAD_RPC_DIR")
    if not rpc_dir:
        raise SystemExit("MAD_RPC_DIR must be set or passed via --rpc-dir.")

    os.environ["MAD_RPC_DIR"] = rpc_dir
    os.environ["MAD_RPC_MODE"] = "worker"
    if args.poll_interval is not None:
        os.environ["MAD_RPC_POLL_INTERVAL"] = str(args.poll_interval)
    if args.keep_files:
        os.environ["MAD_RPC_KEEP"] = "1"

    dirs = _rpc_queue_dirs(args.model)
    request_dir = dirs["requests"]
    inflight_dir = dirs["inflight"]
    response_dir = dirs["responses"]
    done_dir = dirs["done"]

    tokenizer, model = load_model(args.model, hf_token=args.hf_token)

    # Signal readiness (useful for orchestrators to avoid RPC timeouts during long model loads).
    model_root = request_dir.parent
    ready_path = model_root / "ready.json"
    _rpc_write_json_atomic(
        ready_path,
        {
            "ok": True,
            "model": args.model,
            "pid": os.getpid(),
            "hostname": os.environ.get("HOSTNAME"),
            "ready_at": time.time(),
        },
    )

    poll_interval = float(os.environ.get("MAD_RPC_POLL_INTERVAL", "0.2"))
    keep_files = os.environ.get("MAD_RPC_KEEP", "").lower().strip() in {"1", "true", "yes"}

    print(f"[rpc-worker] model={args.model} queue={request_dir.parent}", flush=True)

    while True:
        request_paths = sorted(request_dir.glob("*.json"))
        if not request_paths:
            time.sleep(poll_interval)
            continue

        for request_path in request_paths:
            inflight_path = inflight_dir / request_path.name
            try:
                os.replace(request_path, inflight_path)
            except FileNotFoundError:
                continue
            except OSError:
                continue

            start_time = time.time()
            try:
                payload = json.loads(inflight_path.read_text(encoding="utf-8"))
            except Exception as exc:
                payload = {"request_id": inflight_path.stem, "model": args.model}
                response = {
                    "request_id": payload.get("request_id"),
                    "model": args.model,
                    "ok": False,
                    "error": f"Failed to read request: {exc}",
                    "traceback": traceback.format_exc(),
                    "finished_at": time.time(),
                }
                response_path = response_dir / f"{payload.get('request_id')}.json"
                _rpc_write_json_atomic(response_path, response)
                inflight_path.unlink(missing_ok=True)
                continue

            if payload.get("model") != args.model:
                os.replace(inflight_path, request_dir / request_path.name)
                continue

            request_id = payload.get("request_id") or inflight_path.stem
            messages = payload.get("messages", [])
            do_sample = bool(payload.get("do_sample", True))
            try:
                max_new_tokens = int(payload.get("max_new_tokens", 384))
            except (TypeError, ValueError):
                max_new_tokens = 384
            try:
                temperature = float(payload.get("temperature", 0.7))
            except (TypeError, ValueError):
                temperature = 0.7
            try:
                top_p = float(payload.get("top_p", 0.9))
            except (TypeError, ValueError):
                top_p = 0.9

            try:
                output, stats = get_output(
                    tokenizer=tokenizer,
                    model=model,
                    msg=messages,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_p=top_p,
                )
                response = {
                    "request_id": request_id,
                    "model": args.model,
                    "ok": True,
                    "output": output,
                    "stats": stats,
                    "finished_at": time.time(),
                }
            except Exception as exc:
                response = {
                    "request_id": request_id,
                    "model": args.model,
                    "ok": False,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "finished_at": time.time(),
                }

            response_path = response_dir / f"{request_id}.json"
            _rpc_write_json_atomic(response_path, response)

            if keep_files:
                done_path = done_dir / request_path.name
                os.replace(inflight_path, done_path)
            else:
                inflight_path.unlink(missing_ok=True)

            elapsed = time.time() - start_time
            print(f"[rpc-worker] {request_id} ok={response['ok']} {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
