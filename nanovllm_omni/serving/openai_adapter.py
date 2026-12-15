"""OpenAI-shaped HTTP adapter for the MiniMind-Omni audio pipeline.

Maps ``POST /v1/chat/completions`` to the aligned ``Omni`` API and returns
audio as base64 WAV embedded in a ``ChatCompletion``-shaped JSON response.
Stdlib only -- no fastapi, no uvicorn, no pydantic.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from nanovllm_omni import Omni, SamplingParams
from nanovllm_omni.config.params import OmniPromptType
from nanovllm_omni.config.registry import load_deploy_config

from .openai_responses import chat_completion

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "deploy" / "minimind_omni.yaml"

_logger = logging.getLogger(__name__)


_ALLOWED_BLOCK_TYPES = frozenset({"text", "image_url"})


def _extract_prompt(messages: list[dict[str, Any]]) -> tuple[str, bytes | None]:
    """Extract ``(text, image_bytes)`` from the last user-role message.

    ``content`` MUST be a list of OpenAI-shape content blocks, e.g.
    ``[{"type": "text", "text": "..."}]`` and / or
    ``[{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}]``.
    Bare strings and any block type other than ``text`` / ``image_url``
    raise ``ValueError`` so the handler returns HTTP 400 instead of
    silently dropping user intent. A ``image_url`` block must carry a
    data-URI (`data:...;base64,...`); remote http(s) URLs are rejected.
    """
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            raise ValueError(
                "message.content must be an array of content blocks "
                '(e.g. [{"type": "text", "text": "..."}]); '
                f"got {type(content).__name__}"
            )
        parts: list[str] = []
        image: bytes | None = None
        for block in content:
            if not isinstance(block, dict):
                raise ValueError(f"content block must be an object, got {type(block).__name__}")
            block_type = block.get("type")
            if block_type not in _ALLOWED_BLOCK_TYPES:
                raise ValueError(
                    f"unsupported content block type {block_type!r}; "
                    f"only {sorted(_ALLOWED_BLOCK_TYPES)} are accepted"
                )
            if block_type == "text":
                parts.append(block.get("text", ""))
            else:  # image_url
                url = (block.get("image_url") or {}).get("url", "")
                if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url:
                    raise ValueError(
                        'image_url must be a base64 data URI (e.g. "data:image/png;base64,...")'
                    )
                if image is not None:
                    raise ValueError("only one image_url block is supported")
                import base64

                image = base64.b64decode(url.split(";base64,", 1)[1])
        return "".join(parts), image
    raise ValueError("no user text message found")


def _extract_text(messages: list[dict[str, Any]]) -> str:
    """Back-compat: text parts only, ignore image blocks."""
    text, _ = _extract_prompt(messages)
    return text


def _build_state(
    config_path: Path,
    model_id: str,
    mimi_id: str,
    device: str | None,
    *,
    admission: dict[str, Any] | None = None,
):
    """Load deployment options and construct the aligned Omni engine."""
    deploy = load_deploy_config(config_path)
    defaults = next(
        (stage.default_sampling_params for stage in deploy.stages if stage.name == "thinker"), {}
    )
    # Only fields the stages actually honour. ``n`` (n>1 completions) is
    # not implemented by any stage, so accepting it from the deploy YAML
    # would silently drop it.
    allowed = {"temperature", "top_p", "top_k", "max_tokens", "stop", "seed"}
    sampling = SamplingParams(**{key: value for key, value in defaults.items() if key in allowed})
    extra: dict[str, Any] = {"deploy_config_path": str(config_path)}
    if admission:
        from nanovllm_omni.engine.admission import PrefillAdmissionPolicy

        PrefillAdmissionPolicy.from_extra(admission)
        extra.update(admission)
    return (
        Omni(
            model_id,
            device=device,
            mimi_model_id=mimi_id,
            # The engine reads ``deploy_config_path``; it reloads the YAML
            # so per-stage resource knobs reach it too.
            extra=extra,
        ),
        sampling,
    )


def serve(
    state,
    host: str,
    port: int,
    *,
    log_requests: bool = True,
) -> None:
    engine, sampling = state
    default_model = getattr(engine, "model", "")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # silence stderr access log
            pass

        def _json(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802 -- BaseHTTPRequestHandler contract
            if self.path != "/v1/chat/completions":
                self._json(
                    404,
                    {
                        "error": {
                            "message": f"unknown path {self.path}",
                            "type": "invalid_request_error",
                        }
                    },
                )
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("request body must be a JSON object")
                messages = body.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise ValueError("messages must be a non-empty array")
                text, image = _extract_prompt(messages)
                model = body.get("model", default_model)
                prompt: OmniPromptType = text
                if image is not None:
                    prompt = {"prompt": text, "image": image}
                started = time.perf_counter()
                outputs = engine.generate([prompt], sampling)
                if not outputs:
                    raise RuntimeError("engine returned no output")
                request_latency_ms = (time.perf_counter() - started) * 1000.0
                payload = outputs[0].to_dict()
                prompt_words = len(text.split())
                body = chat_completion(payload, model, prompt_words)
                if log_requests:
                    custom = getattr(outputs[0], "custom_output", None) or {}
                    stage_ms = custom.get("stage_ms") or {}
                    parts = [
                        f"request_latency_ms={request_latency_ms:.3f}",
                        # Space-delimited words, not tokenizer tokens.
                        f"prompt_words={prompt_words}",
                    ]
                    parts.extend(
                        f"{name}_ms={float(value):.3f}" for name, value in stage_ms.items()
                    )
                    print(" ".join(parts), flush=True)
                self._json(200, body)
            except (ValueError, TypeError) as exc:
                self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except Exception as exc:  # HTTP boundary must return a 500 response.
                _logger.exception("OpenAI adapter request failed")
                self._json(500, {"error": {"message": str(exc), "type": "server_error"}})

    print(
        f"Omni adapter on http://{host}:{port}/v1/chat/completions engine_loop=single",
        file=sys.stderr,
    )
    try:
        ThreadingHTTPServer((host, port), Handler).serve_forever()
    finally:
        close = getattr(engine, "close", None)
        if close is not None:
            close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="OpenAI-shaped adapter for MiniMind-Omni.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-id", default="jingyaogong/minimind-3o")
    parser.add_argument("--mimi-model-id", default="kyutai/mimi")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ar-prefill-admission-min-batch", type=int, default=0)
    parser.add_argument("--ar-prefill-admission-max-wait-ms", type=float, default=0.0)
    parser.add_argument("--ar-prefill-admission-min-running", type=int, default=0)
    args = parser.parse_args(argv)
    admission = {
        "ar_prefill_admission_min_batch": args.ar_prefill_admission_min_batch,
        "ar_prefill_admission_max_wait_ms": args.ar_prefill_admission_max_wait_ms,
        "ar_prefill_admission_min_running": args.ar_prefill_admission_min_running,
    }
    state = _build_state(
        args.config,
        args.model_id,
        args.mimi_model_id,
        args.device,
        admission=admission,
    )
    serve(state, args.host, args.port)


if __name__ == "__main__":
    main()
