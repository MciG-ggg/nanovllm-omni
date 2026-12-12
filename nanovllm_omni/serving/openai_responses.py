"""ChatCompletion envelope around one Omni output payload."""

from __future__ import annotations

from time import time
from typing import Any
from uuid import uuid4


def chat_completion(payload: dict[str, Any], model: str, prompt_tokens: int) -> dict[str, Any]:
    """Shape one ``OmniRequestOutput.to_dict()`` into an OpenAI response.

    Multimodal bytes arrive already base64-encoded, so this only builds
    the ChatCompletion envelope around them.
    """
    audio_b64 = payload["multimodal_output"]["audio"]
    audio_meta = payload["multimodal_output"].get("audio_metadata", {})
    sample_rate = audio_meta.get("sample_rate", 24000)
    audio_format = audio_meta.get("format", "wav")
    return {
        "id": f"chatcmpl-{uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "audio": {
                        "data": audio_b64,
                        "format": audio_format,
                        "sample_rate": sample_rate,
                    },
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": 0,
            "total_tokens": int(prompt_tokens),
        },
    }
