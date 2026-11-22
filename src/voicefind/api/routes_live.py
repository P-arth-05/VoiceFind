"""Live transcription over WebSocket (M18).

Protocol:
  server -> {"type": "ready", sample_rate, preview_model, final_model, max_seconds}
  client -> binary frames of little-endian int16 mono PCM at `sample_rate`
  server -> {"type": "partial", text, seconds}  (fast preview model, best effort)
  client -> {"type": "stop"}                      (or {"type": "cancel"})
  server -> {"type": "final", text, model_name, seconds, reason}

Partial captions come from a small model and exist only for feedback while speaking. The final
transcript — the one that is searched — comes from the configured ASR model, the same one the
evaluation measures, so live captions never change what the research compares (§9, §10).

Privacy (§14): audio is held in memory for the life of the connection only. It is never written
to disk or logged, and it is discarded on stop, cancel, disconnect or error.
"""

from __future__ import annotations

import asyncio
import json
import logging

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from voicefind.asr.whisper_transcriber import SAMPLE_RATE

logger = logging.getLogger(__name__)
router = APIRouter()

# Re-run the preview after this much new audio. Smaller feels more live but costs CPU.
PREVIEW_STEP_SECONDS = 0.7


def pcm16_to_float(buffer: bytes | bytearray) -> np.ndarray:
    usable = len(buffer) - (len(buffer) % 2)
    samples = np.frombuffer(bytes(buffer[:usable]), dtype="<i2")
    return samples.astype(np.float32) / 32768.0


@router.websocket("/ws/transcribe")
async def live_transcribe(websocket: WebSocket) -> None:
    await websocket.accept()
    state = getattr(websocket.app.state, "voicefind", None)
    if state is None or not state.capabilities.live_transcription:
        await websocket.send_json(
            {"type": "error", "message": "Live transcription is unavailable: no ASR backend is configured"}
        )
        await websocket.close()
        return

    max_samples = state.config.asr.max_live_seconds * SAMPLE_RATE
    preview_step = int(PREVIEW_STEP_SECONDS * SAMPLE_RATE)
    buffer = bytearray()
    last_preview_samples = 0

    await websocket.send_json(
        {
            "type": "ready",
            "sample_rate": SAMPLE_RATE,
            "preview_model": getattr(state.preview_transcriber, "model_name", ""),
            "final_model": getattr(state.transcriber, "model_name", ""),
            "max_seconds": state.config.asr.max_live_seconds,
        }
    )

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return

            chunk = message.get("bytes")
            if chunk is not None:
                buffer.extend(chunk)
                total = len(buffer) // 2
                if total >= max_samples:
                    del buffer[max_samples * 2 :]
                    await _finalize(websocket, state, buffer, reason="limit")
                    return
                if total - last_preview_samples >= preview_step:
                    last_preview_samples = total
                    await _send_partial(websocket, state, buffer)
                continue

            command = _parse(message.get("text"))
            if command == "stop":
                await _finalize(websocket, state, buffer, reason="stop")
                return
            if command == "cancel":
                await websocket.close()
                return
    except WebSocketDisconnect:
        return
    except Exception as error:  # transcription failure must not leave the socket hanging
        logger.warning("Live transcription failed: %s", type(error).__name__)
        try:
            await websocket.send_json({"type": "error", "message": "Transcription failed"})
            await websocket.close()
        except Exception:
            pass
    finally:
        buffer.clear()


async def _send_partial(websocket: WebSocket, state, buffer: bytearray) -> None:
    audio = pcm16_to_float(buffer)
    result = await asyncio.to_thread(state.preview_transcriber.transcribe_samples, audio)
    await websocket.send_json(
        {"type": "partial", "text": result.text, "seconds": round(len(audio) / SAMPLE_RATE, 2)}
    )


async def _finalize(websocket: WebSocket, state, buffer: bytearray, reason: str) -> None:
    audio = pcm16_to_float(buffer)
    if audio.size:
        result = await asyncio.to_thread(state.transcriber.transcribe_samples, audio)
        text, model_name = result.text, result.model_name
    else:
        text, model_name = "", getattr(state.transcriber, "model_name", "")
    await websocket.send_json(
        {
            "type": "final",
            "text": text,
            "model_name": model_name,
            "seconds": round(audio.size / SAMPLE_RATE, 2),
            "reason": reason,
        }
    )
    await websocket.close()


def _parse(text: str | None) -> str | None:
    if not text:
        return None
    try:
        return json.loads(text).get("type")
    except (ValueError, AttributeError):
        return None
