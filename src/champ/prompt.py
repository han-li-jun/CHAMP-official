"""Format measured wrist and pelvis poses for the frozen VLM."""

from __future__ import annotations


import numpy as np

STATE_ENCODING = "int_milli_v1"
STATE_QUANTIZATION_SCALE = 1000


def quantize_state_values(value: np.ndarray, scale: int = STATE_QUANTIZATION_SCALE) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if int(scale) != STATE_QUANTIZATION_SCALE:
        raise ValueError(
            f"state quantization scale must be {STATE_QUANTIZATION_SCALE}, got {scale}"
        )
    if not np.isfinite(array).all():
        raise ValueError("state contains NaN/Inf")
    scaled = np.rint(array.astype(np.float64) * int(scale))
    limit = np.iinfo(np.int32).max
    if np.any(np.abs(scaled) > limit):
        raise OverflowError("quantized state exceeds signed int32 range")
    return scaled.astype(np.int64)


def _line(name: str, value: np.ndarray, scale: int) -> str:
    rendered = ",".join(str(int(item)) for item in quantize_state_values(value, scale))
    return f"{name}=[{rendered}]"


def build_state_text(
    *,
    hand_state: np.ndarray | None,
    body_state: np.ndarray | None,
    encoding: str = STATE_ENCODING,
    quantization_scale: int = STATE_QUANTIZATION_SCALE,
) -> str:
    if encoding != STATE_ENCODING:
        raise ValueError(f"state encoding must be {STATE_ENCODING}, got {encoding!r}")
    if int(quantization_scale) != STATE_QUANTIZATION_SCALE:
        raise ValueError(
            f"state quantization scale must be {STATE_QUANTIZATION_SCALE}, got {quantization_scale}"
        )
    if hand_state is None and body_state is None:
        raise ValueError("at least one state modality is required")
    lines = ["<state>"]
    if hand_state is not None:
        hand = np.asarray(hand_state, dtype=np.float32)
        if hand.shape != (18,):
            raise ValueError(f"hand state shape {hand.shape} != (18,)")
        lines.extend(
            [
                _line("lw.p", hand[0:3], quantization_scale),
                _line("lw.r6", hand[3:9], quantization_scale),
                _line("rw.p", hand[9:12], quantization_scale),
                _line("rw.r6", hand[12:18], quantization_scale),
            ]
        )
    if body_state is not None:
        body = np.asarray(body_state, dtype=np.float32)
        if body.shape != (9,):
            raise ValueError(f"body state shape {body.shape} != (9,)")
        lines.extend(
            [
                _line("pelvis.p", body[0:3], quantization_scale),
                _line("pelvis.r6", body[3:9], quantization_scale),
            ]
        )
    lines.append("</state>")
    return "\n".join(lines)


def build_prompt(task: str, state_text: str) -> str:
    task = " ".join(str(task).split())
    if not task:
        raise ValueError("task text is empty")
    return f"{task}\n{state_text}"
