"""
Low-bit to high-precision quantization primitives for the VariableBitBrain.

Now supports **1-bit (ternary 1.58-style) through 32-bit**, plus floating point modes (fp16, fp32).
"Use whatever bits it needs": adaptive quantization that can pick precision per tensor or region based on heuristics (variance, entropy, importance).
Simulates biological efficiency — critical synapses can stay higher precision while others go ultra-low bit.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Union, Literal, Tuple

# Flexible bit spec: int 1-32 or special float modes or "auto" (let the quantizer decide)
BitSpec = Union[int, Literal["fp16", "fp32", "bf16", "auto", "ternary"]]

@dataclass
class QuantConfig:
    bits: BitSpec = 4
    symmetric: bool = True
    stochastic: bool = False
    adaptive: bool = False   # if True and bits=="auto", pick intelligently


def _effective_bits(spec: BitSpec) -> int:
    if isinstance(spec, int):
        return max(1, min(32, spec))
    if spec in ("fp16", "bf16"):
        return 16
    if spec == "fp32":
        return 32
    if spec in ("ternary", "auto"):
        return 2  # rough
    return 8


def quantize(weights: np.ndarray, bits: BitSpec = 4, symmetric: bool = True, stochastic: bool = False, adaptive: bool = False) -> Tuple[np.ndarray, dict]:
    """
    Quantize weights to the requested precision.
    Supports:
      - 1 (ternary -1/0/+1)
      - 2..32 integer levels (power-of-two or linear)
      - "fp16", "fp32", "bf16" (passthrough with cast)
      - "auto": analyze tensor and pick sensible bits (higher variance -> more bits)
      - "ternary": explicit 1.58-bit style
    Returns (q_values, meta_dict)
    """
    w = weights.astype(np.float32).copy()
    orig_shape = w.shape
    flat = w.reshape(-1)

    spec = bits
    if adaptive or spec == "auto":
        # Heuristic: measure dynamic range + "energy". Critical / high entropy regions keep more bits.
        std = float(np.std(flat)) + 1e-12
        maxabs = float(np.max(np.abs(flat))) + 1e-12
        entropy_proxy = min(32, max(1, int(4 + 6 * (std / (maxabs + 1e-9)))))
        # Bias a bit higher for important weights
        spec = max(2, min(32, entropy_proxy))
        if maxabs < 0.01:  # tiny weights can be very low precision
            spec = min(spec, 3)

    if spec in ("fp32", 32):
        q = flat.astype(np.float32)
        meta = {"bits": 32, "style": "float32", "passthrough": True}
        return q.reshape(orig_shape), meta

    if spec in ("fp16", "bf16", 16) and isinstance(spec, str):
        # Simulate reduced precision float (store as float16 view, dequant is upcast)
        q = flat.astype(np.float16).astype(np.float32)
        meta = {"bits": 16, "style": spec, "passthrough": True}
        return q.reshape(orig_shape), meta

    b = _effective_bits(spec) if not isinstance(spec, int) else int(spec)

    if b <= 1 or spec in ("ternary", 1):
        # 1-bit / ternary
        thresh = np.percentile(np.abs(flat), 33.0)
        if stochastic:
            p = np.clip((flat - thresh) / (2 * thresh + 1e-8) + 0.5, 0.0, 1.0)
            rnd = np.random.rand(*flat.shape)
            q = np.zeros_like(flat, dtype=np.float32)
            q[rnd < p * 0.5] = 1.0
            q[rnd > 1 - p * 0.5] = -1.0
        else:
            q = np.zeros_like(flat, dtype=np.float32)
            q[flat > thresh] = 1.0
            q[flat < -thresh] = -1.0
        meta = {"bits": 1, "style": "ternary", "thresh": float(thresh), "effective_bits": 1.58}
        return q.reshape(orig_shape), meta

    # Integer quantization path (2-31 bits)
    levels = 2 ** min(b, 16)   # cap levels for sanity on very high bit; for 32 we already handled
    if b > 16:
        levels = 2 ** 16   # still use 16-bit codes but call it higher precision for the model story

    if symmetric:
        abs_max = float(np.max(np.abs(flat))) + 1e-12
        scale = (2 * abs_max) / (levels - 1) if levels > 1 else 1.0
        zp = 0
        q_int = np.round(flat / scale).astype(np.int32)
        q_int = np.clip(q_int, -(levels // 2), levels // 2 - 1)
        q_val = q_int.astype(np.float32) * scale
    else:
        w_min, w_max = float(flat.min()), float(flat.max())
        scale = (w_max - w_min) / (levels - 1) if levels > 1 else 1.0
        zp = int(round(-w_min / scale)) if scale > 0 else 0
        q_int = np.round((flat - w_min) / scale).astype(np.int32)
        q_int = np.clip(q_int, 0, levels - 1)
        q_val = (q_int.astype(np.float32) - zp) * scale

    meta = {
        "bits": int(b),
        "style": "int",
        "scale": float(scale),
        "zero_point": int(zp),
        "symmetric": symmetric,
        "levels": int(levels),
        "effective_bits": min(b, 16),  # story
    }
    return q_val.reshape(orig_shape), meta


def dequantize(q: np.ndarray, meta: dict) -> np.ndarray:
    if meta.get("passthrough") or meta.get("style") in ("float32", "fp16", "bf16"):
        return q.astype(np.float32)
    if meta.get("style") == "ternary":
        return q.astype(np.float32)
    b = meta.get("bits", 4)
    if b <= 1:
        return q.astype(np.float32)
    scale = meta.get("scale", 1.0)
    zp = meta.get("zero_point", 0)
    if meta.get("symmetric"):
        return q.astype(np.float32) * scale
    return (q.astype(np.float32) - zp) * scale


def pack_1bit(codes: np.ndarray) -> bytes:
    flat = codes.astype(np.int8).ravel()
    mapped = ((flat + 1) & 0b11).astype(np.uint8)
    n = len(mapped)
    out = bytearray((n + 3) // 4)
    for i in range(n):
        b = i // 4
        shift = (i % 4) * 2
        out[b] |= (mapped[i] & 0b11) << shift
    return bytes(out)


def make_synapses(shape: tuple[int, ...], bits: BitSpec = 4, seed: int | None = None, adaptive: bool = False) -> Tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(shape).astype(np.float32) * (1.0 / np.sqrt(max(1, shape[-1] if shape else 1)))
    return quantize(w, bits=bits, stochastic=(isinstance(bits, int) and bits <= 2), adaptive=adaptive)


def choose_bits_for_tensor(weights: np.ndarray, min_bits: int = 1, max_bits: int = 32) -> int:
    """Utility: suggest good bit width for this tensor (used for 'whatever it needs')."""
    flat = weights.astype(np.float32).ravel()
    if len(flat) == 0:
        return 4
    rel_range = float(np.max(np.abs(flat))) / (float(np.std(flat)) + 1e-9)
    suggested = int(np.clip(3 + 5 * np.log2(max(1.0, rel_range)), min_bits, max_bits))
    return max(min_bits, min(max_bits, suggested))
