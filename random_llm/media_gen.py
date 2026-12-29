"""Zero-dependency random embedding (unit hypersphere) and Step-0 Diffusion noise PNG generators."""

from __future__ import annotations

import base64
import hashlib
import math
import random
import re
import struct
import zlib

DEFAULT_EMBEDDING_DIM = 1536
MAX_EMBEDDING_DIM = 8192
MAX_IMAGE_EDGE = 2048

_SIZE_RE = re.compile(r"^\s*(\d+)\s*x\s*(\d+)\s*$", re.I)
_ASPECT_SIZES: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "4:3": (1152, 864),
    "3:4": (864, 1152),
    "3:2": (1248, 832),
    "2:3": (832, 1248),
}


def generate_embedding(
    text: str,
    dimensions: int = DEFAULT_EMBEDDING_DIM,
    seed: int | None = None,
) -> list[float]:
    """Generate a deterministic L2-normalized random Gaussian vector on the unit hypersphere.

    - Identical inputs always yield identical vectors (cosine similarity == 1.0).
    - Distinct inputs are independent isotropic draws (expected cosine similarity ~ 0.0).
    """
    dim = max(1, min(dimensions, MAX_EMBEDDING_DIM))
    prefix = "" if seed is None else f"{seed}:"
    digest = hashlib.sha256(f"{prefix}{text}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest, "big"))

    vec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def encode_embedding_base64(vec: list[float]) -> str:
    """Pack float32 little-endian vector into OpenAI's base64 embedding format."""
    return base64.b64encode(struct.pack(f"<{len(vec)}f", *vec)).decode("ascii")


def parse_image_size(
    size: str | None = None,
    aspect_ratio: str | None = None,
    default: tuple[int, int] = (1024, 1024),
) -> tuple[int, int]:
    """Resolve (width, height) from OpenAI 'WxH' size or Gemini aspectRatio."""
    if isinstance(size, str) and size.strip().lower() not in ("", "auto"):
        if m := _SIZE_RE.match(size):
            w = max(1, min(int(m.group(1)), MAX_IMAGE_EDGE))
            h = max(1, min(int(m.group(2)), MAX_IMAGE_EDGE))
            return (w, h)
    if isinstance(aspect_ratio, str) and aspect_ratio.strip() in _ASPECT_SIZES:
        return _ASPECT_SIZES[aspect_ratio.strip()]
    return default


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def generate_noise_png(
    width: int,
    height: int,
    *,
    alpha: bool = False,
    seed: int | None = None,
) -> bytes:
    """Synthesize a valid PNG of Step-0 Diffusion uniform pixel noise using pure stdlib."""
    w = max(1, min(width, MAX_IMAGE_EDGE))
    h = max(1, min(height, MAX_IMAGE_EDGE))
    channels, color_type = (4, 6) if alpha else (3, 2)
    row_bytes = w * channels
    rng = random.Random(seed)

    # Filter type 0 (None) + uniform random RGB(A) bytes per scanline
    raw = b"".join(b"\x00" + rng.randbytes(row_bytes) for _ in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    # Random noise is incompressible; zlib stored blocks (level=0) are fastest and valid PNG
    idat = zlib.compress(raw, level=0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
