"""Dependency-free YUV4MPEG2 video writer (BT.601 limited-range YUV444)."""
from pathlib import Path


def rgb_to_yuv444(rgb: bytes) -> tuple[bytes, bytes, bytes]:
    if len(rgb) % 3:
        raise ValueError("invalid RGB byte length")
    y, u, v = bytearray(), bytearray(), bytearray()
    for r, g, b in zip(rgb[::3], rgb[1::3], rgb[2::3]):
        y.append(max(16, min(235, 16 + ((66*r + 129*g + 25*b + 128) >> 8))))
        u.append(max(16, min(240, 128 + ((-38*r - 74*g + 112*b + 128) >> 8))))
        v.append(max(16, min(240, 128 + ((112*r - 94*g - 18*b + 128) >> 8))))
    return bytes(y), bytes(u), bytes(v)


def write_y4m(path: Path, frames, width: int, height: int, fps: int) -> int:
    count = 0
    if min(width, height, fps) < 1:
        raise ValueError("invalid video geometry or fps")
    with path.open("xb") as f:
        f.write(f"YUV4MPEG2 W{width} H{height} F{fps}:1 Ip A1:1 C444\n".encode("ascii"))
        for frame in frames:
            if len(frame) != width * height * 3:
                raise ValueError("invalid frame geometry")
            f.write(b"FRAME\n")
            for plane in rgb_to_yuv444(frame):
                f.write(plane)
            count += 1
    return count
