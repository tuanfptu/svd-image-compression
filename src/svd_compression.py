"""Low-rank image compression using singular value decomposition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def compress_array(image: np.ndarray, rank: int) -> np.ndarray:
    if image.ndim not in (2, 3):
        raise ValueError("Expected a grayscale or RGB image array")
    if rank < 1 or rank > min(image.shape[:2]):
        raise ValueError("Rank must be between 1 and min(height, width)")
    channels = image[..., None] if image.ndim == 2 else image
    reconstructed = []
    for channel in np.moveaxis(channels.astype(float), -1, 0):
        u, singular_values, vt = np.linalg.svd(channel, full_matrices=False)
        reconstructed.append((u[:, :rank] * singular_values[:rank]) @ vt[:rank])
    result = np.moveaxis(np.stack(reconstructed), 0, -1)
    result = np.clip(result, 0, 255).astype(np.uint8)
    return result[..., 0] if image.ndim == 2 else result


def quality_metrics(original: np.ndarray, compressed: np.ndarray) -> dict:
    mse = float(np.mean((original.astype(float) - compressed.astype(float)) ** 2))
    psnr = float("inf") if mse == 0 else float(20 * np.log10(255.0 / np.sqrt(mse)))
    return {"mse": mse, "psnr_db": psnr}


def read_ppm(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        magic = stream.readline().strip()
        if magic not in (b"P5", b"P6"):
            raise ValueError("Only binary PGM (P5) and PPM (P6) are supported")
        line = stream.readline()
        while line.startswith(b"#"):
            line = stream.readline()
        width, height = map(int, line.split())
        maximum = int(stream.readline())
        if maximum != 255:
            raise ValueError("Only 8-bit images are supported")
        data = np.frombuffer(stream.read(), dtype=np.uint8)
    shape = (height, width) if magic == b"P5" else (height, width, 3)
    return data.reshape(shape)


def write_ppm(path: Path, image: np.ndarray) -> None:
    magic = b"P5" if image.ndim == 2 else b"P6"
    height, width = image.shape[:2]
    with path.open("wb") as stream:
        stream.write(magic + f"\n{width} {height}\n255\n".encode() + image.astype(np.uint8).tobytes())


def main():
    parser = argparse.ArgumentParser(description="Compress PGM/PPM images using truncated SVD")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=20)
    args = parser.parse_args()
    image = read_ppm(args.input)
    compressed = compress_array(image, args.rank)
    write_ppm(args.output, compressed)
    print(json.dumps(quality_metrics(image, compressed), indent=2))


if __name__ == "__main__":
    main()
