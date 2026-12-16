
"""Obtain and verify the public frozen model checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request

from download_xrf55 import fetch

CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
AUDIO_SHA = "8a17541944f2623a2a0164e072ac2f915dcedca99968083cc44bfbc7eb682275"
CLIP_URL = f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA}/ViT-B-32.pt"
AUDIO_URL = "https://zenodo.org/records/3987831/files/Cnn6_mAP%3D0.343.pth?download=1"


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def ranged_clip(path):
    _, length, _ = fetch(CLIP_URL + "?range=probe", 0, 0)
    print(f"CLIP asset size {length} bytes.", flush=True)
    chunk = 8 * 1024**2
    spans = [(start, min(length, start + chunk) - 1) for start in range(0, length, chunk)]
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        work = Path(directory)

        def retrieve(span):
            start, end = span
            # Separate query keys keep any CDN caches from reusing another byte range.
            payload, size, _ = fetch(CLIP_URL + f"?range={start}-{end}", start, end)
            if size != length:
                raise ValueError("CLIP size changed during download")
            part = work / str(start)
            part.write_bytes(payload)
            return part

        with ThreadPoolExecutor(max_workers=8) as pool, path.open("wb") as output:
            for index, part in enumerate(pool.map(retrieve, spans), start=1):
                with part.open("rb") as handle:
                    shutil.copyfileobj(handle, output)
                if index % 8 == 0 or index == len(spans):
                    print(f"CLIP {index}/{len(spans)} chunks.", flush=True)


def download(output, name, url, sha, ranged=False):
    path = output / name
    if path.is_file() and checksum(path) == sha:
        print(f"{name} verified.", flush=True)
        return
    scratch = path.with_suffix(path.suffix + ".part")
    if ranged:
        ranged_clip(scratch)
    else:
        with urllib.request.urlopen(url, timeout=60) as response, scratch.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    if checksum(scratch) != sha:
        raise ValueError(f"{name} SHA-256 mismatch")
    scratch.replace(path)
    print(f"{name} verified.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    args = parser.parse_args()
    output = args.cache / "models"
    output.mkdir(parents=True, exist_ok=True)
    download(output, "panns-cnn6.pth", AUDIO_URL, AUDIO_SHA)
    download(output, "clip-vit-b32.pt", CLIP_URL, CLIP_SHA, ranged=True)

