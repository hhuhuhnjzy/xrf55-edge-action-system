"""Fetch selected members from public XRF55 Kaggle archives using HTTP ranges."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import io
import json
import re
import struct
import time
import urllib.request
import zipfile
import zlib

from protocol import RANGES_API, RFID_RELEASE, RGB_RELEASE, Sample, rfid_samples, rgb_samples

AGENT = {"User-Agent": "kaggle-api-v1.7", "Accept-Encoding": "identity"}
CD_PATTERN = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


def fetch(url, start, end):
    request = urllib.request.Request(url, headers={**AGENT, "Range": f"bytes={start}-{end}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                match = CD_PATTERN.fullmatch(response.headers.get("Content-Range", ""))
                if not match or response.status != 206:
                    raise OSError("Archive server did not honor byte range")
                actual_start, actual_end, total = map(int, match.groups())
                if (actual_start, actual_end) != (start, end):
                    raise OSError("Response range did not match request")
                array = response.read(end - start + 1)
                if len(array) != end - start + 1:
                    raise OSError("Incomplete byte range")
                return array, total, response.url
        except (OSError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(0.6 + attempt)


class RemoteZip(io.RawIOBase):
    def __init__(self, dataset):
        super().__init__()
        _, self.length, self.url = fetch(RANGES_API + dataset, 0, 0)
        self.offset = 0

    def seek(self, offset, whence=0):
        if whence == 1:
            offset += self.offset
        elif whence == 2:
            offset += self.length
        if offset < 0:
            raise OSError("Negative archive offset")
        self.offset = offset
        return offset

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def read(self, size=-1):
        size = self.length - self.offset if size < 0 else min(size, self.length - self.offset)
        if size <= 0:
            return b""
        if size > 45 * 1024**2:
            raise OSError("Archive central directory exceeds maximum range")
        array, _, _ = fetch(self.url, self.offset, self.offset + size - 1)
        self.offset += size
        return array


def unpack_member(raw, block_start, item):
    offset = item.header_offset - block_start
    if raw[offset:offset + 4] != b"PK\x03\x04":
        raise ValueError("Invalid ZIP local header")
    name_size, extra_size = struct.unpack_from("<HH", raw, offset + 26)
    begin = offset + 30 + name_size + extra_size
    if raw[offset + 30:offset + 30 + name_size].decode() != item.filename:
        raise ValueError("Archive member name mismatch")
    packed = raw[begin:begin + item.compress_size]
    if item.compress_type == zipfile.ZIP_DEFLATED:
        value = zlib.decompress(packed, -15)
    elif item.compress_type == zipfile.ZIP_STORED:
        value = packed
    else:
        raise ValueError(f"Unsupported ZIP compression method {item.compress_type}")
    if len(value) != item.file_size or zlib.crc32(value) != item.CRC:
        raise ValueError("ZIP member failed integrity check")
    return value


def retrieve(remote, pairs, output, extension, workers, previous=None):
    output.mkdir(exist_ok=True, parents=True)
    previous = Path(previous) if previous else None
    blocks = []
    index = []
    for sample, item in sorted(pairs, key=lambda pair: pair[1].header_offset):
        target = output / (sample.key + extension)
        previous_path = previous / target.name if previous else None
        if not target.exists() and previous_path and previous_path.exists():
            payload = previous_path.read_bytes()
            if len(payload) == item.file_size and zlib.crc32(payload) == item.CRC:
                target.write_bytes(payload)
        index.append((sample, item, target))
        if target.exists():
            payload = target.read_bytes()
            if len(payload) == item.file_size and zlib.crc32(payload) == item.CRC:
                continue
        start = item.header_offset
        end = start + 30 + len(item.filename.encode("utf-8")) + 256 + item.compress_size
        if blocks and start - blocks[-1][1] < 2048 and end - blocks[-1][0] <= 12 * 1024**2:
            blocks[-1][1] = end
            blocks[-1][2].append((item, target))
        else:
            blocks.append([start, end, [(item, target)]])
    size = sum(end - start for start, end, _ in blocks)
    print(f"Selected {len(pairs)} samples. Fetching {len(blocks)} ranges ({size / 1024**2:.1f} MiB).", flush=True)

    def download(block):
        start, end, entries = block
        raw, _, _ = fetch(remote.url, start, end - 1)
        for item, target in entries:
            cache = target.with_suffix(target.suffix + ".part")
            cache.write_bytes(unpack_member(raw, start, item))
            cache.replace(target)
        return len(entries)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        count = 0
        for value in executor.map(download, blocks):
            count += value
            if count // 60 != (count - value) // 60:
                print(f"Fetched {count} members.", flush=True)
    return [
        dict(key=sample.key, subject=sample.subject, action=sample.action, trial=sample.trial,
             path=item.filename, size=item.file_size, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        for sample, item, target in sorted(index, key=lambda row: row[0])
    ]


def parse_rfid(item):
    match = re.fullmatch(r"Scene1/Scene1/RFID/(\d+)_(\d+)_(\d+)\.npy", item.filename)
    return Sample(*map(int, match.groups())) if match else None


def parse_rgb(item):
    match = re.fullmatch(
        r"rgb_public__scene1__\d+/rgb_public/scene1/\d+/\d+_\d+/(\d+)_(\d+)_(\d+)\.mkv",
        item.filename, flags=re.I,
    )
    return Sample(*map(int, match.groups())) if match else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("rfid", "rgb", "inspect-rgb"))
    parser.add_argument("--output", type=Path, default=Path("cache"))
    parser.add_argument("--reuse-rfid", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rgb-version", type=int, help="Kaggle RGB dataset version number")
    options = parser.parse_args()
    rfid = options.kind == "rfid"
    release = RFID_RELEASE if rfid else RGB_RELEASE
    if options.rgb_version is not None:
        if rfid or options.rgb_version < 1:
            parser.error("--rgb-version requires rgb or inspect-rgb and a positive version number")
        release += f"?datasetVersionNumber={options.rgb_version}"
    print(f"Public Kaggle release {release}", flush=True)
    with RemoteZip(release) as remote, zipfile.ZipFile(remote) as archive:
        if options.kind == "inspect-rgb":
            entries = archive.infolist()
            print("total", remote.length, "entries", len(entries), "extensions",
                  Counter(Path(item.filename).suffix.lower() for item in entries), flush=True)
            print("\n".join(item.filename for item in entries[:25]))
            print("\n".join(item.filename for item in entries[-12:]))
            return
        parse = parse_rfid if rfid else parse_rgb
        available = {}
        for item in archive.infolist():
            sample = parse(item)
            if sample is not None:
                if sample in available:
                    raise ValueError(f"Duplicate sample identifier {sample}")
                available[sample] = item
        samples = rfid_samples() if rfid else rgb_samples()
        missing = [sample.key for sample in samples if sample not in available]
        if missing:
            raise RuntimeError(f"{release} lacks {len(missing)} required trials, including {missing[:5]}")
        accepted = sorted({sample.subject for sample in samples})
        print("Selected participants", accepted, flush=True)
        pairs = [(sample, available[sample]) for sample in samples]
        files = retrieve(remote, pairs, options.output / options.kind, ".npy" if rfid else ".mkv",
                         options.workers, options.reuse_rfid if rfid else None)
        (options.output / (options.kind + "_provenance.json")).write_text(json.dumps(
            dict(release=release, archive_size=remote.length, participants=accepted, files=files),
            indent=2), encoding="utf-8")
        print(f"Verified {len(files)} members.", flush=True)


if __name__ == "__main__":
    main()

