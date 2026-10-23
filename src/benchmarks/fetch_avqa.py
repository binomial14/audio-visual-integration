"""Extract only the AVQA annotation files from the 92 GB AVQA.zip mirrored on HuggingFace.

The mirror (Vynce/AVQA-Dataset) stores AVQA.zip as 5 byte-split parts. This script treats
the parts as one virtual file over HTTP range requests, so zipfile reads only the central
directory and the requested members (~25 MB) instead of downloading the whole archive.

Usage: python -I src/benchmarks/fetch_avqa.py <out_dir>
"""
import io
import os
import sys
import time
import urllib.request
import zipfile

from huggingface_hub import HfApi

REPO = "Vynce/AVQA-Dataset"
URL = "https://huggingface.co/datasets/" + REPO + "/resolve/main/{}"
WANTED = [
    "AVQA/AVQA_dataset/train_qa.json",
    "AVQA/AVQA_dataset/val_qa.json",
    "AVQA/AVQA_dataset/avqa_download_urls.csv",
]


class RemoteConcat(io.RawIOBase):
    """Read-only seekable file spanning several remote files laid end to end."""

    def __init__(self, names: list[str], sizes: list[int]):
        self.names, self.sizes = names, sizes
        self.starts = [sum(sizes[:i]) for i in range(len(sizes))]
        self.size = sum(sizes)
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _get(self, name: str, lo: int, hi: int) -> bytes:
        req = urllib.request.Request(URL.format(name), headers={"Range": f"bytes={lo}-{hi}"})
        for attempt in range(8):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except Exception as e:
                print(f"  retry {attempt + 1} for {name} [{lo}-{hi}]: {e}", flush=True)
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"failed to read {name} [{lo}-{hi}]")

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        out = b""
        while n > 0 and self.pos < self.size:
            k = max(i for i in range(len(self.starts)) if self.starts[i] <= self.pos)
            lo = self.pos - self.starts[k]
            hi = min(lo + n, self.sizes[k]) - 1
            data = self._get(self.names[k], lo, hi)
            out += data
            self.pos += len(data)
            n -= len(data)
        return out


def main() -> None:
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)

    parts = sorted(
        (e.path, e.size)
        for e in HfApi().list_repo_tree(REPO, repo_type="dataset")
        if e.path.startswith("AVQA_split.part")
    )
    print("parts:", parts, flush=True)
    zf = zipfile.ZipFile(RemoteConcat([p for p, _ in parts], [s for _, s in parts]))

    for member in WANTED:
        info = zf.getinfo(member)
        dest = os.path.join(out_dir, os.path.basename(member))
        if os.path.exists(dest) and os.path.getsize(dest) == info.file_size:
            print(f"skip {dest} (already complete)")
            continue
        print(f"extracting {member} ({info.file_size} bytes)", flush=True)
        with zf.open(member) as src, open(dest + ".part", "wb") as dst:
            dst.write(src.read())
        os.replace(dest + ".part", dest)
        assert os.path.getsize(dest) == info.file_size
    print("done")


if __name__ == "__main__":
    main()
