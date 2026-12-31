"""Download the full MNIST dataset (60,000 train + 10,000 test images) into data/."""
import hashlib
import urllib.request
from pathlib import Path

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
DATA_DIR = Path(__file__).parent / "data"
FILES = {  # filename -> MD5 checksum
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def download():
    DATA_DIR.mkdir(exist_ok=True)
    for name, md5 in FILES.items():
        path = DATA_DIR / name
        if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == md5:
            print(f"{name}: already downloaded")
            continue
        with urllib.request.urlopen(BASE_URL + name, timeout=60) as response:
            content = response.read()
        if hashlib.md5(content).hexdigest() != md5:
            raise RuntimeError(f"{name}: checksum mismatch, download is corrupt")
        path.write_bytes(content)
        print(f"{name}: downloaded {len(content):,} bytes")


if __name__ == "__main__":
    download()
