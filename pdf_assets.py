"""Install the two browser modules from a pinned PDF.js distribution."""
import base64
import hashlib
import io
from pathlib import Path
import tarfile
import urllib.request

VERSION = '6.5.438'
INTEGRITY = 'vg8Pw1x+AFKy4AMDvhuWl5cOYV8d698UoEANoFFhc79hqXDnZQqnOXoxw3HG907WHOg1JYOvLhP756boddFxpA=='


def install():
    dest = Path(__file__).resolve().parent / 'pdfjs'
    url = f'https://registry.npmjs.org/pdfjs-dist/-/pdfjs-dist-{VERSION}.tgz'
    with urllib.request.urlopen(url, timeout=90) as resp:
        raw = resp.read(32_000_000)
    if hashlib.sha512(raw).digest() != base64.b64decode(INTEGRITY):
        raise ValueError('PDF.js archive checksum mismatch')
    dest.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for name in ('build/pdf.mjs', 'build/pdf.worker.mjs', 'LICENSE'):
            (dest / Path(name).name).write_bytes(archive.extractfile('package/' + name).read())


if __name__ == '__main__':
    install()
