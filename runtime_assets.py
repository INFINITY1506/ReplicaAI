"""Fetch only the pinned browser runtime at build time, never paper-provided code."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.request

BASE = 'https://cdn.jsdelivr.net/pyodide/v0.28.3/full/'
DEST = Path(__file__).resolve().parent / 'runtime13'
FILES = {
    'pyodide-lock.json': 'f6e6f42f451f42affbbcddb00e8c9a3278dcbf399f57aab9f3f568839a7ff4a6',
    'pyodide.js': '24a458425dcb4ea9836eb5ce26701d18cb769374e2b79247602ba605bf093278',
    'pyodide.asm.wasm': '5effb6a1a6cc4a1a85bec4622701aa797c031e1de923cbbaf2ad47abdc4ab325',
    'pyodide.asm.js': 'b22e5831eade9ff10e6fe2c811c68688cd91f10154377b4f80debcf5bafa1e56',
    'python_stdlib.zip': '71fee17f88a6260ec8c9c7c063533ee59c021fdc88a1ce76247378d3c4a35f4c'
}


def fetch(name):
    path = DEST / name
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == FILES[name]:
        return
    for attempt in range(3):
        try:
            with urllib.request.urlopen(BASE + name, timeout=90) as response:
                raw = response.read(20_000_000)
            if hashlib.sha256(raw).hexdigest() != FILES[name]:
                raise ValueError('Integrity failure for ' + name)
            path.write_bytes(raw)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)


if __name__ == '__main__':
    DEST.mkdir(exist_ok=True)
    fetch('pyodide-lock.json')
    packages = json.loads((DEST / 'pyodide-lock.json').read_bytes())['packages']
    for key in ['numpy','scipy','libopenblas','joblib','threadpoolctl','scikit-learn']:
        pkg = packages[key]
        FILES[pkg['file_name']] = pkg['sha256']
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, FILES))
