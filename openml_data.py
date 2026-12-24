"""Bounded fallback for browsers that cannot reach OpenML directly."""
import re
from threading import BoundedSemaphore
import time
from collections import deque

import requests
from flask import Response, abort

ROOT = 'https://www.openml.org'
gate = BoundedSemaphore(1)
recent = deque()


def fetch(path, limit, start):
    with requests.get(ROOT + path, stream=True, allow_redirects=False, timeout=(4, 8),
                      headers={'Accept-Encoding': 'identity'}) as response:
        if response.status_code != 200:
            abort(response.status_code if response.status_code in (404, 429) else 502)
        if int(response.headers.get('Content-Length', 0)) > limit:
            abort(413)
        data = bytearray()
        for part in response.iter_content(65536):
            if len(data) + len(part) > limit:
                abort(413)
            if time.monotonic() - start > 20:
                abort(504)
            data.extend(part)
        return bytes(data)


def serve(kind, key):
    import json
    if kind == 'name' and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', key):
        path = '/api/v1/json/data/list/data_name/' + key + '/limit/25'
    elif kind in ('id', 'file') and re.fullmatch('[1-9][0-9]{0,7}', key):
        path = '/api/v1/json/data/' + key
    else:
        abort(400)
    if not gate.acquire(blocking=False):
        abort(429)
    try:
        now = time.monotonic()
        while recent and recent[0] < now - 60:
            recent.popleft()
        if len(recent) >= 24:
            abort(429)
        recent.append(now)
        raw = fetch(path, 2000000, now)
        obj = json.loads(raw)
        if kind != 'name':
            d = obj['data_set_description']
            if (str(d['id']) != key or d['visibility'] != 'public' or d['status'] != 'active'
                    or d['format'].lower() != 'arff'):
                abort(404)
        if kind == 'file':
            n = int(key)
            raw = fetch(f'/s3/datasets/{n//10000:04d}/{n:04d}/dataset_{n}.arff', 12*1024*1024, now)
        return Response(raw, mimetype='application/octet-stream',
                        headers={'Content-Disposition': 'attachment', 'X-Content-Type-Options': 'nosniff'})
    except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError):
        abort(502)
    finally:
        gate.release()
