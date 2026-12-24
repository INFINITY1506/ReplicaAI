"""Bounded public experiments. No paper, file, job or history access."""
import time
from functools import lru_cache
from threading import Lock

from flask import jsonify, request

FIELDS = ('dataset', 'model', 'protocol', 'scale', 'param', 'seed', 'target')


def install(app, experiment, cpu_lock):
    gate = Lock()
    next_run = 0.0

    @lru_cache(maxsize=64)
    def compute(dataset, model, protocol, param, seed, scale):
        return experiment(dict(dataset=dataset, model=model, protocol=protocol,
                               param=param, seed=seed, scale=scale, target=0))

    @app.post('/demo/run')
    def demo_run():
        nonlocal next_run
        request.max_content_length = 2048
        p = request.get_json(silent=True)
        if not isinstance(p, dict) or set(p) != set(FIELDS) or any(
                type(x) not in (int, float, str) for x in p.values()):
            return jsonify(error='Check the experiment settings.'), 400
        try:
            model, dataset, protocol = p['model'], p['dataset'], p['protocol']
            seed, target = int(str(p['seed'])), float(p['target'])
            param = 1.0 if model == 'Gaussian NB' else float(p['param'])
            if (dataset not in ('Iris', 'Wine') or
                    model not in ('KNN', 'Decision tree', 'Gaussian NB', 'Logistic regression') or
                    protocol not in ('Leave one out', '5 folds', '10 folds', '80/20 split') or
                    p['scale'] not in ('Raw', 'Standardized') or
                    not 0 <= seed < 2**32 or not 0 <= target <= 100 or
                    not 0.000001 <= param <= 100 or
                    (model != 'Logistic regression' and not param.is_integer())):
                raise ValueError()
        except (ValueError, OverflowError):
            return jsonify(error='Check the experiment settings.'), 400
        if protocol == 'Leave one out':
            if model != 'KNN':
                return jsonify(error='Use KNN or choose a faster evaluation protocol.'), 400
            seed = 42  # LOO and KNN are deterministic.
        with gate:
            now = time.monotonic()
            if now < next_run or not cpu_lock.acquire(False):
                return jsonify(error='The demo CPU is busy. Try again in a few seconds.'), 429
            next_run = now + 1
        try:
            result = compute(dataset, model, protocol, param, seed, p['scale'])
            return jsonify(dict(result, gap=round(result['accuracy'] - target, 8)))
        finally:
            cpu_lock.release()

