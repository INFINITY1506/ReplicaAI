"""Public reproduction with fixed assets, validated settings and no shared job state."""
from pathlib import Path
import subprocess
import time
from functools import lru_cache
from threading import Lock

from flask import abort, jsonify, request, send_file
import generator
import investigate
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
ASSETS = {name: ROOT / name for name in ('tools.js', 'code.js', 'investigate.js', 'train_gpu.py')}
ASSETS.update({name: ROOT / 'pdfjs' / name for name in ('pdf.mjs', 'pdf.worker.mjs', 'LICENSE')})
ASSETS['rankings.json'] = ROOT / 'semantic_run/results.json'
ASSETS['deep_examples.json'] = ROOT / 'deep_examples.json'
ASSETS.update({name:ROOT/name for name in ('speech.js','speech_runner.py')})
ASSETS.update({p.name:p for p in (ROOT/'speech_pilots').glob('*') if p.suffix in ('.json','.wav')})
ASSETS.update({name:ROOT/name for name in ('video.js','video_runner.py')})
ASSETS.update({p.name:p for p in (ROOT/'video_pilots').glob('*') if p.name in ('VideoMAE.json','TimeSformer.json')})
ASSETS.update({name:ROOT/name for name in ('detection.js','detection_runner.py')})
ASSETS.update({p.name:p for p in (ROOT/'detection_pilots').glob('*') if p.name in ('YOLOXNano.json','DETR.json','MaskR-CNN.json','SAM.json')})
ASSETS.update({name:ROOT/name for name in ('robotics.js','robotics_runner.py')})
ASSETS.update({name:ROOT/name for name in ('vla.js','vla_runner.py')})
ASSETS.update({name:ROOT/name for name in ('world.js','world_runner.py','requirements-world.txt')})
ASSETS.update({name:ROOT/name for name in ('marl.js','marl_runner.py','requirements-marl.txt')})
ASSETS.update({name:ROOT/name for name in ('continual.js','continual_runner.py','requirements-continual.txt')})
ASSETS.update({name:ROOT/name for name in ('federated.js','federated_runner.py','requirements-federated.txt')})
ASSETS.update({name:ROOT/name for name in ('meta.js','meta_runner.py','requirements-meta.txt')})
ASSETS.update({name:ROOT/name for name in ('ssl.js','ssl_runner.py','requirements-ssl.txt')})
ASSETS.update({name:ROOT/name for name in ('semi.js','semi_runner.py','requirements-semi.txt')})
ASSETS.update({name:ROOT/name for name in ('active.js','active_runner.py','requirements-active.txt')})
ASSETS.update({name:ROOT/name for name in ('domain.js','domain_runner.py','requirements-domain.txt')})
ASSETS.update({name:ROOT/name for name in ('xai_cnn.js','xai_math.js','xai.js','xai_runner.py','requirements-xai.txt')})
DIGIT_DOMAINS = ('MNIST','USPS','Optdigits')
for source in DIGIT_DOMAINS:
    for target in DIGIT_DOMAINS:
        if source != target:
            for seed in (42,5042,10042):
                name = f'domain-{source}-{target}-{seed}.json'
                ASSETS[name] = ROOT / 'domain_pilots' / name
for dataset in ('MNIST','Fashion-MNIST'):
    for seed in (42,5042,10042):
        name = f'xai-{dataset}-{seed}.json'
        ASSETS[name] = ROOT / 'xai_pilots' / name
    for batch in (25,50):
        for seed in (42,5042,10042):
            name = f'active-{dataset}-{batch}-{seed}.json'
            ASSETS[name] = ROOT / 'active_pilots' / name
    for budget in (1,10,100):
        for seed in (42,5042,10042):
            name = f'semi-{dataset}-{budget}-{seed}.json'
            ASSETS[name] = ROOT / 'semi_pilots' / name
    for strength in ('Light','Strong'):
        for seed in (42,5042,10042):
            name = f'ssl-{dataset}-{strength}-{seed}.json'
            ASSETS[name] = ROOT / 'ssl_pilots' / name
    for shots in (1,5):
        for seed in (42,5042,10042):
            name = f'meta-{dataset}-{shots}-{seed}.json'
            ASSETS[name] = ROOT / 'meta_pilots' / name
    for partition in ('IID','Non-IID'):
        for seed in (42,5042,10042):
            name = f'federated-{dataset}-{partition}-{seed}.json'
            ASSETS[name] = ROOT / 'federated_pilots' / name
for stream in ('Split','Permuted'):
    for order in ('','-Cyclic'):
        for seed in (42,5042,10042):
            name = f'continual-{stream}{order}-{seed}.json'
            ASSETS[name] = ROOT / 'continual_pilots' / name
for experiment in ('MAPPO-Twin','QMIX-Twin','MAPPO-RPS'):
    for seed in (42,5042,10042):
        name = f'marl-{experiment}-{seed}.json'
        ASSETS[name] = ROOT / 'marl_pilots' / name
for task in ('Catch','Bounce'):
    for seed in (42,5042,10042):
        name = f'world-{task}-{seed}.json'
        ASSETS[name] = ROOT / 'world_pilots' / name
for name in ('vla-spatial.json','vla-fetch-42.json','vla-fetch-5042.json','vla-fetch-10042.json'):
    ASSETS[name] = ROOT / 'vla_pilots' / name
for task in ('FetchPush-v4','FetchPickAndPlace-v4'):
    for suffix in ('','-5042','-10042'):
        replay = task + suffix + '.json'
        ASSETS[replay] = ROOT / 'robotics_pilots' / replay
ASSETS.update({name:ROOT/name for name in ('spatial.js','spatial_runner.py')})
ASSETS.update({p.name:p for p in (ROOT/'spatial_pilots').glob('*') if p.name in ('PointNet.json','PointNetPlusPlus.json','DepthAnythingV2.json','NeRF.json')})
ASSETS.update({name:ROOT/name for name in ('forecast.js','forecast_runner.py','graph.js','graph_runner.py','rl.js','rl_runner.py','diffusion.js','diffusion_runner.py')})
for dataset in ('ETTh1','ETTh2'):
    for model in ('LSTM','GRU','TFT','PatchTST'):
        report = f'{dataset}-{model}.json'
        ASSETS[report] = ROOT / 'forecast_pilots' / report
for dataset in ('Cora', 'CiteSeer'):
    for model in ('GCN','GAT','GraphSAGE'):
        for task in ('Node','Link'):
            report = f'{dataset}-{model}-{task}.json'
            ASSETS[report] = ROOT / 'graph_pilots' / report
for algo in ('PPO', 'DQN', 'SAC'):
    ASSETS[f'rl_{algo}.json'] = ROOT / 'rl_pilots' / algo / 'rl-result.json'
ASSETS['diffusion_example.json'] = ROOT / 'diffusion_pilot/diffusion-result.json'
for i in range(8):
    image_name = f'image-{i:03d}.png'
    ASSETS[image_name] = ROOT / 'diffusion_pilot' / image_name
ASSETS.update({name:ROOT/name for name in ('vision.js','vision_runner.py','vision_example.json','llm.js','llm_runner.py','llm_example.json')})
ASSETS.update({name:ROOT/name for name in ('deep.js','deep_runner.py','datasets.js','lab.js','lab-worker.js','replay.py')})
RUNTIME = ROOT / 'runtime13'
ASSETS.update({file.name:file for file in RUNTIME.glob('*') if file.suffix in
               ('.js','.json','.whl','.zip','.wasm') and file.is_file()})
ASSETS['heldout.json'] = ROOT / 'discoveries/e1000000000000000000000000000001/results.json'


def optimize(p):
    import research_worker as worker
    cfg = {k:p[k] for k in ('dataset', 'model', 'scale', 'seed')}
    cfg['param'] = p.get('param', 1e-9)
    with threadpool_limits(limits=1):
        x, y, train, _ = worker.split(cfg)
        def score(c):
            result = worker.cpu_validation(c, x[train], y[train])
            return dict(config=c, reason=worker.diagnosis(result), **result)
        baseline = score(cfg)
        change, why = worker.probe(cfg, baseline)
        trials = [baseline, score(change)]
        best = max(trials, key=lambda t: t['score'])
        params = worker.space(cfg)['param']
        options = [v for v in params if v not in (cfg['param'], change['param'])]
        value = min(options, key=lambda v: abs(v - best['config']['param']))
        trials.append(score(dict(best['config'], param=value)))
        winner = max(trials, key=lambda t: t['score'])
        return dict(trials=trials, selected=trials.index(winner), why=why,
                    baseline=worker.cpu_final(cfg), final=worker.cpu_final(winner['config']))

FIELDS = ('dataset', 'model', 'protocol', 'scale', 'param', 'seed', 'target')


def install(app, experiment, cpu_lock):
    gate = Lock()
    next_run = 0.0

    @app.get('/demo/openml/<kind>/<key>')
    def demo_openml(kind,key):
        import openml_data
        return openml_data.serve(kind,key)

    @app.get('/demo/assets/<name>')
    def demo_asset(name):
        if name not in ASSETS or not ASSETS[name].is_file():
            abort(404)
        mime = 'audio/wav' if name.endswith('.wav') else 'text/javascript' if name.endswith(('.js', '.mjs')) else (
            'application/wasm' if name.endswith('.wasm') else None)
        return send_file(ASSETS[name], mimetype=mime)

    @app.post('/demo/tools/<action>')
    def demo_tool(action):
        if action not in ('generate', 'verify', 'investigate', 'optimize'):
            abort(404)
        return demo_run(action)

    @lru_cache(maxsize=64)
    def compute(dataset, model, protocol, param, seed, scale):
        return experiment(dict(dataset=dataset, model=model, protocol=protocol,
                               param=param, seed=seed, scale=scale, target=0))

    @app.post('/demo/run')
    def demo_run(action='run'):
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
            if (dataset not in generator.LOADERS or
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
            if model != 'KNN' or dataset not in ('Iris','Wine'):
                return jsonify(error='Leave-one-out is available for Iris or Wine with KNN.'), 400
            seed = 42  # LOO and KNN are deterministic.
        with gate:
            now = time.monotonic()
            if now < next_run or not cpu_lock.acquire(False):
                return jsonify(error='The demo CPU is busy. Try again in a few seconds.'), 429
            next_run = now + (0.4 if action == 'generate' else 1)
        try:
            if action == 'generate':
                return jsonify(generator.package(p))
            if action == 'verify':
                return jsonify(generator.verify(p, experiment))
            if action == 'investigate':
                doc = investigate.cpu_evidence({'config':p}, experiment)
                return jsonify(investigate.investigate(doc, False))
            if action == 'optimize':
                return jsonify(optimize(generator.settings(p)))
            result = compute(dataset, model, protocol, param, seed, p['scale'])
            return jsonify(dict(result, gap=round(result['accuracy'] - target, 8)))
        except (ValueError, OverflowError, RuntimeError, subprocess.TimeoutExpired):
            return jsonify(error='This run could not finish. Try a smaller dataset or fewer folds.'), 422
        finally:
            cpu_lock.release()

