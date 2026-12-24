"""Audit v0.11.0 offline, or replay its locked experiment with --replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from verify_discovery import verify

ROOT = Path(__file__).resolve().parent
STUDY = 'e1000000000000000000000000000001'
PLAN = 'af9722eb6b24fc357f97ec867b0a0acec0722e0f38f8f803d2df8747af8f0690'
RESULT = 'c1b177aad3f414657b86bf6ecec052b569935eea38b063d2d53287aa65f11c06'


def check(condition, label):
    if not condition:
        raise ValueError('Audit failed for ' + label)


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(rows, primary):
    def hit(row, key):
        return int(row['rankings'][key][0] in row['gold'])

    diff = [hit(r, 'Candidate') - hit(r, 'Reranked') for r in rows]
    draws = np.random.default_rng(42).integers(len(rows), size=(10000, len(rows)))
    means = np.asarray(diff)[draws].mean(axis=1)
    interval = np.percentile(means, [2.5, 97.5]).tolist()
    check(interval == primary['ci'] and primary['n'] == len(diff), 'paired bootstrap')


def audit(root=ROOT):
    folder = root / 'discoveries' / STUDY
    lock = read(folder.parent / 'test-lock.json')
    frozen = read(folder / 'plan.json')
    plan = frozen['plan']
    check(lock['digest'] == frozen['digest'] == PLAN and lock['id'] == STUDY, 'reservation')
    check(fingerprint(root / 'discovery_engine.py') == plan['engine'], 'engine')
    dev = root / 'semantic_run/results.json'
    check(fingerprint(dev) == plan['developmentHash'], 'development input')
    data = read(dev)
    check(fingerprint(root / 'semantic.py') == data['digest'], 'retriever')
    check(verify(folder) == 408, 'cohort size')
    result = read(folder / 'results.json')
    rows = result['rows']
    for key in ('paper', 'qid'):
        check(not {r[key] for r in rows}.intersection(r[key] for r in data['rows']), key + ' overlap')
    paired(rows, result['primary'])
    check(fingerprint(folder / 'results.json') == RESULT, 'archived results')
    return result


def replay(result):
    import discovery_engine as engine

    folder = ROOT / 'discoveries' / STUDY
    plan = read(folder / 'plan.json')['plan']
    dev = engine.development()
    gold = {}
    for paper, item in engine.c.catalog().items():
        body, _ = engine.c.paragraphs(item)
        for qid, _, indices in engine.c.eligible(item, body):
            gold[paper, qid] = indices
    check(len(gold) == len(dev) == 888 and
          gold == {(r['paper'], r['qid']): r['gold'] for r in dev}, 'development labels')
    for item in plan['dev']:
        scored = [engine.scored(row, item['rule']) for row in dev]
        metrics = engine.c.summarize(scored, [engine.PROPOSAL], engine.BASE)[0]
        check(metrics == item['metrics'], 'development ' + item['rule']['id'])
    rows, total = engine.evaluate(folder, plan, lambda *args: None)
    check(total == result['totalPapers'] == 416 and rows == result['rows'], 'held-out replay')
    print('Matched 888 development labels, all three scores and 408 held-out records.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    result = audit()
    print(json.dumps(result['primary'], indent=2))
    if parser.parse_args().replay:
        replay(result)
