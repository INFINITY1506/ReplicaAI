"""Initialize mounted state, relinquish root privileges and launch one worker."""
import os
import shutil
from pathlib import Path

state = Path('/data')
uid = 10001
if os.getenv('REPLICA_EPHEMERAL') == '1':
    state.mkdir(exist_ok=True)
elif not any(line.split()[4] == '/data' for line in Path('/proc/self/mountinfo').read_text().splitlines()):
    raise SystemExit('Mount a persistent volume at /data')
os.umask(0o077)
os.chown(state, uid, uid)
os.setgroups([])
os.setgid(uid)
os.setuid(uid)
for name in ('discoveries', 'studies', 'research_runs', 'runs', 'benchmarks', '.corpus', '.mnist'):
    dest = state / name
    dest.mkdir(exist_ok=True)
    seed = Path('/seed') / name
    if seed.exists():
        for source in seed.rglob('*.json'):
            target = dest / source.relative_to(seed)
            if not target.exists():
                target.parent.mkdir(exist_ok=True, parents=True)
                tmp = target.with_suffix('.seed')
                shutil.copyfile(source, tmp)
                tmp.replace(target)
os.execv('/usr/local/bin/python', ['python', 'production.py'])
