"""One private, shared research workspace per deployment."""
import hmac
import os
import re
from pathlib import Path
from tempfile import TemporaryFile

from flask import Response, abort, request

ROOT = Path(__file__).resolve().parent


def protect(app, password, hosts, public_demo=False):
    if not password.isascii() or len(password.strip()) < 32:
        raise ValueError('Set REPLICA_PASSWORD to at least 32 random ASCII characters')
    allowed = {s.strip().lower() for s in hosts.split(',')}
    if any(not re.fullmatch(r'[a-z0-9.-]+', s) for s in allowed):
        raise ValueError('Specify exact hostnames without scheme, path or port')

    def guard():
        if request.path in ('/healthz', '/readyz') and request.method == 'GET':
            if request.path == '/readyz':
                try:
                    with TemporaryFile(dir=ROOT / 'discoveries') as probe:
                        probe.write(b'1')
                        probe.flush()
                except OSError:
                    return 'unavailable', 503
            return 'ok', 200
        if request.host.lower().split(':')[0] not in allowed:
            abort(403)
        public = public_demo and request.endpoint in ('home', 'demo_run', 'demo_asset', 'demo_tool', 'demo_openml')
        auth = request.authorization
        if not public and not (auth and auth.type == 'basic' and auth.username == 'researcher'
                and hmac.compare_digest((auth.password or '').encode(), password.encode())):
            return Response('Sign in required', 401,
                            {'WWW-Authenticate': 'Basic realm="ReplicaAI"'})
        if request.endpoint != 'home' and request.headers.get('Sec-Fetch-Site') == 'cross-site':
            abort(403)
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            if request.headers.get('X-Replica') != '1':
                abort(403)
            origin = request.headers.get('Origin')
            if origin and origin not in ('https://' + request.host, 'http://' + request.host):
                abort(403)

    # Replace only the desktop host gate. Keep all endpoint validation.
    app.extensions['production_guard'] = guard

    @app.after_request
    def headers(response):
        response.headers.update({
            'Cache-Control': 'no-store',
            'X-Content-Type-Options': 'nosniff',
            'X-Frame-Options': 'DENY',
            'Referrer-Policy': 'no-referrer',
            'Content-Security-Policy': "frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
            'X-Robots-Tag': 'noindex, nofollow',
        })
        if request.endpoint == 'demo_asset' and response.status_code == 200 and (
                request.path.endswith(('.whl', '.zip', '.wasm', '/pyodide.js', '/pyodide.asm.js', '/pyodide-lock.json'))):
            response.headers['Cache-Control'] = 'public, max-age=86400'
        return response

    return app


def main():
    from waitress import serve
    from app import app, research
    hosts = (os.getenv('REPLICA_HOSTS') or os.getenv('RENDER_EXTERNAL_HOSTNAME')
             or os.getenv('RAILWAY_PUBLIC_DOMAIN') or 'localhost,127.0.0.1')
    password = os.environ.pop('REPLICA_PASSWORD', '')
    public_demo = os.getenv('REPLICA_PUBLIC_DEMO') == '1'
    if public_demo:
        from app import experiment, lock
        from demo import install
        install(app, experiment, lock)
        app.config['PUBLIC_DEMO'] = True
    protect(app, password, hosts, public_demo)
    app.config['TEMPORARY_STORAGE'] = os.getenv('REPLICA_EPHEMERAL') == '1'
    research.recover()
    serve(app, host='0.0.0.0' if os.getenv('REPLICA_CONTAINER') == '1' else '127.0.0.1',
          port=int(os.getenv('PORT', '8080')), threads=6, connection_limit=64,
          max_request_body_size=12 * 1024**2, expose_tracebacks=False)


if __name__ == '__main__':
    main()
