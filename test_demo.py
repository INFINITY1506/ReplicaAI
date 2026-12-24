import secrets
import unittest
from threading import Lock

from flask import Flask

from app import experiment
from demo import install
from production import protect


class PublicDemoTests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__)
        self.lock = Lock()
        install(app, experiment, self.lock)
        app.add_url_rule('/', 'home', lambda: 'demo')
        app.add_url_rule('/workspace', 'workspace', lambda: 'private')
        self.auth = ('researcher', secrets.token_hex(24))
        protect(app, self.auth[1], 'localhost', public_demo=True)
        app.before_request(app.extensions['production_guard'])
        self.client = app.test_client()
        self.settings = dict(dataset='Iris', model='KNN', protocol='Leave one out',
                             target=95.33, param=1, seed=42, scale='Raw')

    def post(self, **extra):
        return self.client.post('/demo/run', json={**self.settings, **extra},
                                headers={'X-Replica': '1'})

    def test_public_scope(self):
        self.assertEqual(self.client.get('/', headers={'Sec-Fetch-Site': 'cross-site'}).status_code, 200)
        for path in ['/workspace', '/discovery/library', '/research', '/gpu', '/reader.js']:
            self.assertEqual(self.client.get(path).status_code, 401)
        self.assertEqual(self.client.get('/workspace', auth=self.auth).data, b'private')
        self.assertEqual(self.client.post('/run').status_code, 401)

    def test_limits(self):
        for fields in [dict(dataset='Digits'), dict(model='Decision tree'), dict(seed=-1),
                       dict(param=0), dict(target=110), dict(paper='abc'), dict(model=[])]:
            self.assertEqual(self.post(**fields).status_code, 400)
        self.assertEqual(self.post(model='a' * 2049).status_code, 413)
        self.assertEqual(self.client.post('/demo/run', json=self.settings).status_code, 403)
        with self.lock:
            self.assertEqual(self.post().status_code, 429)

    def test_real_run(self):
        result = self.post().get_json()
        self.assertEqual((result['correct'], result['tested']), (144, 150))
        wine = self.post(dataset='Wine', model='Gaussian NB', protocol='5 folds')
        self.assertIn(wine.status_code, [200, 429])
