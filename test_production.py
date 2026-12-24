import secrets
import unittest
from flask import Flask
from production import protect


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__)
        self.credentials = ('researcher', secrets.token_urlsafe(32))
        protect(app, self.credentials[1], 'localhost')
        app.before_request(app.extensions['production_guard'])
        app.add_url_rule('/', 'sample', lambda: 'private', methods=['GET', 'POST'])
        self.http = app.test_client()

    def test_no_default_credentials(self):
        with self.assertRaises(ValueError):
            protect(Flask(__name__), '', 'localhost')

    def test_private(self):
        self.assertEqual(self.http.get('/').status_code, 401)
        self.assertEqual(self.http.get('/', auth=('researcher', 'wrong')).status_code, 401)
        self.assertEqual(self.http.get('/', base_url='http://unlisted.example', auth=self.credentials).status_code, 403)
        response = self.http.get('/', auth=self.credentials)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['Cache-Control'], 'no-store')

    def test_write(self):
        for headers in [{}, {'X-Replica': '1', 'Origin': 'https://elsewhere.example'}]:
            self.assertEqual(self.http.post('/', auth=self.credentials, headers=headers).status_code, 403)
        self.assertEqual(self.http.post('/', auth=self.credentials, headers={'X-Replica': '1'}).status_code, 200)

    def test_probes(self):
        for path in ['/healthz', '/readyz']:
            self.assertEqual(self.http.get(path).data, b'ok')
