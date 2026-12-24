import json
import unittest
from unittest.mock import patch

from flask import Flask
import openml_data
import replay


class DatasetDiscovery(unittest.TestCase):
    def setUp(self):
        app=Flask(__name__)
        app.add_url_rule('/<kind>/<key>',view_func=openml_data.serve)
        self.client=app.test_client()
        self.arff=b"""% Example
@relation sample
@attribute 'body mass' REAL
@attribute code {0,1}
@attribute species {A,B}
@data
1,0,A
2,1,B
?,0,A
4,1,B
"""

    def test_arff_types_and_missing(self):
        meta=replay.describe(self.arff,{'format':'arff'})
        self.assertEqual(meta['columns'][0]['name'],'body mass')
        self.assertEqual(meta['columns'][0]['missing'],1)
        self.assertFalse(meta['columns'][1]['numeric'])
        with self.assertRaisesRegex(ValueError,'Sparse'):
            replay.describe(self.arff+b'{0 1}',{'format':'arff'})

    @patch('openml_data.fetch')
    def test_invalid_routes(self,fetch):
        for path in ['/url/example.org','/file/12x','/id/-1','/name/invalid:443']:
            self.assertEqual(self.client.get(path).status_code,400)
        fetch.assert_not_called()

    @patch('openml_data.fetch')
    def test_public_only(self,fetch):
        record=dict(id='61',visibility='private',status='active',format='ARFF')
        fetch.return_value=json.dumps(dict(data_set_description=record)).encode()
        self.assertEqual(self.client.get('/file/61').status_code,404)
        self.assertEqual(fetch.call_count,1)
        record.update(visibility='public',url='https://invalid.example')
        fetch.side_effect=[json.dumps(dict(data_set_description=record)).encode(),self.arff]
        response=self.client.get('/file/61')
        self.assertEqual(response.data,self.arff)
        self.assertEqual(fetch.call_args.args[0],'/s3/datasets/0000/0061/dataset_61.arff')

    @patch('openml_data.requests.get')
    def test_redirects_and_size(self,get):
        remote=get.return_value.__enter__.return_value
        remote.status_code=302
        self.assertEqual(self.client.get('/id/61').status_code,502)
        self.assertFalse(get.call_args.kwargs['allow_redirects'])
        remote.status_code=200
        remote.headers={}
        remote.iter_content.return_value=[b'a'*2000001]
        self.assertEqual(self.client.get('/id/61').status_code,413)
