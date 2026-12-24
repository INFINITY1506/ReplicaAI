import unittest
from audit_release import audit, paired


class ReleaseTests(unittest.TestCase):
    def test_archived_study(self):
        self.assertEqual(audit()['primary']['outcome'], 'Inconclusive')

    def test_interval_tampering(self):
        with self.assertRaisesRegex(ValueError, 'paired bootstrap'):
            paired([{'rankings': {'Candidate': [1], 'Reranked': [2]}, 'gold': [1]}],
                   {'n': 1, 'ci': [0, 0]})
