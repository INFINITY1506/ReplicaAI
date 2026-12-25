import unittest
import vision_runner as v


class VisionTests(unittest.TestCase):
    def test_validation(self):
        for job in ({'task': 'VQA', 'count': True}, {'task': 'Captioning', 'count': 9},
                    {'task': 'VQA', 'count': 8, 'url': 'custom'}, {'task': 'unknown', 'count': 8}):
            with self.assertRaises(ValueError):
                v.validate(job)

    def test_bidirectional(self):
        rows = v.rankings([[1]*5 + [0]*5, [0]*5 + [1]*5])
        self.assertEqual(set(v.metrics('Retrieval', rows).values()), {1})
        rows = v.rankings([[0]*5 + [1]*5, [1]*5 + [0]*5])
        self.assertEqual(v.metrics('Retrieval', rows),
                         {'i2t@1': 0, 'i2t@5': 0, 't2i@1': 0, 't2i@5': 1})
        with self.assertRaises(ValueError):
            v.rankings([[1]])

    def test_caption(self):
        self.assertEqual(v.score('Captioning', 'Cat cat!', ['a cat', 'dog']), 0.5)
        self.assertEqual(v.score('Captioning', '', ['dog']), 0)

    def test_vqa(self):
        self.assertEqual(v.score('VQA', 'Red.', ['red']), 1)
        self.assertEqual(v.score('VQA', 'the red', ['red']), 0)
