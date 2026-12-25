import json
from pathlib import Path
import unittest
import detection_runner as d


class Detection(unittest.TestCase):
    def test_job(self):
        c=dict(model='SAM',task='prompt',count=32)
        for change in [dict(task='boxes'),dict(count=True),dict(model='YOLOv8'),dict(count=0),dict(url='x')]:
            self.assertRaises(ValueError,d.validate,{**c,**change})
        self.assertEqual(d.xyxy([1,2,3,4]),[1,2,4,6])

    def test_matching(self):
        root=Path(__file__).parent/'detection_pilots'
        seen=[]
        for model,checkpoint in d.MODELS.items():
            r=json.loads((root/(model.replace(' ','')+'.json')).read_bytes())
            self.assertEqual(d.validate(r['config'])['model'],model)
            self.assertEqual(tuple(r['checkpoint']),checkpoint)
            self.assertEqual(r['source'],d.SHA)
            self.assertEqual(len(r['rows']),32)
            seen.append([(x['sha256'],x['id'],[(t['label'],t['box']) for t in x['truth']]) for x in r['rows']])
            if model=='SAM':
                ratios=[p['intersection']/p['union'] for x in r['rows'] for p in x['predictions']]
                self.assertEqual(len(ratios),221)
                self.assertAlmostEqual(sum(ratios)/len(ratios),r['metrics']['meanIoU'])
            else:
                for score in r['metrics'].values():
                    self.assertEqual(len(score['evidence']),48)
                    self.assertEqual(sum(e['total'] for e in score['evidence']),221)
        self.assertTrue(all(s==seen[0] for s in seen))

    def test_pixel_masks(self):
        root=Path(__file__).parent/'detection_pilots'
        for model in ('MaskR-CNN','SAM'):
            for row in json.loads((root/(model+'.json')).read_bytes())['rows']:
                for obj in row['truth']+row['predictions']:
                    mask=obj['mask']
                    self.assertEqual(len(mask)%2,0)
                    self.assertEqual(mask,sorted(set(mask)))
                    self.assertTrue(all(0<=i<=96*96 for i in mask))
