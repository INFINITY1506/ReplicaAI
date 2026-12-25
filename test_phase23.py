import json
from pathlib import Path
import unittest
import wave
import speech_runner as s

ROOT = Path(__file__).parent / 'speech_pilots'


class Speech(unittest.TestCase):
    def test_words(self):
        self.assertEqual(s.words("Don’t STOP! 12."), ["don't", "stop", "12"])
        self.assertEqual(s.edits('a b','b a')['substitutions'],2)
        self.assertEqual(s.edits('two words','')['deletions'],2)
        self.assertRaises(ValueError,s.edits,'','test')
        self.assertRaises(ValueError,s.edits,'test','a '*513)

    def test_corpus(self):
        rows=[dict(reference='one',prediction='one two three four'),dict(reference='a b c d',prediction='a b c d')]
        self.assertEqual(s.score(rows,False)['wer'],.6)
        self.assertEqual(s.score(rows[:1],False)['wer'],3)
        self.assertEqual(s.score([dict(reference='_unknown_',prediction='_silence_')],True)['matrix'][11][10],1)

    def test_options(self):
        c=dict(model='Whisper Base',split='clean',count=16,seed=42)
        for change in [dict(split='ks'),dict(model='Wav2Vec2 KS'),dict(seed=False),dict(count=0),dict(extra=True)]:
            self.assertRaises(ValueError,s.validate,{**c,**change})

    def test_matched_pilots(self):
        seen={}
        files=list(ROOT.glob('*.json'))
        self.assertEqual(len(files),7)
        for file in files:
            r=json.loads(file.read_bytes())
            c=s.validate(r['config'])
            rows=r['rows']
            self.assertEqual(len(rows),c['count'])
            ids=[(x['id'],x['seconds'],x['reference']) for x in rows]
            self.assertEqual(ids,seen.setdefault(c['split'],ids))
            self.assertEqual((r['checkpoint'],r['revision']),s.MODELS[c['model']])
            for k,v in s.score(rows,c['split']=='ks').items():
                self.assertEqual(v,r['metrics'][k])
        samples=list(ROOT.glob('*.wav'))
        self.assertEqual(len(samples),19)
        for f in samples:
            _,split,i=f.stem.split('-')
            with wave.open(str(f)) as audio:
                self.assertEqual((audio.getframerate(),audio.getnchannels(),audio.getsampwidth()),(16000,1,2))
                self.assertEqual(audio.getnframes()/16000,seen[split][int(i)][1])
