const assert=require('node:assert/strict'),fs=require('node:fs')
const s=require('../speech.js'),{plan}=require('../deep_paper.cjs')
assert.deepEqual(plan('Whisper-base.en LibriSpeech test-other 16 clips seed 9',[]),{model:'Whisper Base',count:16,split:'other',seed:9})
assert.equal(plan('Speech Commands keyword spotting',[]).count,3081)
assert.equal(plan('wav2vec 2.0 ASR',[]).model,'Wav2Vec2')
for(const text of ['whisper and wav2vec2','whisper large','ASR 17 clips','ASR test-clean test-other','unrelated'])assert.throws(()=>plan(text,['--speech']))
assert.throws(()=>plan('ASR',['--tune']))
assert.equal(s.edits('Can’t stop','CAN\'T STOP!').wer,0)
assert.equal(s.edits('a b','b a').substitutions,2)
assert.equal(s.edits('one','one two three').wer,2)
assert.throws(()=>s.edits('','a'))
for(const f of fs.readdirSync('speech_pilots').filter(x=>x.endsWith('.json'))){
  const r=s.check(require('../speech_pilots/'+f))
  const nb=s.notebook(fs.readFileSync('speech_runner.py','utf8'),r.config)
  assert.ok(nb.cells.at(-1).source.includes('JOB = json.loads'))
  const bad=structuredClone(r)
  bad.rows[0].id=bad.rows[1].id
  assert.throws(()=>s.check(bad))
  assert.throws(()=>s.check({...r,revision:'main'}))
  assert.throws(()=>s.check({...r,metrics:{...r.metrics,[r.config.split==='ks'?'accuracy':'wer']:1}}))
  const local={...r,source:null,rows:[{...r.rows[0],id:'local',reference:null}],metrics:null}
  assert.equal(s.check(local).metrics,null)
}
console.log('Speech planner, exports and scores passed')
