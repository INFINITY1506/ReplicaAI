const assert=require('node:assert/strict'),fs=require('node:fs')
const v=require('../video.js'),{plan}=require('../deep_paper.cjs')
assert.deepEqual(plan('TimeSformer action recognition 8 frames 5 temporal windows 12 clips',[]),{model:'TimeSformer',count:12,windows:5})
assert.equal(plan('VideoMAE 1 window',[]).windows,1)
assert.equal(plan('Video classification on Kinetics-400',[]).count,40)
for(const t of ['VideoMAE vs TimeSformer','TimeSformer 16 frames','VideoMAE on UCF101','VideoMAE 2 windows','TimeSformer 5 windows and 3 windows','VideoMAE-large','unrelated'])assert.throws(()=>plan(t,['--video']))
assert.throws(()=>plan('TimeSformer',['--tune']))
for(const model of ['VideoMAE','TimeSformer']){
  const r=v.check(require('../video_pilots/'+model+'.json'))
  const notebook=v.notebook(fs.readFileSync('video_runner.py','utf8'),r.config)
  assert.ok(notebook.cells.at(-1).source.includes('JOB = json.loads'))
  for(const change of [x=>x.revision='main',x=>x.metrics.top1=0,x=>x.labels.reverse(),x=>x.rows[0].timestamps[0][0]=99,x=>x.rows[0].probabilities[1][0]=-1,x=>x.rows[1].id=x.rows[0].id]){
    const bad=structuredClone(r)
    change(bad)
    assert.throws(()=>v.check(bad))
  }
  const local={...r,source:null,rows:[{...r.rows[0],id:'local',reference:null}],metrics:null}
  assert.equal(v.check(local).metrics,null)
}
console.log('Video planning, sampling metadata, probability and score checks passed')
