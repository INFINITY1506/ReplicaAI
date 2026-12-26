const fs=require('node:fs'),assert=require('node:assert/strict')
const lab=require('../robotics.js'),{plan}=require('../deep_paper.cjs')
assert.deepEqual(plan('Behavior cloning for FetchPickAndPlace-v4 on 32 expert demonstrations. 16 test episodes, seed 27.',[]),
  {environment:'FetchPickAndPlace-v4',algorithm:'BC',demos:32,episodes:16,seed:27})
assert.equal(plan('MuJoCo FetchPush-v4 and DAgger',['--cpu']).algorithm,'DAgger')
assert.equal(plan('Compare BC and DAgger in FetchPush-v4',[]).algorithm,'Compare')
assert.equal(plan('Imitation learning for pick-and-place',[]).environment,'FetchPickAndPlace-v4')
for(const t of ['PPO for FetchPush','FetchPush-v2','FetchPush and FetchPickAndPlace','GAIL imitation learning','FetchReach','FetchPush 50 demonstrations','BC for FetchPush 20 epochs','FetchPush 64 episodes 16 episodes','unrelated']){
  assert.throws(()=>plan(t,['--robotics']),undefined,t)
}
assert.throws(()=>plan('FetchPush',['--cuda']))
assert.throws(()=>plan('FetchPush',['--robotics','--rl']))
const files=fs.readdirSync('robotics_pilots')
assert.equal(files.length,6)
for(const f of files){
  const report=lab.check(require('../robotics_pilots/'+f))
  const nb=lab.notebook(fs.readFileSync('robotics_runner.py','utf8'),report.config)
  assert.ok(nb.cells.at(-1).source.includes('JOB = json.loads'))
  if(f==='FetchPush-v4.json')for(const mutate of [
    x=>x.config.episodes=16,x=>x.seeds.test[0]=42,x=>x.metrics.BC.success=0,
    x=>x.rows[0].traces.BC.pop(),x=>x.rows[0].traces.DAgger[0][1]=1,
    x=>x.rows[2].traces.BC[50][2]=Infinity,x=>x.rows[0].traces.Random[4][17]=0,
    x=>x.rows[0].goal=[0,0,0],x=>x.history.pop()
  ]){
    const bad=structuredClone(report)
    mutate(bad)
    assert.throws(()=>lab.check(bad))
  }
}
console.log('Robotics planning, score, replay and export checks passed')
