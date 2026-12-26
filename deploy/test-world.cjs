const assert=require('node:assert/strict'),fs=require('node:fs')
const w=require('../world.js'),{plan}=require('../deep_paper.cjs')
const paper='DreamerV3 world model on Bounce with 3,000 gradient updates, seed 42, planning horizon 3.'
assert.deepEqual(plan(paper,[]),{task:'Bounce',updates:3000,horizon:3,seed:42})
assert.deepEqual(plan('RSSM video prediction on Catch. Seed 5, 50 updates and planning horizon 2.', ['--world','--cpu']),
  {task:'Catch',updates:50,seed:5,horizon:2})
for(const text of ['unrelated','DreamerV3 for Atari','DreamerV3 with 4 epochs','DreamerV3 seed -1',
  'World model on Catch and Bounce','RSSM with 100 updates','DreamerV3 horizon 6','DreamerV3 seed 2 seed 3',
  'MuZero world model','World model on CartPole-v1'])assert.throws(()=>plan(text,['--world']),undefined,text)
for(const flag of ['--cuda','--rl','--video','--vla','--tune'])assert.throws(()=>plan(paper,['--world',flag]))
for(const task of ['Catch','Bounce'])for(const seed of [42,5042,10042]){
  const report=w.check(require('../world_pilots/world-'+task+'-'+seed+'.json'))
  assert.equal(report.config.seed,seed)
  assert.equal(report.config.task,task)
  if(seed===42)for(const mutate of [
    r=>r.rows[0].runs.Planner.scores[0].pop(),
    r=>r.rows[0].runs.Planner.actions[0]=4,
    r=>r.rows[0].forecasts[0].frames.reverse(),
    r=>r.rows[1].forecasts[2].codes[0][0]=9,
    r=>r.rows[2].start[0]++,r=>r.scores.Actor.mean++,
    r=>r.scores.video.mse[0]=0,r=>r.revision='other',
    r=>r.rows[0].forecasts[0].predicted[1]='https://invalid',
    r=>r.rows.pop(),r=>r.history.pop(),r=>r.config.horizon=1
  ]){
    const x=structuredClone(report);mutate(x)
    assert.throws(()=>w.check(x),undefined,mutate.toString())
  }
}
const code=fs.readFileSync('world_runner.py','utf8'),deps=fs.readFileSync('requirements-world.txt','utf8')
const cfg=w.plan(paper),script=w.runner(code,cfg)
assert.ok(!script.includes('JOB = None')&&script.includes('JOB = json.loads('))
const nb=w.notebook(code,cfg,deps)
assert.equal(nb.nbformat,4)
assert.ok(nb.cells[1].source.includes('jax[cpu]')&&nb.cells[2].source.includes('world_runner.py'))
console.log('World model planning, simulation, video scoring and exports passed')
