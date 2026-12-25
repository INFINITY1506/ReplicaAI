const assert=require('node:assert/strict')
const fs=require('node:fs')
const api=require('../rl.js')
const {plan}=require('../deep_paper.cjs')
const methods='PPO on CartPole-v1, 16,384 steps, seed 42, 3 training seeds, 10 evaluation episodes, learning rate 3e-4, gamma .99. Mean return was 440.'
const c=plan(methods,[])
assert.deepEqual(c,{algorithm:'PPO',env:'CartPole-v1',seed:42,steps:16384,runs:3,episodes:10,lr:.0003,gamma:.99,target:440})
assert.equal(plan('Soft Actor-Critic on Pendulum-v1, 8k steps, 1 run',['--rl']).runs,1)
assert.equal(plan('DQN on Acrobot-v1 with 1e5 timesteps and learning rate .001.',[]).steps,100000)
assert.equal(api.steps({...c,steps:1000}),1024)
assert.equal(plan('PPO on MountainCarContinuous-v0',[]).env,'MountainCarContinuous-v0')
for(const bad of ['PPO on CartPole-v0','SAC on CartPole-v1','DQN Pendulum-v1','PPO and DQN on CartPole','PPO CartPole 1M steps','DQN on arbitrary-v1','PPO CartPole with seed 42 and seed 51']){
  assert.throws(()=>plan(bad,['--rl']))
}
for(const a of ['PPO','DQN','SAC']){
  const r=require('../rl_pilots/'+a+'/rl-result.json')
  assert.deepEqual(api.check(r),r.summary)
  for(const mutate of [x=>x.summary.mean++,x=>x.trials[1].steps++,x=>x.trace.pop(),x=>x.baseline.episodes.pop(),x=>x.trials[0].evaluation.episodes[0].reward++]){
    const bad=structuredClone(r)
    mutate(bad)
    assert.throws(()=>api.check(bad))
  }
}
const src=fs.readFileSync('rl_runner.py','utf8')
assert.ok(api.notebook(src,c).cells[2].source.includes('make_archive'))
assert.throws(()=>api.runner(src,{...c,extra:'arbitrary'}))
