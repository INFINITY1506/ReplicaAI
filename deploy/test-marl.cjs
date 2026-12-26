const assert=require('node:assert/strict'),fs=require('node:fs')
const m=require('../marl.js'),{plan}=require('../deep_paper.cjs')
const c={task:'Twin Beacons',algorithm:'QMIX',episodes:4096,seed:17}
assert.deepEqual(plan('PettingZoo Twin Beacons with QMIX, 4,096 episodes, seed 17.',[]),c)
assert.deepEqual(plan('Multi-agent PPO on rock, paper, scissors. 1024 training episodes. Seed 0.', ['--marl','--cpu']),
  {task:'rps_v2',algorithm:'MAPPO',episodes:1024,seed:0})
for(const t of ['QMIX PettingZoo rps_v2','MAPPO vs QMIX','MAPPO with 1000 steps','QMIX with seed -3',
  'MAPPO 64 episodes','QMIX on SMAC','MAPPO simple_spread_v3','PettingZoo 3 agents',
  'QMIX competitive self-play','MAPPO environment: unknown','MAPPO rock paper scissors lizard spock',
  'MAPPO Twin Beacons with 4096 episodes and 100 steps per episode',
  'MAPPO seed 4 seed 5','MAPPO on rps_v2 and Twin Beacons','unrelated'])
  assert.throws(()=>plan(t,['--marl']),undefined,t)
for(const flag of ['--rl','--vla','--cuda','--tune'])assert.throws(()=>plan('MAPPO',['--marl',flag]))
const src=fs.readFileSync('marl_runner.py','utf8')
assert(m.runner(src,c).includes('JOB = json.loads('))
assert(m.notebook(src,c,'torch==2.9.1').cells.at(-1).source.includes('QMIX'))
assert.throws(()=>m.validate({...c,more:1}))
for(const name of ['MAPPO-RPS','MAPPO-Twin','QMIX-Twin'])for(const seed of [42,5042,10042]){
  const r=m.check(require('../marl_pilots/marl-'+name+'-'+seed+'.json'))
  assert.equal(r.config.seed,seed)
  assert.equal(r.config.episodes,4096)
  assert.equal(r.config.task,name.includes('RPS')?'rps_v2':'Twin Beacons')
  assert(name.startsWith(r.config.algorithm))
  const tamper=fn=>{const copy=structuredClone(r);fn(copy);assert.throws(()=>m.check(copy))}
  tamper(x=>x.rows.pop())
  tamper(x=>x.rows[0].rewards[1]++)
  tamper(x=>x.rows[0].actions[2][0]=-1)
  tamper(x=>x.history[0].mean=NaN)
  tamper(x=>x.scores.Random.total++)
  tamper(x=>x.rows[0].start=99)
  if(name.includes('Twin'))tamper(x=>x.rows[0].positions[2][1]++)
  else tamper(x=>x.rows[0].actions[1][1]=2)
}
console.log('Validated nine PettingZoo pilots, paper routing, exports and tamper detection')
