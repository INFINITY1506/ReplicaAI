const assert=require('node:assert/strict')
const fs=require('node:fs')
const lab=require('../vla.js'),{plan}=require('../deep_paper.cjs')
const diff='Language-guided diffusion policy on FetchPickAndPlace-v4. 192 scripted demonstrations, 16 paired scenes, seed 42.'
const spatial='OpenVLA-7B on LIBERO-Spatial task 0, 5 episodes, seed 42.'
const fetchJob={policy:'Diffusion',demos:192,scenes:16,seed:42}
const openJob={policy:'OpenVLA',task:0,episodes:5,seed:42}
assert.deepEqual(plan(diff,[]),fetchJob)
assert.deepEqual(plan(spatial,[]),openJob)
assert.equal(plan('OpenVLA '+lab.instructions[8]+', 1 episode',['--vla','--cuda']).task,8)
assert.equal(plan('Diffusion policies. 32 demos. 4 paired scenes.',['--vla','--cpu']).scenes,4)
assert.equal(plan('MuJoCo behavior cloning on FetchPickAndPlace-v4',[]).algorithm,'BC')
assert.equal(lab.infer('Stable Diffusion for text-to-image generation').detected,false)
for(const [t,flag] of [[diff,'--cuda'],[spatial,'--cpu'],[diff,'--robotics'],[diff,'--tune'],
  [spatial,'--vision'],[diff,'--diffusion']])assert.throws(()=>plan(t,['--vla',flag]))
for(const t of ['OpenVLA on LIBERO-Goal','OpenVLA task 10','OpenVLA task 2 task 3','OpenVLA seed -1',
  'OpenVLA, 500 episodes','OpenVLA on FetchPush','Compare OpenVLA and diffusion policy',
  'Diffusion Policy for Push-T','Diffusion policy with 8 demonstrations','Diffusion policy with 20 epochs',
  'Diffusion policy with 31 paired scenes','Diffusion policy on LIBERO-Spatial','Other paper']){
  assert.throws(()=>plan(t,['--vla']),undefined,t)
}
const src=fs.readFileSync('vla_runner.py','utf8')
for(const c of [fetchJob,openJob]){
  const py=lab.runner(src,c)
  assert.ok(py.includes('JOB = json.loads(')&&!py.includes('JOB = None'))
  const nb=lab.notebook(src,c)
  assert.equal(nb.nbformat,4)
  assert.equal(nb.cells[1].source.includes('hf-libero'),c.policy==='OpenVLA')
  assert.ok(nb.cells[2].source.includes('vla_runner.py'))
}
function mutations(r,cases){
  cases.forEach(mutate=>{
    const x=structuredClone(r)
    mutate(x)
    assert.throws(()=>lab.check(x),undefined,mutate.toString())
  })
}
for(const seed of [42,5042,10042]){
  const r=lab.check(require('../vla_pilots/vla-fetch-'+seed+'.json'))
  assert.deepEqual(r.config,{...fetchJob,seed})
  if(seed===42)mutations(r,[
    x=>x.config.seed++,x=>x.rows[0].guided[1].trace[0][1]=0,x=>x.rows[0].targets.reverse(),
    x=>x.rows[1].noRGB[0].actions[0][1]=NaN,x=>x.metrics.guided.pairs++,x=>x.rows[0].overview='https://bad',
    x=>x.rows[0].guided[0].shots.pop(),x=>x.metrics.noText.gap=0,x=>x.instructions.reverse()
  ])
}
const r=lab.check(require('../vla_pilots/vla-spatial.json'))
assert.deepEqual(r.config,openJob)
mutations(r,[
  x=>x.revision='unverified',x=>x.rows[0].tokens[0][0]=0,x=>x.rows[0].actions[0][6]*=-1,
  x=>x.rows[0].state++,x=>x.rows[0].positions.pop(),x=>x.rows[0].shots[1][0]++,x=>x.instruction='other',
  x=>x.rows[0].success=!x.rows[0].success
])
console.log('VLA routing, reports, action token decoding and exports passed')
