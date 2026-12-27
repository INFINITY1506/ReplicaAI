const assert=require('node:assert/strict'),fs=require('node:fs')
const cl=require('../continual.js'),{plan}=require('../deep_paper.cjs')
const paper='Experience replay on Split MNIST, 5 tasks, a 128-example buffer, 1,000 training images per task, 3 epochs, 2 cycles, seed 17.'
const config={stream:'Split MNIST',method:'Replay',seed:17,epochs:3,samples:1000,memory:128,
  strength:1000,cycles:2,schedule:'Weakest first'}
assert.deepEqual(plan(paper,[]),config)
const ewc='Elastic weight consolidation on Permuted MNIST with lambda=1e2 and seed 0, fixed order.'
assert.deepEqual(plan(ewc,['--continual','--cpu']),{...config,method:'EWC',stream:'Permuted MNIST',
  seed:0,memory:256,schedule:'Cyclic',strength:100})
assert.equal(plan('Progressive neural networks for continual learning',[]).method,'Progressive')
assert.equal(plan('Split MNIST with EWC and experience replay',[]).method,'Compare all')
assert.equal(cl.infer('We train DQN using experience replay on CartPole').detected,false)
for(const text of ['unrelated','Continual learning on CIFAR-100','EWC 20 tasks','Split MNIST buffer 20',
  'EWC seed -1','EWC 7 epochs','EWC lambda=0','EWC seed 2 seed 3','Split MNIST and Permuted MNIST',
  'Split MNIST with 10 cycles','Continual learning with generative replay','EWC cyclic and weakest first'])
  assert.throws(()=>plan(text,['--continual']),undefined,text)
for(const flag of ['--cuda','--tune','--rl','--marl'])assert.throws(()=>plan(paper,['--continual',flag]))
const src=fs.readFileSync('continual_runner.py','utf8')
assert(cl.runner(src,config).includes('JOB = json.loads('))
assert(cl.notebook(src,config,'torch==2.9.1').cells.at(-1).source.includes('Replay'))
for(const stream of ['Split','Permuted'])for(const order of ['','-Cyclic'])for(const seed of [42,5042,10042]){
  const r=cl.check(require('../continual_pilots/continual-'+stream+order+'-'+seed+'.json'))
  assert.equal(r.config.seed,seed)
  assert.equal(r.config.schedule,order?'Cyclic':'Weakest first')
  assert.equal(r.config.stream,stream+' MNIST')
  assert.equal(r.stages,10)
  const tamper=fn=>{const copy=structuredClone(r);fn(copy);assert.throws(()=>cl.check(copy))}
  tamper(x=>x.runs.EWC.history[1].correct[0]++)
  tamper(x=>x.runs.Replay.history[2].stored++)
  tamper(x=>x.runs.Sequential.history[5].predictions.pop())
  tamper(x=>x.runs.Progressive.history[9].trainable++)
  tamper(x=>x.runs.EWC.scores.accuracy+=.1)
  tamper(x=>x.runs.EWC.history[8].task=7)
}
console.log('Verified 60 continual runs, stage predictions, metrics, schedules and exports')
