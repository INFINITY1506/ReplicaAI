const assert=require('node:assert/strict'),fs=require('node:fs')
const f=require('../federated.js'),{plan}=require('../deep_paper.cjs')
const paper='FedProx on non-IID Fashion-MNIST using 50 clients, 10 communication rounds, 1 local epoch, mu = 0.1 and seed 17. Differential privacy with clip norm 0.5 and noise multiplier 2. INT8.'
const c={dataset:'Fashion-MNIST',partition:'Non-IID',method:'FedProx',clients:50,rounds:10,
  epochs:1,seed:17,mu:.1,encoding:'INT8',privacy:'Gaussian DP',clip:.5,noise:2}
assert.deepEqual(plan(paper,[]),c)
assert.deepEqual(plan(paper,['--federated','--cpu']),c)
assert.equal(plan('Decentralized training on MNIST with 100 clients',[]).method,'Ring')
assert.equal(plan('FedAvg on IID MNIST',[]).partition,'IID')
assert.equal(plan('FedAvg clipping only',[]).privacy,'Clip only')
assert.equal(plan('FedAvg and FedProx on non-IID MNIST',[]).method,'Compare all')
assert.equal(f.infer('Experience replay on Split MNIST').detected,false)
assert.equal(f.bytes('INT8',100,12),4737600)
assert.equal(f.bytes('FP32',100,12),18912000)
assert(Math.abs(f.epsilon(12,3)-6.2075271208970335)<1e-10)
for(const bad of ['unrelated','FedAvg on CIFAR-10','FedProx seed -1','FedAvg 40 clients','FedAvg 7 rounds',
  'Federated learning with 100 clients and 20 clients','FedAvg with DP-SGD','FedAvg on MNIST and Fashion-MNIST',
  'FedProx on IID and non-IID MNIST','FedAvg epsilon=2','Ring gossip with differential privacy','FedAvg secure aggregation',
  'FedProx local differential privacy','FedAvg with Gaussian DP noise multiplier 0','FedAvg partial participation'])
  assert.throws(()=>plan(bad,['--federated']),undefined,bad)
for(const flag of ['--cuda','--continual','--marl','--tune'])assert.throws(()=>plan(paper,['--federated',flag]))
const src=fs.readFileSync('federated_runner.py','utf8')
assert(f.runner(src,c).includes('JOB = json.loads('))
assert(f.notebook(src,c,'torch==2.9.1').cells.at(-1).source.includes('FedProx'))
for(const dataset of ['MNIST','Fashion-MNIST'])for(const part of ['IID','Non-IID'])for(const seed of [42,5042,10042]){
  const r=f.check(require('../federated_pilots/federated-'+dataset+'-'+part+'-'+seed+'.json'))
  assert.equal(r.config.seed,seed)
  assert.equal(r.config.dataset,dataset)
  assert.equal(r.config.partition,part)
  assert.equal(r.runs.length,8)
  const tamper=fn=>{const copy=structuredClone(r);fn(copy);assert.throws(()=>f.check(copy))}
  tamper(x=>x.layout[0][1]++)
  tamper(x=>x.runs[4].history[0].peer++)
  tamper(x=>x.runs[2].history[1].perModel[0]++)
  tamper(x=>x.runs[3].history[2].accuracy=.123456)
  tamper(x=>x.runs[7].history[1].epsilon=0)
  tamper(x=>x.runs[6].history[1].epsilon=1)
  tamper(x=>x.runs[0].history.pop())
}
console.log('Verified 96 federated runs, payloads, privacy accounting and exports')
