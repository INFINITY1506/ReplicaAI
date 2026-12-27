const assert=require('node:assert/strict')
const fs=require('node:fs'),m=require('../meta.js'),cli=require('../deep_paper.cjs')
const paper='MAML trained on Fashion-MNIST and evaluated on MNIST, 3-way 1-shot, 100 outer updates, 5 inner steps, 20 test episodes, seed 67.'
const job={source:'Fashion-MNIST',method:'MAML',ways:3,shots:1,updates:100,steps:5,episodes:20,seed:67}
assert.deepEqual(cli.plan(paper,[]),job)
assert.deepEqual(m.plan(paper,['--meta','--cpu','--run']),job)
assert.equal(m.plan('Reptile from MNIST to Fashion-MNIST, five-way one-shot').source,'MNIST')
assert.equal(m.plan('Reptile on MNIST, five-way one-shot').shots,1)
assert.equal(m.plan('Prototypical Networks, 5 examples per class').method,'ProtoNet')
assert.equal(m.plan('MAML, Reptile and ProtoNets for few-shot learning').method,'Compare all')
assert.equal(m.infer('Fine tune BERT using few-shot prompting').detected,false)
for(const text of ['MAML on Omniglot','MAML 10-way','Reptile 5-shot and 1-shot','MAML 100 training episodes',
  'MAML, 5 queries per class','MAML and Reptile','MAML on Fashion-MNIST and MNIST','MAML seed -1','first-order MAML','unknown'])
  assert.throws(()=>m.plan(text),undefined,text)
assert.throws(()=>cli.plan('Federated learning with MAML',[]))
assert.throws(()=>m.plan(paper,['--cuda']))
const src=fs.readFileSync('meta_runner.py','utf8'),deps=fs.readFileSync('requirements-meta.txt','utf8')
assert(m.runner(src,job).includes('JOB = json.loads('))
assert.equal(m.notebook(src,job,deps).cells.length,3)
let count=0
const files=fs.readdirSync('meta_pilots')
assert.equal(files.length,12)
for(const f of files){
  const r=m.check(JSON.parse(fs.readFileSync('meta_pilots/'+f)))
  assert.equal(f,'meta-'+r.config.source+'-'+r.config.shots+'-'+r.config.seed+'.json')
  for(const d of r.domains){
    for(const [name,rows] of Object.entries(d.runs)){
      for(const row of rows){
        const predictions=m.adapt(r,d,name,row.step||0)
        assert.deepEqual(predictions,row.first)
        count+=predictions.length
      }
    }
    if(r.config.shots===5){
      const a=m.adapt(r,d,'MAML',3,1)
      assert.notDeepEqual(a,d.runs.MAML[3].first)
    }
  }
  const v=r.domains[0].runs.MAML[0]
  v.accuracy+=.01
  assert.throws(()=>m.check(r),/accuracy/)
}
assert.equal(count,24000)
console.log('Matched',count,'browser predictions against PyTorch')
