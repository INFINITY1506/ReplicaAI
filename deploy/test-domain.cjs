const m=require('../domain.js'),cli=require('../deep_paper.cjs'),assert=require('node:assert/strict'),fs=require('node:fs')
const paper='Unsupervised domain adaptation with DANN from USPS to MNIST for 6 epochs and seed 79.'
const job={source:'USPS',target:'MNIST',method:'DANN',labels:0,epochs:6,seed:79}
assert.deepEqual(cli.plan(paper,[]),job)
assert.deepEqual(m.plan(paper,['--domain','--run','--cpu']),job)
assert.equal(m.held(job),'Optdigits')
assert.deepEqual(m.names(job),['Source only','DANN'])
assert.equal(m.plan('Feature alignment with Deep CORAL from MNIST → USPS').method,'CORAL')
assert.deepEqual(m.names(m.plan('DANN and CORAL on MNIST -> USPS')),['Source only','DANN','CORAL'])
assert.deepEqual(m.names(m.plan('Transfer learning from USPS to UCI Optdigits by fine-tuning with 20 target labels')),['Source only','Target only','Fine-tune'])
assert.equal(m.plan('Domain shift with USPS as the target and Optdigits as the source').source,'Optdigits')
assert.equal(m.plan('Transfer learning with frozen features from MNIST to USPS, 100 labelled target examples').labels,100)
assert.equal(m.plan('Domain adaptation from Optdigits to USPS with no target labels').labels,0)
assert.equal(m.plan('DANN from MNIST to USPS tested on Optdigits').target,'USPS')
assert.equal(m.infer('Active learning via query by committee').detected,false)
assert.equal(m.infer('BERT transfer learning for sentiment classification').detected,false)
for(const t of ['DANN from SVHN to MNIST','CORAL from MNIST to MNIST','DANN 0 epochs','DANN with 20 target labels',
  'Domain adaptation on CIFAR10','DANN from A to B','Transfer learning from USPS to MNIST with 20 target labels per class',
  'DANN from MNIST to USPS, seed -1','CORAL with 24 epochs and 6 epochs','DANN from MNIST to USPS and USPS to MNIST',
  'DANN on USPS only','Domain adaptation using CNN','Transfer learning from USPS to MNIST by fine-tuning with no target labels',
  'Domain adaptation on Fashion-MNIST to USPS','Other method'])assert.throws(()=>m.plan(t),undefined,t)
assert.throws(()=>cli.plan('Active learning and DANN from USPS to MNIST',[]))
assert.throws(()=>m.plan(paper,['--cuda']))
const src=fs.readFileSync('domain_runner.py','utf8'),deps=fs.readFileSync('requirements-domain.txt','utf8')
assert(m.runner(src,job).includes('JOB = json.loads('))
assert(m.notebook(src,job,deps).cells[2].source.includes('domain-result.json'))
assert.throws(()=>m.runner(src,{...job,seed:'1'}))
let predictions=0
for(const source of ['MNIST','USPS','Optdigits'])for(const target of ['MNIST','USPS','Optdigits']){
  if(source===target)continue
  for(const seed of [42,5042,10042]){
    const r=m.check(JSON.parse(fs.readFileSync('domain_pilots/domain-'+source+'-'+target+'-'+seed+'.json')))
    assert.deepEqual(r.config,{source,target,seed,method:'Compare all',epochs:12,labels:50})
    for(const role of ['source','target','unseen']){
      const pixels=m.bytes(r.images[role],256*500)
      for(const run of Object.values(r.runs)){
        const w=m.weights(run),expected=m.bytes(run.metrics[role].predictions,500)
        for(let i=0;i<500;i++){
          const output=m.predict(pixels.subarray(i*256,i*256+256),w)
          assert.equal(output.label,expected[i],source+' → '+target+' '+seed+' '+role+' '+i)
          assert(output.confidence>=.1&&output.confidence<=1)
          predictions++
        }
      }
    }
    r.runs.DANN.metrics.target.correct++
    assert.throws(()=>m.check(r),/count mismatch/)
    r.runs.DANN.metrics.target.correct--
    r.target_counts[0]++
    assert.throws(()=>m.check(r),/label counts/)
    r.target_counts[0]--
    r.runs.Frozen.weights[0]=r.runs['Fine-tune'].weights[0]
    assert.throws(()=>m.check(r),/Frozen/)
  }
}
assert.equal(predictions,162000)
console.log('Verified',predictions,'cross-domain predictions')
