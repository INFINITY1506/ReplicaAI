const m=require('../semi.js'),cli=require('../deep_paper.cjs'),assert=require('node:assert/strict'),fs=require('node:fs')
const paper='FixMatch on Fashion-MNIST with 5 labeled examples per class, 4 epochs, threshold 0.9, unlabeled weight 0.5 and seed 67.'
const job={dataset:'Fashion-MNIST',method:'FixMatch',labels:5,epochs:4,threshold:.9,decay:.99,weight:.5,seed:67}
assert.deepEqual(cli.plan(paper,[]),job)
assert.deepEqual(m.plan(paper,['--semi','--run','--cpu']),job)
assert.equal(m.plan('Mean Teacher with consistency regularization and EMA decay .999').decay,.999)
assert.equal(m.plan('FixMatch with pseudo-labeling and 95% confidence').method,'FixMatch')
assert.equal(m.plan('Pseudo-labeling with 1,000 labeled images on MNIST').labels,100)
assert.equal(m.plan('Consistency regularization with 1 label per class').labels,1)
assert.equal(m.plan('semi-supervised learning with 100 labelled samples').labels,10)
assert.equal(m.plan('Mean Teacher with 50 labeled images').labels,5)
assert.equal(m.infer('Self-supervised learning on MNIST').detected,false)
for(const t of ['FixMatch on CIFAR-10','FixMatch and Mean Teacher','Mean Teacher threshold .9','FixMatch seed -1',
  'Pseudo-labeling with 3 labels per class','FixMatch on Fashion-MNIST and MNIST','FixMatch with 10% labeled data',
  'FixMatch with 10 labeled images and 50 labeled images','Mean Teacher with 2000 unlabeled images','other'])
  assert.throws(()=>m.plan(t),undefined,t)
assert.throws(()=>cli.plan('Federated learning with FixMatch',[]))
assert.throws(()=>m.plan(paper,['--cuda']))
const src=fs.readFileSync('semi_runner.py','utf8'),deps=fs.readFileSync('requirements-semi.txt','utf8')
assert(m.runner(src,job).includes('JOB = json.loads('))
assert.equal(m.notebook(src,job,deps).cells.length,3)
const files=fs.readdirSync('semi_pilots')
assert.equal(files.length,18)
let predictions=0
for(const file of files){
  const r=m.check(JSON.parse(fs.readFileSync('semi_pilots/'+file)),true)
  assert.equal(file,'semi-'+r.config.dataset+'-'+r.config.labels+'-'+r.config.seed+'.json')
  predictions+=Object.keys(r.runs).length*300
  const v=r.runs.FixMatch
  v.predictions[0][0]=(v.predictions[0][0]+1)%10
  assert.throws(()=>m.check(r,true),/prediction/)
  v.history[0].cuts[1]=[4097,0]
  assert.throws(()=>m.check(r),/threshold/)
}
assert.equal(predictions,27000)
console.log('Verified',predictions,'checkpoint predictions')
