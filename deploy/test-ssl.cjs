const m=require('../ssl.js'),cli=require('../deep_paper.cjs'),assert=require('node:assert/strict'),fs=require('node:fs')
const paper='MoCo on Fashion-MNIST, light augmentation, 4 epochs, batch size 64, queue size 256, momentum 0.9, temperature 0.1, seed 67.'
const job={dataset:'Fashion-MNIST',method:'MoCo',augmentation:'Light',epochs:4,batch:64,queue:256,momentum:.9,temperature:.1,seed:67}
assert.deepEqual(cli.plan(paper,[]),job)
assert.deepEqual(m.plan(paper,['--ssl','--run','--cpu']),job)
assert.equal(m.plan('Bootstrap your own latent on MNIST').method,'BYOL')
assert.equal(m.plan('Self-supervised representation learning on MNIST').method,'Compare all')
assert.equal(m.plan('Momentum Contrast with queue length 1,024').queue,1024)
assert.equal(m.plan('SimCLR with temperature 0.07').temperature,.07)
assert.equal(m.plan('SimCLR vs MoCo and BYOL').method,'Compare all')
assert.equal(m.infer('few shot image classification with MAML').detected,false)
for(const t of ['SimCLR on CIFAR-10','BYOL on ResNet50','BYOL seed -1','SimCLR momentum .9','MoCo with queue 32',
  'SimCLR on MNIST and Fashion-MNIST','MoCo batch 64 and batch 128','BYOL with temperature .2',
  'SimCLR 50 labels per class','SimCLR with BYOL','SimCLR v2','other method'])assert.throws(()=>m.plan(t),undefined,t)
assert.throws(()=>cli.plan('Federated learning with SimCLR',[]))
assert.throws(()=>m.plan(paper,['--cuda']))
const src=fs.readFileSync('ssl_runner.py','utf8'),deps=fs.readFileSync('requirements-ssl.txt','utf8')
assert(m.runner(src,job).includes('JOB = json.loads('))
assert.equal(m.notebook(src,job,deps).cells.length,3)
const files=fs.readdirSync('ssl_pilots')
assert.equal(files.length,12)
let count=0
for(const file of files){
  const r=m.check(JSON.parse(fs.readFileSync('ssl_pilots/'+file)))
  assert.equal(file,'ssl-'+r.config.dataset+'-'+r.config.augmentation+'-'+r.config.seed+'.json')
  for(const [name,run] of Object.entries(r.runs)){
    const g=m.gallery(r,name)
    for(const p of run.probes){
      const w=m.linear(p)
      assert.deepEqual(g.features.map(x=>m.predict(x,w)),p.gallery)
      count+=g.features.length
      const q=m.explore(g,0,0,false,p),modified=m.explore(g,0,2,true,p)
      assert.equal(q.pred,p.gallery[0])
      assert(Math.abs(q.same-1)<1e-6)
      assert.notDeepEqual(q.pixels,modified.pixels)
      assert.equal(q.neighbors.length,5)
      assert(q.neighbors.every((v,i)=>v.i!==0&&(!i||v.score<=q.neighbors[i-1].score)))
    }
  }
  r.runs.MoCo.probes[0].correct++
  assert.throws(()=>m.check(r),/accuracy/)
}
assert.equal(count,11520)
console.log('Verified',count,'frozen linear predictions')
