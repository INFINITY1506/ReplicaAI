const m=require('../active.js'),cli=require('../deep_paper.cjs'),assert=require('node:assert/strict'),fs=require('node:fs')
const paper='Query by committee on Fashion-MNIST with 25 initial labels, 10 queries per round, 5 rounds, committee size 5 and seed 67.'
const job={dataset:'Fashion-MNIST',method:'Committee',initial:25,batch:10,rounds:5,committee:5,seed:67}
assert.deepEqual(cli.plan(paper,[]),job)
assert.deepEqual(m.plan(paper,['--active','--run','--cpu']),job)
assert.equal(m.cost(job),75)
assert.equal(m.plan('Uncertainty sampling on MNIST with a total budget of 300').method,'Entropy')
assert.equal(m.plan('Active learning with 50 initial labels, 25 queries per round and 175 total labels').rounds,5)
assert.equal(m.plan('Active learning with 50 initial labels, 5 rounds and a total budget of 300').batch,50)
assert.equal(m.plan('Diversity sampling on MNIST').method,'Diversity')
assert.equal(m.plan('Active learning with hybrid selection and entropy sampling').method,'Hybrid')
assert.equal(m.plan('Least confidence sampling on MNIST').method,'Least confidence')
assert.equal(m.plan('Margin sampling on MNIST').method,'Margin')
assert.equal(m.infer('Self-supervised learning on MNIST').detected,false)
for(const t of ['Active learning on CIFAR-10','QBC seed -1','Uncertainty sampling with 11 rounds','QBC using vote entropy',
  'Active learning with a budget of 87 labels','QBC on Fashion-MNIST and MNIST','Active learning 25 queries per round 10 rounds 150 total labels',
  'Margin sampling and query-by-committee','Other method'])assert.throws(()=>m.plan(t),undefined,t)
assert.throws(()=>cli.plan('Federated learning with active learning',[]))
assert.throws(()=>m.plan(paper,['--cuda']))
const src=fs.readFileSync('active_runner.py','utf8'),deps=fs.readFileSync('requirements-active.txt','utf8')
assert(m.runner(src,job).includes('JOB = json.loads('))
assert.equal(m.notebook(src,job,deps).cells.length,3)
const h=[{labels:10,correct:400},{labels:20,correct:800},{labels:40,correct:500}]
assert.equal(m.first(h,75),20)
assert.equal(m.first(h,85),null)
assert.equal(m.area(h),19/30)
const files=fs.readdirSync('active_pilots')
assert.equal(files.length,12)
let count=0
for(const file of files){
  const r=m.check(JSON.parse(fs.readFileSync('active_pilots/'+file)))
  assert.equal(file,'active-'+r.config.dataset+'-'+r.config.batch+'-'+r.config.seed+'.json')
  for(const run of Object.values(r.runs)){
    const w=m.weights(run)
    for(const v of run.history)for(const q of v.queries){
      const p=m.predict(Buffer.from(r.images[q.id],'base64'),w)
      assert(p.label>=0&&p.label<10&&p.confidence>=.1&&p.confidence<=1)
      count++
    }
  }
  const row=r.runs.Committee.history[0]
  row.queries[1].id=row.queries[0].id
  assert.throws(()=>m.check(r),/Repeated/)
}
assert.equal(count,21000)
console.log('Checked',count,'acquisitions')
