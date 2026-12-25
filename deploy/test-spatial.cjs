const assert=require('node:assert/strict'),fs=require('node:fs')
const s=require('../spatial.js'),{plan}=require('../deep_paper.cjs')
assert.deepEqual(plan('PointNet++ on ModelNet40 for 12 epochs seed 9',['--cuda']),{model:'PointNet++',budget:12,seed:9})
assert.equal(plan('Neural radiance field 1,200 iterations',[]).budget,1200)
assert.equal(plan('3D reconstruction with NeRF',['--3d']).model,'NeRF')
assert.equal(plan('Depth estimation on NYU Depth V2 32 validation images',[]).model,'Depth Anything V2')
assert.equal(plan('Point cloud classification on ModelNet40',[]).model,'PointNet')
for(const t of ['PointNet vs PointNet++','Depth Anything V1','PointNet on ModelNet10','NeRF 18 steps','PointNet++ 1024 points','unrelated'])assert.throws(()=>plan(t,['--3d']),undefined,t)
assert.throws(()=>plan('PointNet',['--cuda','--cpu']))
for(const f of fs.readdirSync('spatial_pilots')){
  const r=s.check(require('../spatial_pilots/'+f))
  const nb=s.notebook(fs.readFileSync('spatial_runner.py','utf8'),r.config)
  assert.ok(nb.cells.at(-1).source.includes('JOB = json.loads'))
  for(const edit of [x=>x.source='fake',x=>x.rows.pop(),x=>x.metrics={},x=>{
    if(x.examples)x.rows[0][1]=x.rows[0][2]
    else if(x.forward)x.forward[0]=-1
    else x.rows[0].hits=x.rows[0].pixels+1
  }]){
    const bad=structuredClone(r)
    edit(bad)
    assert.throws(()=>s.check(bad))
  }
}
console.log('3D plans, measurements and notebook checks passed')
