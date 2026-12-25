const assert=require('node:assert/strict')
const fs=require('node:fs')
const api=require('../graph.js')
const {plan}=require('../deep_paper.cjs')
const methods='GAT link prediction on Cora, 4 attention heads, 32 hidden units, 80 epochs and learning rate 1e-2. ROC-AUC was 75.4%.'
const c=plan(methods,[])
assert.deepEqual(c,{model:'GAT',dataset:'Cora',task:'Link prediction',epochs:80,hidden:32,heads:4,seed:42,runs:3,lr:.01,decay:.0005,dropout:.3,target:.754})
assert.equal(plan('GraphSAGE node classification on CiteSeer with 1 seed',['--graph']).runs,1)
for(const text of ['GCN on Cora','GAT and GCN on Cora link prediction','GCN node classification on PubMed','GAT on Cora node classification, 5 heads','GCN Cora link prediction 501 epochs']){
  assert.throws(()=>plan(text,['--graph']))
}
assert.deepEqual(api.rank([1,0],[.5,.5]),{auc:.5,ap:.5})
assert.deepEqual(api.rank([1,0],[.9,.2]),{auc:1,ap:1})
assert.deepEqual(api.classify([0,0,1,1],[0,1,0,1],2),{accuracy:.5,macroF1:.5})
for(const name of fs.readdirSync('graph_pilots')){
  const r=require('../graph_pilots/'+name)
  assert.ok(api.check(r))
  for(const mutate of [x=>x.graph.messageEdges++,x=>x.trials[0].epoch++,x=>x.trials[1].predictions.pop(),x=>x.std++,x=>x.truth.pop(),x=>x.testIds[0]=x.testIds[1]]){
    const bad=structuredClone(r)
    mutate(bad)
    assert.throws(()=>api.check(bad))
  }
}
const src=fs.readFileSync('graph_runner.py','utf8')
assert.ok(api.notebook(src,c).cells[2].source.includes('make_archive'))
assert.throws(()=>api.runner(src,{...c,extra:'arbitrary'}))
