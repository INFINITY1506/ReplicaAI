const assert=require('node:assert/strict')
const fs=require('node:fs')
const api=require('../forecast.js')
const {plan}=require('../deep_paper.cjs')
const c=plan('Temporal Fusion Transformer on ETTh2, context 120, horizons of 24, 48 and 96, learning rate 2e-3, 2 seeds, 7 epochs.',[])
assert.deepEqual(c,{dataset:'ETTh2',model:'TFT',context:120,horizon:96,epochs:7,hidden:32,batch:32,seed:42,runs:2,lr:.002})
assert.equal(plan('PatchTST on ETTh1, seq_len=192, pred_len=336',['--forecast']).context,192)
assert.equal(plan('GRU on ETTh1 with 48-hour forecast',[]).horizon,48)
for(const text of ['LSTM ETTh2 horizon 721','LSTM + GRU ETTh1','TFT ETTh1 and ETTh2','PatchTST ETTm1','GRU ETTh1 with 3 hidden units','LSTM ETTh2 horizons 12 and 72']){
  assert.throws(()=>plan(text,['--forecast']))
}
for(const name of fs.readdirSync('forecast_pilots')){
  const r=require('../forecast_pilots/'+name)
  assert.ok(api.check(r))
  for(const mutate of [x=>x.trials[0].epoch++,x=>x.origins[0]++,x=>x.history[1][0]++,x=>x.summary['96'].rmse++,x=>x.trials[2].predictions[0][0]++,x=>x.baseline.daily['24'].mae++]){
    const bad=structuredClone(r)
    mutate(bad)
    assert.throws(()=>api.check(bad))
  }
}
const src=fs.readFileSync('forecast_runner.py','utf8')
assert.ok(api.notebook(src,c).cells[2].source.includes('make_archive'))
assert.throws(()=>api.runner(src,{...c,path:'bad'}))
