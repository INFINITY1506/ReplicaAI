const assert=require('node:assert/strict'),fs=require('node:fs')
const cnn=require('../xai_cnn.js'),math=require('../xai_math.js')
const methods=['SHAP','LIME','Grad-CAM','Integrated Gradients']
const api=require('../xai.js'),cli=require('../deep_paper.cjs')
const passage='Integrated Gradients on Fashion-MNIST with a mean image baseline, 32 integration steps, 3 epochs and seed 73.'
const job={dataset:'Fashion-MNIST',method:'Integrated Gradients',epochs:3,steps:32,baseline:'Mean',seed:73}
assert.deepEqual(cli.plan(passage,[]),job)
assert.deepEqual(api.plan(passage,['--xai','--cpu','--run']),job)
assert.equal(api.plan('Use SHAP on MNIST').method,'SHAP')
assert.equal(api.plan('Classify Fashion MNIST with LIME').method,'LIME')
assert.equal(api.plan('GradCAM for MNIST').method,'Grad-CAM')
assert.equal(api.plan('Feature attribution using SHAP and Grad-CAM').method,'Compare all')
assert.equal(api.infer('The lime green background').detected,false)
assert.equal(api.infer('Active learning on digits').detected,false)
for(const bad of ['SHAP on MNIST and Fashion-MNIST','TreeSHAP on the Adult dataset','Grad-CAM using ResNet50',
  'Grad-CAM++','SHAP on CIFAR-10','Integrated Gradients using 0 steps','Explainable AI with seed -1',
  'SHAP training for 6 epochs and 12 epochs','Integrated Gradients using a blurred baseline','LIME with SLIC superpixels',
  'LIME with 16 regions','SHAP with black and mean baselines on Iris','LIME with random forest','Other'])
  assert.throws(()=>api.plan(bad),undefined,bad)
assert.throws(()=>cli.plan('Federated learning with LIME on MNIST',[]))
assert.throws(()=>api.plan(passage,['--cuda']))
assert.throws(()=>api.validate({...job,seed:'73'}))
const src=fs.readFileSync('xai_runner.py','utf8')
assert(api.runner(src,job).includes('JOB = json.loads('))
assert(api.notebook(src,job,fs.readFileSync('requirements-xai.txt','utf8')).cells[2].source.includes('xai-result.json'))

function near(value,expected,context){
  if(expected===null)return assert.equal(value,null,context)
  assert(Number.isFinite(value)&&Math.abs(value-expected)<1e-8,
    context+' expected '+expected+' received '+value)
}
function vector(values,expected,n,context){
  assert.equal(values.length,n)
  assert.equal(expected.length,n)
  for(let i=0;i<n;i++)near(values[i],expected[i],context+'['+i+']')
}

// Check all region boundaries and the convention that a set bit means visible.
const white=new Uint8Array(324).fill(255),gray=new Uint8Array(324).fill(70)
for(let mask=0;mask<512;mask++){
  const pixels=math.masked(white,gray,mask)
  for(let row=0;row<18;row++)for(let col=0;col<18;col++){
    const bit=3*Math.floor(row/6)+Math.floor(col/6)
    assert.equal(pixels[18*row+col],mask&(1<<bit)?255:70)
  }
}

let explained=0
for(const dataset of ['MNIST','Fashion-MNIST'])for(const seed of [42,5042,10042]){
  const report=JSON.parse(fs.readFileSync('xai_pilots/xai-'+dataset+'-'+seed+'.json'))
  api.check(report)
  assert.equal(report.schema,38)
  assert.deepEqual(report.config,{dataset,seed,method:'Compare all',epochs:6,steps:64,baseline:'Black'})
  const net=cnn.decode(report.weights),baseline=Buffer.from(report.baseline,'base64')
  assert.deepEqual(baseline,Buffer.alloc(324))
  const predictions=Buffer.from(report.predictions,'base64')
  assert.equal(predictions.length,1000)
  assert(predictions.every(v=>v<10))
  assert.equal(predictions.reduce((n,y,i)=>n+(y===Math.floor(i/100)),0),report.correct)
  assert.equal(report.cases.length,50)
  assert.equal(new Set(report.cases.map(c=>c.id)).size,50)
  for(const [i,c] of report.cases.entries()){
    const label=dataset+' '+seed+' image '+c.id
    assert.equal(c.truth,Math.floor(i/5))
    const image=Buffer.from(c.image,'base64'),logits=cnn.predict(image,net)
    vector(logits,c.logits,10,label+' logits')
    const target=logits.indexOf(Math.max(...logits))
    assert.equal(predictions[100*c.truth+i%5],target)
    const actual=math.explain(image,baseline,net,target,report.config.steps,methods)
    near(actual.reference,c.reference,label+' baseline')
    vector(actual.randomDrops,c.randomDrops,10,label+' random removal')
    assert.deepEqual(Object.keys(c.methods),methods)
    for(const name of methods){
      const result=actual.methods[name],expected=c.methods[name],context=label+' '+name
      vector(result.values,expected.values,9,context+' scores')
      vector(result.drops,expected.drops,10,context+' deletion')
      near(result.drops[0],0,context)
      near(result.drops[9],logits[target]-actual.reference,context)
      if(name==='Grad-CAM'){
        vector(result.map,expected.map,81,context+' map')
        assert(result.map.every(x=>x>=0))
      }
      if(name==='Integrated Gradients')vector(result.map,expected.map,324,context+' map')
      if(name==='SHAP'||name==='Integrated Gradients')near(result.residual,expected.residual,context+' residual')
      if(name==='SHAP')near(result.residual,0,context+' completeness')
      if(name==='LIME'){
        near(result.intercept,expected.intercept,context+' intercept')
        near(result.r2,expected.r2,context+' fit')
      }
      explained++
    }
  }
  assert.throws(()=>cnn.decode(report.weights.slice(1)))
  assert.throws(()=>cnn.decode(['',...report.weights.slice(1)]))
  const bad=Buffer.from(report.weights[0],'base64')
  bad.writeFloatLE(NaN,0)
  assert.throws(()=>cnn.decode([bad.toString('base64'),...report.weights.slice(1)]))
  assert.throws(()=>math.explain(white,gray,net,10,64,methods))
  assert.throws(()=>math.explain(white,gray,net,0,0,methods))
  report.cases[0].methods.SHAP.values[1]+=1
  assert.throws(()=>api.check(report),/completeness/)
  report.correct++
  assert.throws(()=>api.check(report),/accuracy/)
}
assert.equal(explained,1200)
console.log('Verified',explained,'explanations and deletion curves against PyTorch')
