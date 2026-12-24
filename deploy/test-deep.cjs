const assert=require('node:assert/strict')
const fs=require('node:fs')
const api=require('node:vm').runInNewContext(fs.readFileSync('deep.js','utf8')+'\ndeep15',{btoa})
const {config}=api.infer('TensorFlow TextCNN on IMDB. Adam, learning rate 1e-3, 2 epochs, batch size 64, seed 42. Accuracy was 81%.')
assert.equal(config.reference,.81)
assert.equal(config.lr,.001)
assert.equal(config.architecture,'TextCNN')
assert.equal(config.dataset,'stanfordnlp/imdb')
assert.equal(api.infer('Fashion-MNIST').config.dataset,'zalando-datasets/fashion_mnist')
assert.equal(api.infer('AG News and IMDB').config.dataset,undefined)
assert.ok(api.infer('BERT on IMDB').issues.length)
const c={...config,device:'GPU required',size:'Pilot'}
const code=api.packageCode(fs.readFileSync('deep_runner.py','utf8'),c)
assert.ok(code.includes('JOB = json.loads('))
assert.equal(api.notebook(code,c).cells.length,4)
const split={used:4,available:4,sha256:'a'.repeat(64)}
const metric={loss:.4,accuracy:.75}
const r={schema:'replicaai.deep.1',config:c,runtime:{gpu:true},data:{repository:c.dataset,revision:'a'.repeat(40),splits:{train:split,test:split}},
  test:metric,history:[metric,metric],confusion:[[2,0],[1,1]]}
assert.equal(api.checkReport(r),.75)
assert.throws(()=>api.checkReport({...r,test:{...metric,accuracy:1}}))
assert.throws(()=>api.checkReport({...r,runtime:{gpu:false}}))
assert.throws(()=>api.validate({...c,architecture:'CNN'}))
for(const report of JSON.parse(fs.readFileSync('deep_examples.json','utf8')))api.checkReport(report)
const {plan}=require('../deep_paper.cjs')
assert.throws(()=>plan('BERT on IMDB',[]))
assert.throws(()=>plan('CNN on MNIST',[]))
assert.equal(plan('PyTorch CNN on MNIST, Adam, lr=0.001, 3 epochs, batch size 64, seed 0.',[]).seed,0)
const bert='PyTorch BERT-base-uncased on IMDB, LoRA rank 8, AdamW lr=3e-4, 2 epochs, batch size 8, seed 42.'
assert.equal(plan(bert,['--tune']).trials,4)
assert.equal(plan(bert,[]).rank,8)
assert.throws(()=>plan(bert.replace('rank 8',''),[]))
assert.throws(()=>plan(bert.replace('IMDB','MNIST'),[]))
const vision=plan('PyTorch ViT-tiny on CIFAR-10, full fine-tuning, AdamW lr=3e-5, 1 epoch, batch size 16, seed 42. 2 trials.',[])
assert.equal(vision.rank,0)
assert.equal(vision.trials,2)
const example=JSON.parse(fs.readFileSync('deep_examples.json','utf8'))[2]
example.search.selected=1-example.search.selected
assert.throws(()=>api.checkReport(example),/winner/)
