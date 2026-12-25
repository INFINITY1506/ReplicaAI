const assert=require('node:assert/strict')
const fs=require('node:fs')
const api=require('../vision.js')
const {plan}=require('../deep_paper.cjs')
const pilot=require('../vision_example.json')
assert.deepEqual(api.check(pilot),pilot.metrics)
const bad=structuredClone(pilot)
bad.metrics['i2t@1']+=.1
assert.throws(()=>api.check(bad))
bad.rows[0].imageRank=0
assert.throws(()=>api.check(bad))
assert.deepEqual(plan('CLIP image-text retrieval on Flickr8k, 128 images',['--cpu']),{task:'Retrieval',count:128})
assert.equal(plan('LLaVA image captioning on Flickr8k',[]).task,'Captioning')
assert.equal(plan('LLaVA visual question answering',[]).task,'VQA')
for(const s of ['CLIP on COCO','LLaVA','VQA and image captioning','VQA with 500 images','fine-tuning CLIP'])assert.throws(()=>plan(s,['--vision']))
assert.throws(()=>plan('VQA',['--cpu']))
assert.equal(api.score('Captioning',{answer:'Cat cat!',refs:['a cat','dog']}),.5)
assert.equal(api.score('VQA',{answer:'Red.',refs:['red']}),1)
const source=fs.readFileSync('vision_runner.py','utf8')
const job={task:'VQA',count:8}
assert.ok(api.notebook(source,job).cells[2].source.includes('JOB = '+JSON.stringify(job)))
assert.throws(()=>api.runner(source,{...job,model:'arbitrary'}))

assert.ok(fs.readFileSync('vision.js','utf8').includes('Image \u2192 text recall'))
