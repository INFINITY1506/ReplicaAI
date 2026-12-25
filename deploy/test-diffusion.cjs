const assert=require('node:assert/strict')
const fs=require('node:fs')
const api=require('../diffusion.js')
const {plan}=require('../deep_paper.cjs')
const report=require('../diffusion_pilot/diffusion-result.json')
assert.deepEqual(api.check(report),report.metrics)
for(const mutate of [x=>x.metrics.clipScore++,x=>x.metrics.fid=-2,x=>x.rows[0].seed++,x=>x.rows.pop(),x=>x.model='custom']){
  const copy=structuredClone(report)
  mutate(copy)
  assert.throws(()=>api.check(copy))
}
const paper='Stable Diffusion 1.5 and CLIPScore on Flickr8k. 32 images with 30 DDIM steps, CFG 6.5 and seed 123.'
assert.deepEqual(plan(paper,[]),{steps:30,count:32,seed:123,guidance:6.5,prompt:''})
for(const bad of ['SDXL','Stable Diffusion 2.1','Stable Diffusion on COCO','Stable Diffusion 1024x1024','Stable Diffusion 3 images','Stable diffusion 12 steps and 20 steps']){
  assert.throws(()=>plan(bad,['--diffusion']))
}
assert.throws(()=>plan(paper,['--cpu']))
const src=fs.readFileSync('diffusion_runner.py','utf8')
const c={...report.config,count:1,prompt:'A "quoted" path \\ and $&'}
assert.ok(api.runner(src,c).includes('JOB = json.loads('))
assert.ok(api.notebook(src,c).cells[2].source.includes('make_archive'))
assert.throws(()=>api.runner(src,{...c,url:'extra'}))
