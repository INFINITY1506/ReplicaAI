const assert=require('node:assert/strict'),fs=require('node:fs')
const d=require('../detection.js'),{plan}=require('../deep_paper.cjs')
assert.deepEqual(plan('Mask R-CNN instance segmentation on COCO val2017 using 128 validation images',[]),{model:'Mask R-CNN',count:128,task:'instance'})
assert.equal(plan('YOLO object detection',[]).model,'YOLOX Nano')
assert.equal(plan('Segment Anything on COCO',[]).task,'prompt')
assert.equal(plan('DETR ResNet-50 4 images',[]).count,4)
for(const text of ['SAM 2 segmentation','YOLOv8','DETR and Mask R-CNN','DETR 16 images','unrelated','YOLOX small object detection','semantic segmentation','SAM on Pascal VOC'])assert.throws(()=>plan(text,['--detection']),undefined,text)
assert.throws(()=>plan('DETR',['--full']))
assert.equal(d.ap({total:1,ranked:[[.9,0,0],[.8,1,0]]},1),.5)
assert.equal(d.ap({total:1,ranked:[[.9,0,1],[.8,1,0]]},1),1)
assert.equal(d.ap({total:2,ranked:[[.9,1,0]]},1),51/101)
for(const f of fs.readdirSync('detection_pilots')){
  const r=d.check(require('../detection_pilots/'+f))
  const nb=d.notebook(fs.readFileSync('detection_runner.py','utf8'),r.config)
  assert.ok(nb.cells.at(-1).source.includes('JOB = json.loads'))
  for(const mutate of [x=>x.source='fake',x=>x.rows[0].id=0,x=>x.rows[0].truth[0].box[1]=-1,
    x=>x.config.task==='prompt'?x.rows[0].predictions[0].union=0:x.metrics.bbox.metrics.ap50=0,
    x=>x.config.task==='prompt'?x.rows[0].predictions[0].mask=[2]:x.metrics.bbox.evidence[0].total=0]){
    const bad=structuredClone(r)
    mutate(bad)
    assert.throws(()=>d.check(bad))
  }
}
console.log('Detection reports, interpolation, planning and exports passed')
