const assert=require('node:assert/strict')
const source=require('node:fs').readFileSync('datasets.js','utf8')
const requests=[]
let replies=[]
const api=require('node:vm').runInNewContext(source+'\ndiscovery14',{
  URL,Blob,File:require('node:buffer').File,
  fetch:async(url,options)=>{
    requests.push(url)
    assert.equal(options.credentials,'omit')
    assert.equal(options.redirect,'error')
    const response=replies.shift()
    if(response instanceof Error)throw response
    return response
  }
})
const refs=api.detect('OpenML dataset ID: 42585. https://openml.org/d/42585 and Penguins dataset. https://github.com/acme/project/blob/main/table.csv.')
assert.equal(refs.length,3)
assert.equal(refs[0].id,'42585')
assert.equal(refs[1].url,'https://raw.githubusercontent.com/acme/project/main/table.csv')
assert.equal(refs[2].name,'penguins')
assert.equal(api.parse('https://www.openml.org/search?type=data&id=61').id,'61')
for(const url of ['https://localhost/a/b','https://github.com.evil.invalid/a/b','https://github.com/a/b/blob/main/code.py','https://github.com/a/b?key=x','http://github.com/a/b','https://a@github.com/a/b','https://raw.githubusercontent.com/a/b/main/file.zip'])
  assert.equal(api.parse(url),undefined)
assert.equal(requests.length,0)
async function run(){
  const record={did:1,name:'penguins',status:'active',format:'ARFF',version:1}
  replies=[new TypeError('network'),Response.json({data:{dataset:[record,{...record,did:2,version:2}]}})]
  const found=await api.search(refs[2])
  assert.equal(requests.at(-1),'/demo/openml/name/penguins')
  assert.equal(found.length,2)
  assert.equal(found[0].unique,false)
  replies=[Response.json({data_set_description:{id:'42585',visibility:'private'}})]
  await assert.rejects(api.download(refs[0]),/restricted/)
  replies=[new Response('<html>blocked</html>'),new Response('data',{headers:{'Content-Length':13000000}}),new Response('x;y\n1;2')]
  await assert.rejects(api.download(refs[1]),/web page/)
  await assert.rejects(api.download(refs[1]),/12 MB/)
  assert.equal((await api.download(refs[1])).src.format,'semicolon')
}
run().catch(e=>{console.error(e);process.exitCode=1})
