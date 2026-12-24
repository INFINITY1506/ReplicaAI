// Only load the shipped Python runner. Manuscript and dataset fields are data.
let runtime
async function setup(){
  postMessage({stage:'Starting browser Python · about 37 MB on first use…'})
  const base=new URL('/demo/assets/',self.location.href).href
  importScripts(base+'pyodide.js')
  const py=await loadPyodide({indexURL:base})
  postMessage({stage:'Loading scikit-learn in this tab…'})
  await py.loadPackage('scikit-learn')
  const source=await fetch(base+'replay.py')
  if(!source.ok)throw Error('Replay module unavailable.')
  py.FS.writeFile('/home/pyodide/replay.py',await source.text())
  await py.runPythonAsync('import replay, json')
  return py
}
self.onmessage=async({data})=>{
  try{
    runtime??=setup()
    const py=await runtime
    if(data.file)py.FS.writeFile('/tmp/input',new Uint8Array(data.file))
    py.globals.set('settings_json',JSON.stringify(data.config))
    const output=await py.runPythonAsync(data.inspect?
      'json.dumps(replay.describe(open("/tmp/input","rb").read(),json.loads(settings_json)))':
      'json.dumps(replay.run(open("/tmp/input","rb").read(),json.loads(settings_json)),allow_nan=False)')
    postMessage({result:JSON.parse(output)})
  }catch(error){
    const lines=String(error.message).trim().split('\n')
    postMessage({error:lines.at(-1).slice(0,350)})
  }
}
