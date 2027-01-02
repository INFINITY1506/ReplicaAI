// Phase 38. Channel-first PyTorch checkpoints and class-logit derivatives.
const xaiCNN38=(()=>{
  function decode(weights){
    const sizes=[8*9,8,16*8*9,16,10*144,10]
    if(!Array.isArray(weights)||weights.length!==sizes.length)throw Error('Invalid CNN checkpoint')
    return sizes.map((n,i)=>{
      const s=weights[i]
      if(typeof s!=='string'||s.length!==4*Math.ceil(n*4/3))throw Error('Invalid CNN parameter size')
      const raw=atob(s)
      if(raw.length!==n*4)throw Error('Invalid CNN parameter size')
      const view=new DataView(Uint8Array.from(raw,c=>c.charCodeAt(0)).buffer)
      const a=new Float32Array(n)
      for(let j=0;j<n;j++){
        a[j]=view.getFloat32(j*4,true)
        if(!Number.isFinite(a[j])||Math.abs(a[j])>1e6)throw Error('Invalid CNN parameter')
      }
      return a
    })
  }
  function layer(n,inputs,outputs,stride){
    // Non-overlapping average pooling sends each activation to one output cell.
    const side=n/stride,cells=new Uint16Array(outputs*n*n)
    for(let c=0;c<outputs;c++)for(let y=0;y<n;y++)for(let x=0;x<n;x++)
      cells[(c*n+y)*n+x]=(c*side+Math.floor(y/stride))*side+Math.floor(x/stride)
    return {n,inputs,outputs,cells,count:outputs*side*side,area:stride*stride}
  }
  const first=layer(18,1,8,2),second=layer(9,8,16,3)

  // 3×3 cross-correlation with one pixel of zero padding, followed by ReLU and pooling.
  function block(input,w,b,{n,inputs,outputs,cells,count,area}){
    const pitch=n+2,pad=new Float64Array(pitch*pitch*inputs)
    const act=new Float64Array(cells.length),pool=new Float64Array(count)
    for(let k=0;k<inputs;k++)for(let y=0;y<n;y++){
      const i=(k*n+y)*n
      pad.set(input.subarray(i,i+n),(k*pitch+y+1)*pitch+1)
    }
    for(let c=0;c<outputs;c++){
      act.fill(b[c],c*n*n,(c+1)*n*n)
      for(let k=0;k<inputs;k++){
        const a=(c*inputs+k)*9
        let p=c*n*n
        for(let y=0;y<n;y++){
          let i=(k*pitch+y)*pitch
          for(let x=0;x<n;x++,i++)
            act[p++]+=pad[i]*w[a]+pad[i+1]*w[a+1]+pad[i+2]*w[a+2]
              +pad[i+pitch]*w[a+3]+pad[i+pitch+1]*w[a+4]+pad[i+pitch+2]*w[a+5]
              +pad[i+2*pitch]*w[a+6]+pad[i+2*pitch+1]*w[a+7]+pad[i+2*pitch+2]*w[a+8]
        }
      }
    }
    for(let i=0;i<act.length;i++){
      act[i]=Math.max(0,act[i])
      pool[cells[i]]+=act[i]/area
    }
    return {act,pool}
  }
  function forward(pixels,[w1,b1,w2,b2]){
    if(pixels?.length!==324)throw Error('Expected 18×18 pixels')
    const input=new Float64Array(324)
    for(let i=0;i<324;i++){
      const v=pixels[i]
      if(!Number.isFinite(v)||v<0||v>255)throw Error('Invalid grayscale intensity')
      input[i]=v/255
    }
    const a=block(input,w1,b1,first),b=block(a.pool,w2,b2,second)
    return {a,b}
  }
  function predict(pixels,net){
    const {b}=forward(pixels,net)
    return Array.from(net[5],(bias,c)=>{
      for(let i=0;i<144;i++)bias+=b.pool[i]*net[4][144*c+i]
      return bias
    })
  }
  function classWeights(net,target){
    if(!Number.isInteger(target)||target<0||target>9)throw Error('Invalid target class')
    return net[4].subarray(144*target,144*(target+1))
  }
  function gradcam(pixels,net,target){
    const w=classWeights(net,target),{b}=forward(pixels,net)
    const cam=new Float64Array(81)
    for(let c=0;c<16;c++){
      // Each pooled coefficient spreads over nine sites, preserving its sum.
      let alpha=0
      for(let i=0;i<9;i++)alpha+=w[9*c+i]
      for(let i=0;i<81;i++)cam[i]+=alpha/81*b.act[81*c+i]
    }
    return Array.from(cam,x=>Math.max(0,x))
  }
  function backward(grad,act,w,{n,inputs,outputs,cells,area}){
    const dx=new Float64Array(inputs*n*n)
    for(let c=0;c<outputs;c++)for(let y=0;y<n;y++)for(let x=0;x<n;x++){
      const p=(c*n+y)*n+x
      if(act[p]===0)continue
      const g=grad[cells[p]]/area
      for(let k=0;k<inputs;k++){
        const a=(c*inputs+k)*9
        for(let i=Math.max(-1,-y);i<=1&&y+i<n;i++)
          for(let j=Math.max(-1,-x);j<=1&&x+j<n;j++)
            dx[(k*n+y+i)*n+x+j]+=g*w[a+(i+1)*3+j+1]
      }
    }
    return dx
  }
  function gradients(pixels,net,target){
    const w=classWeights(net,target),{a,b}=forward(pixels,net)
    const g=backward(w,b.act,net[2],second)
    return Array.from(backward(g,a.act,net[0],first))
  }
  return {decode,predict,gradcam,gradients}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=xaiCNN38
