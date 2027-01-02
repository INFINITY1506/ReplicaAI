// Phase 38. Explain a fixed class logit on a row-major 3 by 3 grid.
const xaiMath38=(()=>{
  const cnn=typeof module!=='undefined'&&module.exports?require('./xai_cnn.js'):xaiCNN38
  const features=Array.from({length:9},(_,i)=>i),full=511
  const sum=xs=>xs.reduce((a,b)=>a+b,0)
  const counts=Array.from({length:512},(_,mask)=>sum(features.map(i=>(mask>>i)&1)))
  function region(i,side){
    const width=side/3
    const row=Math.floor(i/side),col=i%side
    return 3*Math.floor(row/width)+Math.floor(col/width)
  }
  const bits=Array.from({length:324},(_,i)=>1<<region(i,18))

  function masked(pixels,baseline,mask){
    const x=new Uint8Array(324)
    for(let i=0;i<324;i++)x[i]=mask&bits[i]?pixels[i]:baseline[i]
    return x
  }

  function aggregate(map,side){
    const values=Array(9).fill(0)
    for(let i=0;i<map.length;i++)values[region(i,side)]+=map[i]
    return values
  }

  function shap(y){
    // Each coalition S excluding i has weight 1 / (9 * choose(8, |S|)).
    const choose=[1,8,28,56,70,56,28,8,1]
    const values=features.map(i=>{
      const bit=1<<i
      let contribution=0
      for(let mask=0;mask<full;mask++){
        if(!(mask&bit))contribution+=(y[mask|bit]-y[mask])/(9*choose[counts[mask]])
      }
      return contribution
    })
    return {values,residual:sum(values)-(y[full]-y[0])}
  }

  function lime(y){
    const w=counts.map(n=>Math.exp(-0.5*((1-Math.sqrt(n/9))/0.25)**2))
    const total=sum(w),mean=sum(w.map((v,k)=>v*y[k]))/total
    const xMean=sum(w.map((v,k)=>v*(k&1)))/total
    // Exhaustive masks and weights depending only on size give equal diagonals
    // and equal off-diagonals in the centered normal matrix. Penalize slopes only.
    const diag=total*xMean*(1-xMean)+0.1
    const off=sum(w.map((v,k)=>v*((k&3)===3)))-total*xMean*xMean
    const rhs=features.map(i=>sum(w.map((v,k)=>v*(y[k]-mean)*(((k>>i)&1)-xMean))))
    const avg=sum(rhs)/9
    const values=rhs.map(b=>(b-avg)/(diag-off)+avg/(diag+8*off))
    const intercept=mean-xMean*sum(values)
    let error=0,variance=0
    for(let k=0;k<=full;k++){
      let fit=intercept
      for(const i of features)if(k&(1<<i))fit+=values[i]
      error+=w[k]*(y[k]-fit)**2
      variance+=w[k]*(y[k]-mean)**2
    }
    const r2=variance>1e-20?1-error/variance:null
    return {values,intercept,r2}
  }

  function integrated(pixels,baseline,net,target,steps,y){
    const map=Array(324).fill(0),point=new Float64Array(324)
    const delta=Array.from(pixels,(v,i)=>v-baseline[i])
    for(let j=0;j<steps;j++){
      const alpha=(j+0.5)/steps
      for(let i=0;i<324;i++)point[i]=baseline[i]+alpha*delta[i]
      const gradient=cnn.gradients(point,net,target)
      for(let i=0;i<324;i++)map[i]+=gradient[i]
    }
    for(let i=0;i<324;i++)map[i]*=delta[i]/(255*steps)
    const values=aggregate(map,18)
    return {values,map,residual:sum(values)-(y[full]-y[0])}
  }

  function explain(pixels,baseline,net,target,steps,methods){
    if(pixels.length!==324||baseline.length!==324||!Number.isInteger(target)||target<0||target>9)
      throw Error('Expected two 18×18 images and a class from 0 to 9')
    if(!Number.isInteger(steps)||steps<1||steps>4096)throw Error('Invalid integration step count')
    const y=counts.map((_,mask)=>cnn.predict(masked(pixels,baseline,mask),net)[target])
    const totals=Array(10).fill(0),sizes=Array(10).fill(0)
    for(let k=0;k<=full;k++){
      totals[9-counts[k]]+=y[k]
      sizes[9-counts[k]]++
    }
    const randomDrops=totals.map((v,i)=>y[full]-v/sizes[i])
    const result={reference:y[0],randomDrops,methods:{}}
    for(const name of methods){
      let attribution
      if(name==='SHAP')attribution=shap(y)
      else if(name==='LIME')attribution=lime(y)
      else if(name==='Grad-CAM'){
        const map=Array.from(cnn.gradcam(pixels,net,target))
        attribution={map,values:aggregate(map,9)}
      }else if(name==='Integrated Gradients')attribution=integrated(pixels,baseline,net,target,steps,y)
      else throw Error('Unknown explanation method')
      const values=attribution.values
      // Average all valid masks when two or more regions share a rank.
      const ranks=values.map(x=>Math.round(x*1e9))
      const sums=Array(10).fill(0),num=Array(10).fill(0)
      for(let mask=0;mask<=full;mask++){
        let visible=-Infinity,hidden=Infinity
        for(const j of features){
          if(mask&(1<<j))visible=Math.max(visible,ranks[j])
          else hidden=Math.min(hidden,ranks[j])
        }
        if(hidden>=visible){
          const n=9-counts[mask]
          sums[n]+=y[mask]
          num[n]++
        }
      }
      const drops=sums.map((s,i)=>y[full]-s/num[i])
      result.methods[name]={...attribution,drops}
    }
    return result
  }
  return {explain,masked}
})()
if(typeof module!=='undefined'&&module.exports)module.exports=xaiMath38
