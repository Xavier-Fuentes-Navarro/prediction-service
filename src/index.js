import {existsSync} from 'node:fs'
import {serve,store,check,read} from '../common.js'
import ort from 'onnxruntime-node'
const db=await store('predictions')
// El entrenamiento local puede sustituir el conjunto completo incluido en Git.
const modelDir=existsSync('model/mlp.onnx')?'model':'bundled'
let model
const norm=read(modelDir+'/normalizacion.json')
const modelVersion=process.env.MODEL_VERSION||"v1.0"
 ort.InferenceSession.create(modelDir+'/mlp.onnx',{intraOpNumThreads:1}).then(x=>{model=x}).catch(e=>console.error(e.message))
const report=read(modelDir+'/report.json')
export const prediction=serve(3002,{
 'GET /features':()=>({features:norm.features}),
 'GET /ready':()=>model?{ready:true,modelVersion}:{ready:false,modelVersion,message:'Model is not ready'},
 'GET /predictions':db.list,
 'GET /model':()=>report,
 'POST /predictions':async({features:f,meta={}})=>{
   const start=performance.now()
   check(Array.isArray(f)&&f.length===7&&f.every(Number.isFinite)&&f.slice(0,3).every(x=>x>=0&&x<1e10)&&
     f.slice(3).every((x,i)=>Number.isInteger(x)&&x>=[0,0,1,1][i]&&x<=[23,6,12,31][i]),'Se necesitan 3 consumos y hora, día semanal, mes y día válidos')
   check(meta&&typeof meta==='object'&&!Array.isArray(meta)&&(meta.featureCount===undefined||meta.featureCount===7)&&
     ['source','dataId','correlationId','inputMode'].every(k=>meta[k]===undefined||typeof meta[k]==='string'),'Metadatos incorrectos')
   const simulated=meta.source==='kunna-mock'
   if(simulated) check(f.slice(0,3).every(x=>x===0),'La simulación requiere tres lecturas de cero')
   else check(model,'Model is not ready',503)
   const out=simulated?null:await model.run({[model.inputNames[0]]:new ort.Tensor('float32',Float32Array.from(f,(x,i)=>(x-norm.mean[i])/norm.scale[i]),[1,7])})
   const value=simulated?0:Math.max(0,out[model.outputNames[0]].data[0])
   check(Number.isFinite(value),'Resultado no válido',422)
   const row=await db.save({modelVersion:simulated?null:modelVersion,inputMode:meta.inputMode??null,...(simulated?{simulated:true}:{}),correlationId:meta.correlationId??null,dataId:meta.dataId??null,features:f,prediction:value,featureCount:7,source:meta.source||'manual',training:simulated?null:report.training,latencyMs:performance.now()-start,createdAt:new Date().toISOString()})
   return {predictionId:row.id,prediction:value,timestamp:row.createdAt,latencyMs:row.latencyMs,...(simulated?{simulated:true}: {})}
 }
})
