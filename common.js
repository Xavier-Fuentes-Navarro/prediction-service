import http from 'node:http'
import fs from 'node:fs'
import {MongoClient,ObjectId} from 'mongodb'
if(!process.env.SOD_TEST && fs.existsSync('.env')) process.loadEnvFile()
export const env=process.env
export function check(ok,msg,status=400){if(!ok) throw Object.assign(new Error(msg),{status})}
export const read=file=>JSON.parse(fs.readFileSync(file,'utf8'))
export async function store(name){
  if(env.MONGO_URI){
    const client=await MongoClient.connect(env.MONGO_URI,{serverSelectionTimeoutMS:10000})
    const c=client.db().collection(name)
    return {save:async x=>({...x,id:String((await c.insertOne({...x})).insertedId)}),
      list:async()=> (await c.find().sort({_id:-1}).limit(30).toArray()).map(({_id,...x})=>({...x,id:String(_id)}))}
  }
  const dir=env.DATA_DIR||'data'; fs.mkdirSync(dir,{recursive:true})
  const file=dir+'/'+name+'.json'
  const list=()=>fs.existsSync(file)?read(file):[]
  return {list,save(x){const item={...x,id:String(new ObjectId())}
    fs.writeFileSync(file+'.tmp',JSON.stringify([item,...list()].slice(0,30)))
    fs.renameSync(file+'.tmp',file);return item}}
}
export function serve(port,routes){
  return http.createServer(async(req,res)=>{
    try{
      const path=req.url.split('?')[0]
      if(port===8080){
        const origin=req.headers.origin
        if(['http://localhost','http://127.0.0.1',env.FRONTEND_ORIGIN,env.FRONTEND_ORIGIN?.replace('://localhost:', '://127.0.0.1:')].filter(Boolean).includes(origin)){
          res.setHeader('Access-Control-Allow-Origin',origin)
          res.setHeader('Access-Control-Allow-Headers','Content-Type')
          res.setHeader('Access-Control-Allow-Methods','POST, GET, OPTIONS')
        }
        if(req.method==='OPTIONS'){res.writeHead(204);return res.end()}
      }
      if(path==='/'  && routes.html){res.setHeader('Content-Type','text/html; charset=utf-8');return res.end(fs.readFileSync(routes.html))}
      res.setHeader('Content-Type','application/json')
      if(path==='/health')return res.end(JSON.stringify({status:'ok',service:({8080:'orchestrator',3001:'acquisition',3002:'prediction'})[port]+'-service'}))
      const key=req.method+' '+path
      check(Object.hasOwn(routes,key),'Ruta desconocida',404)
      let s=''
      req.setEncoding('utf8')
      for await(const part of req){s+=part;check(s.length<64000,'Petición demasiado grande',413)}
      let body
      try{body=JSON.parse(s||'{}')}catch{check(false,'JSON incorrecto')}
      check(body && typeof body==='object'&&!Array.isArray(body),'Se requiere un objeto')
      const result=await routes[key](body)
      if(['POST /samples','POST /predictions'].includes(key))res.statusCode=201
      if(key==='GET /ready'&&!result.ready)res.statusCode=503
      res.end(JSON.stringify(result))
    }catch(e){res.statusCode=e.status||500;res.end(JSON.stringify({error:e.status?e.message:'Error interno'}))}
  }).listen(port,env.HOST||'127.0.0.1',()=>console.log('Servicio listo en puerto '+port))
}
