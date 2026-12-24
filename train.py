"""Entrenamiento MLP con Adam y exportación ONNX. Ejecutar desde la raíz."""
import numpy as np, csv,json,sys,onnx
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from onnx import helper as h, numpy_helper as nh, TensorProto as T
rng=np.random.default_rng(42)
names=['consumo_t','consumo_t-1','consumo_t-2','hora','dia_semana','mes','dia_mes']
def table(file):
    with open(file,encoding='utf-8-sig') as f:
        rows=csv.reader(f)
        return next(rows),np.array(list(rows),dtype=float)
if len(sys.argv)==3:
    header,X=table(sys.argv[1]); _,Y=table(sys.argv[2])
    if header!=names or Y.shape!=(len(X),1):raise ValueError('Comprueba encabezados, orden y dimensiones de X e y')
    source='CSV'
else:raise SystemExit('python train.py [X_consumo.csv y_consumo.csv]')
assert np.isfinite(X).all() and np.isfinite(Y).all() and (Y>=0).all()
A,B,C,D,_,test_rows=train_test_split(X,Y,np.arange(len(X))+2,test_size=.15,random_state=42)
A,V,C,W=train_test_split(A,C,test_size=.15/.85,random_state=42)
sc=StandardScaler().fit(A)
A,V,Bn=map(sc.transform,[A,V,B])
p=[]
for a,b in [(7,64),(64,32),(32,1)]:p.extend([rng.normal(0,np.sqrt(2/a),(a,b)),np.zeros(b)])
def forward(x):
    a=np.maximum(0,x@p[0]+p[1]);b=np.maximum(0,a@p[2]+p[3]);z=b@p[4]+p[5]
    return a,b,z,np.logaddexp(0,z)
m=[0]*6;s=[0]*6;step=0;best=np.inf
for epoch in range(100):
    order=rng.permutation(len(A))
    for j in range(0,len(A),32):
        ix=order[j:j+32];x=A[ix];a,b,z,y=forward(x)
        dz=2*(y-C[ix])/len(x)*np.exp(-np.logaddexp(0,-z))
        db=(dz@p[4].T)*(b>0);da=(db@p[2].T)*(a>0)
        step+=1
        for k,g in enumerate([x.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0)]):
            m[k]=.9*m[k]+.1*g;s[k]=.999*s[k]+.001*g*g
            p[k]-=.001*m[k]/(1-.9**step)/(np.sqrt(s[k]/(1-.999**step))+1e-8)
    loss=np.mean((forward(V)[-1]-W)**2)
    if loss<best:best=loss;weights=[w.copy() for w in p];at=epoch
    if epoch-at>=10:break
p=weights
out=forward(Bn)[-1];err=out-D
example=int(np.flatnonzero((out[:,0]>1)&(out[:,0]<3)&(D[:,0]>1)&(D[:,0]<3))[0]) if np.any((out[:,0]>1)&(out[:,0]<3)&(D[:,0]>1)&(D[:,0]<3)) else 0
report=dict(training=source,train=len(A),validation=len(V),test=len(B),MAE=float(abs(err).mean()),RMSE=float(np.sqrt((err**2).mean())),baselineMAE=float(abs(B[:,0]-D[:,0]).mean()),sample=B[example].tolist(),expected=float(out[example,0]),observed=float(D[example,0]))
# Tres casos identificables del conjunto de prueba. La cabecera ocupa la línea 1.
cases = [example, 5, 0]
report["examples"] = [
    dict(line=int(test_rows[i]), sample=B[i].tolist(),
         expected=float(out[i,0]), observed=float(D[i,0]))
    for i in cases if i < len(B)
]
Path("model").mkdir(exist_ok=True)
nodes=[];init=[];last='input'
for i,activation in enumerate(['Relu','Relu','Softplus']):
    w,b,u,r=[k+str(i) for k in 'wbur']
    init.extend([nh.from_array(p[2*i].astype('float32'),w),nh.from_array(p[2*i+1].astype('float32'),b)])
    nodes.extend([h.make_node('Gemm',[last,w,b],[u]),h.make_node(activation,[u],[r])]);last=r
info=lambda k,n:h.make_tensor_value_info(k,T.FLOAT,[None,n])
net=h.make_model(h.make_graph(nodes,'MLP',[info('input',7)],[info(last,1)],init),opset_imports=[h.make_opsetid('',17)],ir_version=9)
onnx.checker.check_model(net)
onnx.save(net,'model/mlp.onnx')
for file,obj in [('report',report),('normalizacion',dict(features=names,mean=sc.mean_.tolist(),scale=sc.scale_.tolist()))]:
    Path('model/'+file+'.json').write_text(json.dumps(obj,indent=2))
import os
if os.getenv('SOD_CHECK'):
    Path(os.environ['SOD_CHECK']).write_text(json.dumps([Bn.tolist(),out.ravel().tolist(),D.ravel().tolist()]))
print(report)
