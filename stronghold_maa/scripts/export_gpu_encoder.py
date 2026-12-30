"""Export the economic encoder locally. No model data belongs in source control."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np
from onnx import helper as H, TensorProto as T, numpy_helper as N, checker, save

def export(src, dest):
    spec=src.with_suffix('.json') if src.suffix=='.bin' else Path(str(src)+'.json')
    raw=src.read_bytes()
    metadata=spec.read_bytes()
    cfg=json.loads(metadata)
    cfg=cfg.get('spec',cfg)
    d,h=cfg['d'],cfg['heads']
    if (d,h,cfg['layers']) not in ((128,4,3),(192,6,4)) or cfg.get('act','gelu') not in ('gelu','relu'):
        raise ValueError("Unsupported encoder")
    kind=hashlib.sha256(raw+metadata).hexdigest()
    size=128
    sd={}
    offset=0
    for name,shape in cfg['tensors']:
        count=math.prod(shape)
        if count<1 or offset+count*4>len(raw):
            raise ValueError("Invalid weight dimensions")
        if name.startswith("enc.layers."):
            sd[name]=np.frombuffer(raw,dtype='<f4',count=count,offset=offset).reshape(shape)
        offset+=count*4
    nodes=[]; const=[]
    def param(x):
        name='c'+str(len(const))
        const.append(N.from_array(np.asarray(x),name))
        return name
    def op(t,*args,**attr):
        name='n'+str(len(nodes))
        nodes.append(H.make_node(t,list(args),[name],**attr))
        return name
    def affine(x,w,b):
        return op('Add',op('MatMul',x,param(w.T)),param(b))
    def linear(x,key):
        return affine(x,sd[p+key+'.weight'],sd[p+key+'.bias'])
    def norm(x,key):
        return op('LayerNormalization',x,param(sd[p+key+'.weight']),param(sd[p+key+'.bias']),epsilon=1e-5)
    x='x'
    for layer in range(cfg['layers']):
        p=f'enc.layers.{layer}.'
        a=norm(x,'norm1')
        w,b=[np.split(sd[p+'self_attn.in_proj_'+k],3) for k in ('weight','bias')]
        q,k,v=[op('Transpose',op('Reshape',affine(a,wi,bi),param([1,size,h,d//h])),perm=perm)
            for wi,bi,perm in zip(w,b,([0,2,1,3],[0,2,3,1],[0,2,1,3]))]
        score=op('Mul',op('MatMul',q,k),param(np.float32((d//h)**-.5)))
        att=op('Softmax',op('Add',score,'bias'),axis=-1)
        ctx=op('Reshape',op('Transpose',op('MatMul',att,v),perm=[0,2,1,3]),param([1,size,d]))
        x=op('Add',x,linear(ctx,'self_attn.out_proj'))
        y=linear(norm(x,'norm2'),'linear1')
        gelu=op('Relu',y) if cfg.get('act')=='relu' else op('Mul',op('Mul',y,param(np.float32(.5))),op('Add',param(np.float32(1)),op('Erf',op('Mul',y,param(np.float32(2**-.5))))))
        x=op('Add',x,linear(gelu,'linear2'))

    def info(name,shape):
        return H.make_tensor_value_info(name,T.FLOAT,shape)
    graph=H.make_graph(nodes,kind,[info('x',[1,size,d]),info('bias',[1,1,1,size])],[info(x,[1,size,d])],const)
    model=H.make_model(graph,opset_imports=[H.make_opsetid('',17)],ir_version=9)
    checker.check_model(model)

    dest.mkdir(parents=True,exist_ok=True)
    path=dest/(kind+'.onnx')
    save(model,path)
    print(src.parent.name,kind, path.stat().st_size)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights',type=Path,nargs='+')
    parser.add_argument('--dest',type=Path,default=Path(__file__).resolve().parents[1]/'gpu'/'encoders')
    args=parser.parse_args()
    for path in args.weights:
        export(path,args.dest)
