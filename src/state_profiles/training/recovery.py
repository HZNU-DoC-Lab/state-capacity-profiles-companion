"""Checkpoint-only instrumentation of original CPU training loops.

The original loss, seed, optimizer, order, budget and return/evaluation code are
retained. A checkpoint is a complete step boundary, never a weight-only restart.
"""
import ast,copy,hashlib,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from state_profiles.io import atomic_json

SCHEMA='state-capacity-native-training/1'
class InterruptedForAcceptance(RuntimeError):pass
def atomic_save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.partial-'+str(os.getpid()))
 with tmp.open('wb') as f:torch.save(value,f);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def content(value):
 if isinstance(value,torch.Tensor):return dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest())
 if isinstance(value,np.ndarray):return dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(value.tobytes()).hexdigest())
 if isinstance(value,dict):return {str(k):content(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [content(v) for v in value]
 if hasattr(value,'__dataclass_fields__'):return {k:content(getattr(value,k)) for k in value.__dataclass_fields__}
 if isinstance(value,(str,int,float,bool)) or value is None:return value
 return repr(value)
def signature(value):return hashlib.sha256(json.dumps(content(value),sort_keys=True,allow_nan=True).encode()).hexdigest()
class Recovery:
 def __init__(self,model,optimizer,rng,budget,arguments,source):
  self.model=model;self.optimizer=optimizer;self.rng=rng;self.budget=budget;self.source=source
  binding=dict(source=source,budget=budget,arguments=arguments,model={k:list(v.shape) for k,v in model.state_dict().items()},optimizer={k:v for k,v in optimizer.defaults.items()})
  if next(model.parameters()).is_cuda:binding['execution_device']='cuda'
  self.binding=signature(binding)
  self.directory=Path(os.environ['SCP_TRAINING_STATE_ROOT'])/self.binding;self.path=self.directory/'latest.pt'
  self.epoch=0;self.cursor=0;self.order=None;self.history=[];self.losses=[];self.steps=0;self.session_steps=0
  self.directory.mkdir(parents=True,exist_ok=True)
  if self.path.exists():
   s=torch.load(self.path,map_location='cpu',weights_only=False)
   if s.get('schema')!=SCHEMA or s.get('binding')!=self.binding:raise ValueError('Full native checkpoint identity differs; no warm-start fallback')
   required={'model','optimizer','torch_rng','numpy_rng','python_rng','sampler_rng','epoch','cursor','order','history','losses','steps','budget','selection_state','scheduler_state'}
   if not required<=s.keys():raise ValueError('Incomplete training state; refusing resume')
   model.load_state_dict(s['model']);optimizer.load_state_dict(s['optimizer']);torch.set_rng_state(s['torch_rng']);np.random.set_state(s['numpy_rng']);random.setstate(s['python_rng']);rng.bit_generator.state=s['sampler_rng']
   if next(model.parameters()).is_cuda:
    if not s.get('cuda_rng'):raise ValueError('CUDA state is absent; CPU/weight-only payload is not a CUDA continuation')
    torch.cuda.set_rng_state_all(s['cuda_rng'])
   for k in ['epoch','cursor','order','history','losses','steps']:setattr(self,k,s[k])
  self.begin_steps=self.steps
 def save(self,epoch,cursor,order,history,losses):
  self.epoch=epoch;self.cursor=cursor;self.order=order;self.history=history;self.losses=losses
  s=dict(schema=SCHEMA,binding=self.binding,source=self.source,model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),scheduler_state=None,selection_state={'rule':'fixed original budget; no early stopping/best checkpoint in producer code'},torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),sampler_rng=self.rng.bit_generator.state,epoch=epoch,cursor=cursor,order=order,history=history,losses=losses,steps=self.steps,budget=self.budget,producer_release=os.environ.get('SCP_RELEASE'),producer_attempt=os.environ.get('RESEARCH_ATTEMPT_ID'),started_from_steps=self.begin_steps)
  if next(self.model.parameters()).is_cuda:s['cuda_rng']=torch.cuda.get_rng_state_all()
  atomic_save(self.path,s)
  atomic_json(self.directory/'progress.json',dict(steps=self.steps,epoch=epoch,cursor=cursor,budget=self.budget,producer_release=s['producer_release'],producer_attempt=s['producer_attempt']))
 def step(self,epoch,cursor,order,history,losses):
  self.steps+=1;self.session_steps+=1;self.save(epoch,cursor,order,history,losses)
  stop=int(os.environ.get('SCP_INTERRUPT_AFTER_STEPS','0'))
  if stop and self.session_steps==stop:
   if os.environ.get('SCP_PAUSE_AT_BOUNDARY')=='1':
    atomic_json(self.directory/'pause-ready.json',dict(pid=os.getpid(),step=self.steps))
    while True:time.sleep(.1)
   raise InterruptedForAcceptance('Acceptance-only interruption after committed optimizer step '+str(self.steps))
 def epoch_done(self,epoch,history):self.save(epoch,0,None,history,[])
def _parse(src):return ast.parse(src).body
def instrument(path):
 """Return compiled original module with only four named training loops patched."""
 path=Path(path);src=path.read_text();tree=ast.parse(src);original_hash=hashlib.sha256(path.read_bytes()).hexdigest();changed=[]
 for f in tree.body:
  if not isinstance(f,ast.FunctionDef) or f.name not in ['train_capacity_agent','train_agent','train_model','train_one']:continue
  args=[a.arg for a in f.args.args];human=f.name in ['train_model','train_one'];opt='optimizer' if f.name!='train_agent' else 'opt';epochs='EPOCHS' if human else 'TRAIN_EPOCHS';batches='TRAIN_BATCHES_PER_EPOCH' if f.name=='train_capacity_agent' else 'TRAIN_BATCHES';history='history' if human else 'loss_history' if f.name=='train_capacity_agent' else 'losses';outer=next((x for x in f.body if isinstance(x,ast.For)),None)
  if outer is None:raise ValueError('Original training loop missing')
  index=f.body.index(outer);arg_expr='{'+','.join(repr(k)+': '+k for k in args)+'}';budget=f"{{'epochs':{epochs},'batch_size':BATCH_SIZE,'sequence_length':SEQ_LEN,'n_sequences':int(x_train.shape[0])}}" if human else f"{{'epochs':{epochs},'batches_per_epoch':{batches},'batch_size':TRAIN_BATCH_SIZE,'sequence_length':SEQ_LEN}}"
  # Above this boundary model, original optimizer, tensors/criterion and rng are initialized.
  if human:
   additions=_parse(f"_scp=__scp_Recovery(model,{opt},rng,{budget},{arg_expr},{original_hash!r})\n{history}=_scp.history")
   outer.target=ast.Name(id='epoch',ctx=ast.Store());outer.iter=ast.Call(func=ast.Name(id='range',ctx=ast.Load()),args=[ast.Attribute(value=ast.Name(id='_scp',ctx=ast.Load()),attr='epoch',ctx=ast.Load()),ast.Name(id=epochs,ctx=ast.Load())],keywords=[])
   body=[];inner=None;lossvar='epoch_losses' if f.name=='train_model' else 'losses'
   for node in outer.body:
    if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='order' for t in node.targets):node.value=ast.parse('_scp.order if _scp.order is not None else rng.permutation(x_train.shape[0])',mode='eval').body
    if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==lossvar for t in node.targets):node.value=ast.parse('_scp.losses',mode='eval').body
    if isinstance(node,ast.For):
     inner=node;node.iter.args[0]=ast.parse('_scp.cursor',mode='eval').body
     node.body+=_parse(f'_scp.step(epoch,start+BATCH_SIZE,order,history,{lossvar})')
    body.append(node)
   if inner is None:raise ValueError('Original minibatch loop missing')
   body+=_parse('_scp.epoch_done(epoch+1,history)');outer.body=body
  else:
   additions=_parse(f"_scp=__scp_Recovery(model,{opt},rng,{budget},{arg_expr},{original_hash!r})\n{history}=_scp.history")
   outer.target=ast.Name(id='_scp_epoch',ctx=ast.Store());outer.iter=ast.parse('range(_scp.epoch,'+epochs+')',mode='eval').body;inner=next(x for x in outer.body if isinstance(x,ast.For));inner.target=ast.Name(id='_scp_batch',ctx=ast.Store());inner.iter=ast.parse('range(_scp.cursor,'+batches+')',mode='eval').body;inner.body+=_parse(f'_scp.step(_scp_epoch,_scp_batch+1,None,{history},[])');outer.body+=_parse(f'_scp.epoch_done(_scp_epoch+1,{history})')
  # Device transfer is opt-in and part of execution identity. No CUDA API is
  # called for CPU; actual GPU numerical/recovery qualification is deferred.
  # Move model before optimizer construction, preserving optimizer parameter refs.
  preamble=_parse("import os\n_scp_device=os.environ.get('SCP_DEVICE','cpu')")
  for statement in f.body:
   if isinstance(statement,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='model' for t in statement.targets):
    statement.value=ast.Call(func=ast.Attribute(value=statement.value,attr='to',ctx=ast.Load()),args=[ast.Name(id='_scp_device',ctx=ast.Load())],keywords=[]);break
  device=[]
  # Native modules already import os inconsistently: use an explicit injected
  # module import in the transformed function rather than changing producer text.
  if human:
   device+=_parse('x_train=x_train.to(_scp_device)\ny_train=y_train.to(_scp_device)\nmask_train=mask_train.to(_scp_device)\nx_val=x_val.to(_scp_device)\ny_val=y_val.to(_scp_device)\nmask_val=mask_val.to(_scp_device)\ncriterion=criterion.to(_scp_device)')
   # Original batch indices default to CPU; explicit device matches the tensors.
   for n in ast.walk(inner):
    if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='torch' and n.func.attr=='tensor':n.keywords.append(ast.keyword(arg='device',value=ast.Name(id='_scp_device',ctx=ast.Load())))
  else:
   for i,n in enumerate(inner.body):
    if isinstance(n,ast.Assign) and isinstance(n.targets[0],(ast.Tuple,ast.List)):
     names=[t.id for t in n.targets[0].elts if isinstance(t,ast.Name) and t.id in ['x','y','mask']]
     if names:inner.body[i+1:i+1]=_parse('\n'.join(k+'='+k+'.to(_scp_device)' for k in names));break
  f.body[index:index]=device+additions;f.body[0:0]=preamble;changed.append(f.name)
 # Evaluation callers may retain native CPU input tensors. Transfer the input
 # to the explicitly selected model device; on CPU this is the original tensor.
 for c in tree.body:
  if isinstance(c,ast.ClassDef):
   for method in c.body:
    if isinstance(method,ast.FunctionDef) and method.name=='forward' and any(a.arg=='x' for a in method.args.args):method.body[0:0]=_parse('x=x.to(next(self.parameters()).device)')
 ast.fix_missing_locations(tree)
 return compile(tree,str(path),'exec'),dict(source_sha256=original_hash,instrumented_functions=changed,algorithm_changes=[],instrumentation='checkpoint at original optimizer-step boundary; original full-budget evaluation retained')
