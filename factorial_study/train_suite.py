"""Resumable four-arm factorial convection study. Phase tests require frozen global plans.
Use --dry-run before data completion; --smoke-test --smoke-data data/pilot.npz
performs code checks only. Main mode requires the audited full manifest and CUDA.
"""
from __future__ import annotations
import argparse, collections, copy, fcntl, hashlib, json, math, os, platform, random, signal, socket, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from models import build_conditioned_model, autoregressive, convective_flux

STOP_REQUESTED=False
def signal_stop(signum,frame):
    global STOP_REQUESTED
    STOP_REQUESTED=True

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    torch.save(value,temp);os.replace(temp,path)
def load_checkpoint(path):return torch.load(path,map_location='cpu',weights_only=False)
def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def state_sha(model):
    digest=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):digest.update(k.encode());digest.update(v.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def sync(device):
    if device.type=='cuda':torch.cuda.synchronize(device)
def finite_float(value):
    value=float(value)
    return value if math.isfinite(value) else None

def slurm_elapsed(job_id):
    try:
        result=subprocess.run(['sacct','-n','-P','-j',str(job_id),'--format=JobIDRaw,ElapsedRaw'],capture_output=True,text=True,timeout=15,check=True)
        for line in result.stdout.splitlines():
            cells=line.split('|')
            if len(cells)>=2 and cells[0].strip()==str(job_id):return float(cells[1].strip())
    except (OSError,subprocess.SubprocessError,ValueError):pass
    return None

class AllocationBudget:
    """One-GPU allocation walltime ledger, reconciled with Slurm on every restart.
    The current process counts all time, including data loading and idle time.
    Unrecorded time from a killed prior job is recovered from sacct, not reset.
    """
    def __init__(self,path,limit_seconds,allow_local=False,prior_jobs=()):
        if int(os.environ.get('SLURM_RESTART_COUNT','0'))>0:raise RuntimeError('Slurm requeue is disabled for budget integrity. Resume only in a new job ID; use --no-requeue.')
        self.path=Path(path);self.limit=float(limit_seconds);self.started=time.monotonic()
        self.job_limit=float(os.environ['GPU_JOB_BUDGET_SECONDS']) if os.environ.get('GPU_JOB_BUDGET_SECONDS') else None
        self.job_id=os.environ.get('SLURM_JOB_ID')
        if not self.job_id and not allow_local:raise RuntimeError('Production study requires SLURM_JOB_ID for allocation accounting.')
        self.job_id=self.job_id or 'local-'+str(os.getpid())
        previous=json.loads(self.path.read_text()) if self.path.exists() else {'limit_seconds':self.limit,'jobs':{}}
        if previous['limit_seconds']!=self.limit:raise RuntimeError('Budget limit differs from existing ledger; refusing budget reset.')
        self.jobs=previous['jobs'];self.prior=0.
        for job in prior_jobs:self.jobs.setdefault(str(job),{'allocated_seconds':0.,'hostname':'external prior long-study allocation'})
        self.jobs.setdefault(self.job_id,{'allocated_seconds':0.,'hostname':socket.gethostname(),'accounting_pending':True})
        # Register this allocation before any accounting query can fail.
        atomic_json(self.path,{'limit_seconds':self.limit,'jobs':self.jobs,'accounting_pending':True})
        for job,entry in self.jobs.items():
            authoritative=slurm_elapsed(job) if not job.startswith('local-') else entry['allocated_seconds']
            if authoritative is None and job!=self.job_id:
                raise RuntimeError('Cannot reconcile prior GPU allocation '+job+' with sacct; refusing to undercount resumed budget.')
            if authoritative is not None:entry['allocated_seconds']=max(entry['allocated_seconds'],math.ceil(authoritative));entry.pop('accounting_pending',None)
            if job!=self.job_id:self.prior+=entry['allocated_seconds']
        current=slurm_elapsed(self.job_id) if not self.job_id.startswith('local-') else 0.
        if current is None and not allow_local:raise RuntimeError('Cannot read current Slurm allocation time; accounting unavailable.')
        self.base=max(math.ceil(float(current or 0)),self.jobs.get(self.job_id,{}).get('allocated_seconds',0.))
        self.jobs.setdefault(self.job_id,{'allocated_seconds':self.base,'hostname':socket.gethostname()})
        self.save()
    @property
    def used(self):return self.prior+self.base+time.monotonic()-self.started
    @property
    def remaining(self):return max(0.,self.limit-self.used)
    def save(self):
        self.jobs[self.job_id]['allocated_seconds']=math.ceil(self.base+time.monotonic()-self.started)
        atomic_json(self.path,{'limit_seconds':self.limit,'allocated_gpu_seconds':self.used,'accounting':'one allocated GPU; scheduler reconciled cumulative job walltime; no reset on resume','jobs':self.jobs})
    def should_stop(self,reserve=120):
        job_remaining=float('inf') if self.job_limit is None else self.job_limit-(self.base+time.monotonic()-self.started)
        return STOP_REQUESTED or self.remaining<=reserve or job_remaining<=120

class Catalog:
    def __init__(self,path,protocol,require_complete=True):
        self.path=Path(path).resolve();self.base=self.path.parent;self.manifest=json.loads(self.path.read_text())
        m=self.manifest
        if require_complete:
            if m.get('schema_version')!=1:raise RuntimeError('Unsupported full-data schema version')
            if not m.get('dataset_hash'):raise RuntimeError('Missing data identity hash')
            identity={'trajectories':[{k:r[k] for k in ('id','sha256','rayleigh','amplitude','group_id','split','times','q_native','q_coarse','source_url','source_row')} for r in m['trajectories']],
                'channels':m['channels'],'normalization':m['normalization'],'x':m['x'],'y':m['y'],'audit_sha256':m['audit_sha256']}
            bound=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
            if bound!=m['dataset_hash']:raise RuntimeError('Manifest data identity checksum mismatch')
            if m.get('status')!='complete' or m.get('group_audit_passed') is not True:raise RuntimeError('Full manifest must be complete with cross-regime group audit passed.')
            if len(m['trajectories'])!=protocol['data']['trajectory_count']:raise RuntimeError('Wrong trajectory count')
        self.records=m['trajectories'];self.norm=m['normalization'];self.y=np.asarray(m['y'],dtype=np.float32)
        self.mean=np.asarray(self.norm['channel_mean'],dtype=np.float32);self.std=np.asarray(self.norm['channel_std'],dtype=np.float32)
        if not(np.isfinite(self.mean).all() and np.isfinite(self.std).all() and (self.std>1e-10).all()):raise ValueError('Invalid train normalization')
        self.by_split={name:[r for r in self.records if r['split']==name] for name in ['train','val','test']}
        self.by_physical_key={(float(r['rayleigh']),float(r['amplitude']),int(r['group_id'])):r for r in self.records}
        if require_complete:
            if [len(self.by_split[k]) for k in ['train','val','test']]!=protocol['data']['split_trajectory_counts']:raise RuntimeError('Wrong split counts')
            groups=[set(r['group_id'] for r in self.by_split[k]) for k in ['train','val','test']]
            if any(groups[i]&groups[j] for i in range(3) for j in range(i)):raise RuntimeError('Noise groups leak across splits')
        self.rayleighs=sorted(set(float(r['rayleigh']) for r in self.records));self.q_scale={}
        for ra in self.rayleighs:
            entry=self.norm.get('q_by_rayleigh',{}).get(str(int(ra)))
            value=entry['std'] if entry is not None else self.norm['q_std_by_rayleigh'][str(float(ra))]
            if not math.isfinite(float(value)) or float(value)<0:raise RuntimeError('Invalid per-Rayleigh train flux scale')
            self.q_scale[ra]=max(float(value),protocol['optimization']['flux_scale_floor'])
        for r in self.records:
            file=self.base/r['path']
            if not file.is_file():raise FileNotFoundError(file)
            header=np.load(file,mmap_mode='r',allow_pickle=False)
            expected=(protocol['data']['frames_per_trajectory'],4,*protocol['data']['resolution'])
            if header.shape!=expected or header.dtype!=np.float32:raise RuntimeError('Unexpected array shape/dtype: '+str(file))
        if require_complete:
            if self.rayleighs!=protocol['data']['rayleigh_numbers']:raise RuntimeError('Rayleigh coverage mismatch')
            for split,expected_groups in [('train',protocol['data']['train_group_ids']),('val',protocol['data']['validation_group_ids']),('test',protocol['data']['test_group_ids'])]:
                actual={(float(r['rayleigh']),float(r['amplitude']),int(r['group_id'])) for r in self.by_split[split]}
                expected={(ra,am,g) for ra in self.rayleighs for am in protocol['data']['amplitudes'] for g in expected_groups}
                if actual!=expected or len(actual)!=len(self.by_split[split]):raise RuntimeError('Missing or duplicated regime/amplitude/group combination')
    def mmap(self,record):return np.load(self.base/record['path'],mmap_mode='r',allow_pickle=False)

class StreamWindows(Dataset):
    """Index-based random sampling makes prefetch and restart order reproducible."""
    def __init__(self,catalog,seed,start_sample,count,first_target):
        self.base=catalog.base;self.mean=catalog.mean;self.std=catalog.std;self.scales=catalog.q_scale
        self.ras=sorted(set(float(r['rayleigh']) for r in catalog.by_split['train']))
        self.by_ra={ra:[r for r in catalog.by_split['train'] if float(r['rayleigh'])==ra] for ra in self.ras}
        self.seed=int(seed);self.start_sample=int(start_sample);self.count=int(count);self.first_target=first_target;self.cache=collections.OrderedDict()
    def __len__(self):return self.count
    def __getitem__(self,index):
        absolute=self.start_sample+int(index)
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,absolute]))
        ra=self.ras[int(rng.integers(len(self.ras)))];records=self.by_ra[ra];record=records[int(rng.integers(len(records)))]
        key=record['path']
        if key not in self.cache:
            self.cache[key]=np.load(self.base/key,mmap_mode='r',allow_pickle=False)
            if len(self.cache)>4:self.cache.popitem(last=False)
        array=self.cache[key];target=int(rng.integers(self.first_target,array.shape[0]-4+1))
        block=((np.asarray(array[target-4:target+4],dtype=np.float32)-self.mean[None,:,None,None])/self.std[None,:,None,None]).astype(np.float32)
        return torch.from_numpy(block[:4]),torch.from_numpy(block[4:]),np.float32(math.log10(ra)),np.float32(self.scales[ra])

def create_model(catalog,protocol,device,spec=None):
    projection=bool((spec or {}).get('project_mean_uy',False))
    return build_conditioned_model(catalog.y,protocol['model'],channel_mean=catalog.mean,channel_std=catalog.std,projection=projection).to(device)
def norm_tensors(catalog,device):
    return torch.tensor(catalog.mean,device=device).reshape(1,1,4,1,1),torch.tensor(catalog.std,device=device).reshape(1,1,4,1,1)
def losses(pred,target,mean,std,scales,weight):
    field=F.mse_loss(pred,target)
    flux=((convective_flux(pred,mean,std)-convective_flux(target,mean,std))/scales[:,None]).square().mean()
    return field+weight*flux,field,flux

def fixed_validation_data(catalog,protocol):
    result=[]
    for record in catalog.by_split['val']:
        array=catalog.mmap(record);ra=float(record['rayleigh'])
        for t in protocol['validation']['targets']:
            block=((np.asarray(array[t-4:t+4],dtype=np.float32)-catalog.mean[None,:,None,None])/catalog.std[None,:,None,None]).astype(np.float32)
            result.append((block[:4],block[4:],math.log10(ra),catalog.q_scale[ra]))
    return result

@torch.no_grad()
def validate(model,records,protocol,device,mean,std,stop_check=None):
    model.eval();field_total=flux_total=0.;batch=protocol['validation']['batch_size']
    for start in range(0,len(records),batch):
        if stop_check is not None:stop_check()
        chunk=records[start:start+batch]
        ctx=torch.from_numpy(np.stack([c[0] for c in chunk])).to(device);target=torch.from_numpy(np.stack([c[1] for c in chunk])).to(device)
        ra=torch.tensor([c[2] for c in chunk],dtype=torch.float32,device=device);scale=torch.tensor([c[3] for c in chunk],dtype=torch.float32,device=device)
        pred=autoregressive(model,ctx,ra,4);_,field,flux=losses(pred,target,mean,std,scale,0.)
        field_total+=float(field)*len(chunk);flux_total+=float(flux)*len(chunk)
    return field_total/len(records),flux_total/len(records)

def provenance(catalog,protocol,protocol_path,device):
    scientific_protocol=copy.deepcopy(protocol);scientific_protocol['data'].pop('manifest',None)
    return {'manifest_sha256':sha(catalog.path),'dataset_hash':catalog.manifest.get('dataset_hash'),'phase_id':protocol.get('phase_id'),
        'effective_phase_protocol_sha256':hashlib.sha256(json.dumps(scientific_protocol,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),'protocol_sha256':sha(protocol_path),'trainer_sha256':sha(__file__),
        'model_source_sha256':sha(Path(__file__).with_name('models.py')),'torch_version':torch.__version__,'numpy_version':np.__version__,
        'python_version':platform.python_version(),'hostname':socket.gethostname(),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
        'device':str(device),'gpu_name':torch.cuda.get_device_name(device) if device.type=='cuda' else None,'cuda_runtime':torch.version.cuda,
        'command':' '.join([sys.executable,*sys.argv]),'precision':'float32/complex64 model, float64 reported selected-horizon metrics',
        'evidence':'computed when a stage completes; finite samples and seeds do not establish a theorem'}

def train_run(run_dir,spec,catalog,protocol,prov,device,budget,validation_records,workers):
    run_dir=Path(run_dir);run_dir.mkdir(parents=True,exist_ok=True)
    summary_path=run_dir/'training_summary.json'
    config={'spec':spec,'provenance':prov,'model':protocol['model'],'optimization':protocol['optimization'],
        'validation':protocol['validation'],'data_stream':'uniform Ra, then uniform training trajectory, then uniform target24..196; stateless seed+absolute sample index',
        'normalization':catalog.norm,'checkpoint_rule':'minimum common four-step validation field MSE, including step0'}
    cfg_path=run_dir/'frozen_config.json'
    if cfg_path.exists():
        previous=json.loads(cfg_path.read_text())
        for key in ['spec','model','optimization','validation','normalization']:
            if previous[key]!=config[key]:raise RuntimeError('Immutable run configuration changed: '+key)
        for key in ['manifest_sha256','protocol_sha256','trainer_sha256','model_source_sha256','effective_phase_protocol_sha256']:
            if previous['provenance'][key]!=prov[key]:raise RuntimeError('Source/data/protocol changed on resume: '+key)
        config=previous
    else:atomic_json(cfg_path,config)
    if summary_path.exists():
        summary=json.loads(summary_path.read_text())
        if summary['status']=='complete':
            if sha(run_dir/'best.pt')!=summary['best_checkpoint_sha256']:raise RuntimeError('Completed checkpoint hash changed')
            return summary
    clock_path=run_dir/'run_clock.json'
    if clock_path.exists():run_clock=json.loads(clock_path.read_text())
    else:run_clock={'started_at_allocated_gpu_seconds':budget.used};atomic_json(clock_path,run_clock)
    seed_all(spec['seed']);model=create_model(catalog,protocol,device,spec);initial_hash=state_sha(model)
    optimizer=torch.optim.Adam(model.parameters(),lr=protocol['optimization']['learning_rate'])
    mean,std=norm_tensors(catalog,device);step=0;run_seconds=0.;best_value=float('inf');best_step=0;history=[]
    latest=run_dir/'latest.pt'
    if latest.exists():
        saved=load_checkpoint(latest);model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);step=saved['step']
        run_seconds=saved['run_seconds'];best_value=saved['best_value'];best_step=saved['best_step'];history=saved['history']
        random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng']);torch.set_rng_state(saved['torch_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(saved['cuda_rng'])
    else:
        atomic_json(run_dir/'initialization.json',{'seed':spec['seed'],'state_sha256':initial_hash,'model':model.specification()})
    began=time.monotonic();last_save=began;last_val_step=int(history[-1]['step']) if history else -1
    def elapsed():return budget.used-run_clock['started_at_allocated_gpu_seconds']
    def save_latest():
        atomic_torch(latest,{'model':cpu_state(model),'optimizer':optimizer.state_dict(),'step':step,'run_seconds':elapsed(),
            'best_value':best_value,'best_step':best_step,'history':history,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
            'data_next_sample':step*protocol['optimization']['batch_size'],'config':config})
        budget.save()
    def guard_validation():
        if budget.should_stop(spec.get('global_reserve_seconds',120)) or elapsed()>=spec['max_seconds'] or budget.used>=spec.get('absolute_allocated_deadline',float('inf')):
            save_latest();raise RuntimeError('Cumulative stage/run/allocation deadline reached during validation; checkpoint saved')
    if not history:
        value,flux=validate(model,validation_records,protocol,device,mean,std,stop_check=guard_validation)
        if not math.isfinite(value):raise RuntimeError('Initial validation is nonfinite')
        best_value=value;history.append({'step':0,'train_field_mse':None,'train_flux_scaled_mse':None,'validation_field_mse':value,'validation_flux_scaled_mse':flux,'run_seconds':elapsed()})
        atomic_torch(run_dir/'best.pt',{'model':cpu_state(model),'step':0,'validation_field_mse':value,'config':config});save_latest()
    # A signal can interrupt validation after the optimizer step was safely
    # checkpointed. Replay that scheduled validation before further updates or
    # declaring completion; do not select from a partial validation ensemble.
    if history and step>int(history[-1]['step']) and (step%protocol['validation']['interval_steps']==0 or step==spec['steps']):
        value,val_flux=validate(model,validation_records,protocol,device,mean,std,stop_check=guard_validation)
        if not math.isfinite(value):raise RuntimeError('Nonfinite resumed validation objective')
        history.append({'step':step,'train_field_mse':None,'train_flux_scaled_mse':None,'validation_field_mse':value,
            'validation_flux_scaled_mse':val_flux,'run_seconds':elapsed(),'replayed_after_interruption':True})
        last_val_step=step
        if value<best_value:
            best_value=value;best_step=step;atomic_torch(run_dir/'best.pt',{'model':cpu_state(model),'step':step,'validation_field_mse':value,'config':config})
        atomic_json(run_dir/'history.json',history);save_latest()
    batch=protocol['optimization']['batch_size'];remaining=max(0,spec['steps']-step)
    dataset=StreamWindows(catalog,spec['seed'],step*batch,remaining*batch,protocol['optimization']['first_target'])
    loader_args={'batch_size':batch,'shuffle':False,'num_workers':workers,'pin_memory':device.type=='cuda'}
    if workers:loader_args.update({'multiprocessing_context':'spawn','prefetch_factor':2,'persistent_workers':True})
    loader=DataLoader(dataset,**loader_args)
    sums=np.zeros(2);count=0;status='complete'
    for context,target,ra,scales in loader:
        if budget.should_stop(spec.get('global_reserve_seconds',120)) or elapsed()>=spec['max_seconds'] or budget.used>=spec.get('absolute_allocated_deadline',float('inf')):
            status='interrupted_or_budget_limited';break
        model.train();context=context.to(device,non_blocking=True);target=target.to(device,non_blocking=True);ra=ra.to(device);scales=scales.to(device)
        # Predeclared cosine decay, reproducible from step/total_steps on resume.
        lr0=protocol['optimization']['learning_rate'];lr_min=protocol['optimization'].get('minimum_learning_rate',lr0*.01)
        learning_rate=lr_min+(lr0-lr_min)*.5*(1+math.cos(math.pi*step/max(1,spec['steps'])))
        for group in optimizer.param_groups:group['lr']=learning_rate
        optimizer.zero_grad(set_to_none=True);pred=autoregressive(model,context,ra,spec['unroll_steps'])
        loss,field,flux=losses(pred,target[:,:spec['unroll_steps']],mean,std,scales,spec['lambda_flux'])
        if not torch.isfinite(loss):save_latest();raise RuntimeError('Nonfinite training objective in '+str(run_dir))
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),protocol['optimization']['gradient_clip_norm'],error_if_nonfinite=True);optimizer.step();step+=1
        sums+=np.array([float(field.detach()),float(flux.detach())]);count+=1
        if step%protocol['validation']['interval_steps']==0 or step==spec['steps']:
            value,val_flux=validate(model,validation_records,protocol,device,mean,std,stop_check=guard_validation);last_val_step=step
            if not math.isfinite(value):save_latest();raise RuntimeError('Nonfinite validation objective in '+str(run_dir))
            row={'step':step,'train_field_mse':float(sums[0]/count),'train_flux_scaled_mse':float(sums[1]/count),
                 'validation_field_mse':value,'validation_flux_scaled_mse':val_flux,'learning_rate':learning_rate,'run_seconds':elapsed()}
            history.append(row);sums[:]=0;count=0
            if value<best_value:
                best_value=value;best_step=step;atomic_torch(run_dir/'best.pt',{'model':cpu_state(model),'step':step,'validation_field_mse':value,'config':config})
            atomic_json(run_dir/'history.json',history)
            print(json.dumps({'run':run_dir.name,**row,'gpu_budget_used_seconds':budget.used}),flush=True)
        if time.monotonic()-last_save>=120 or step==spec['steps'] or STOP_REQUESTED:
            save_latest();last_save=time.monotonic()
    del loader
    if step<spec['steps']:status='interrupted_or_budget_limited'
    save_latest()
    summary={'status':status,'steps_completed':step,'steps_planned':spec['steps'],'last_validation_step':int(history[-1]['step']),'best_step':best_step,'best_four_step_validation_field_mse':best_value,
        'run_seconds':elapsed(),'best_checkpoint_sha256':sha(run_dir/'best.pt'),'initialization_sha256':initial_hash,
        'sampler_seed':spec['seed'],'sampler_next_sample':step*batch,'spec':spec,'gpu_allocated_seconds_total':budget.used}
    atomic_json(summary_path,summary)
    return summary


def field_metrics(pred,reference,std):
    p=pred.astype(np.float64);r=reference.astype(np.float64);error=p-r
    nrmse=np.sqrt(np.mean((error/std[None,:,None,None])**2,axis=(1,2,3)))
    mse=np.mean(error**2,axis=(-2,-1));variance=np.var(r,axis=(-2,-1),ddof=1)
    vrmse=np.sqrt(mse/(variance+1e-7)).mean(axis=1)
    qp=np.mean(p[:,0]*p[:,2],axis=(-2,-1));qr=np.mean(r[:,0]*r[:,2],axis=(-2,-1))
    uy_bar=p[:,2].mean(axis=-2);reference_uy_bar=r[:,2].mean(axis=-2)
    mean_flow_q=(p[:,0].mean(axis=-2)*uy_bar).mean(axis=-1)
    reference_mean_flow_q=(r[:,0].mean(axis=-2)*reference_uy_bar).mean(axis=-1)
    kp=.5*np.mean(p[:,1]**2+p[:,2]**2,axis=(-2,-1));kr=.5*np.mean(r[:,1]**2+r[:,2]**2,axis=(-2,-1))
    ep=np.mean(np.abs(np.fft.rfft(p[:,1:3],axis=-2,norm='ortho'))**2,axis=(0,1,3))
    er=np.mean(np.abs(np.fft.rfft(r[:,1:3],axis=-2,norm='ortho'))**2,axis=(0,1,3))
    ep/=p.shape[-2];er/=r.shape[-2]
    stop=-1 if p.shape[-2]%2==0 else None
    ep[1:stop]*=2;er[1:stop]*=2
    return {'nrmse':nrmse,'vrmse':vrmse,'q_pred':qp,'q_reference':qr,'kinetic_relative_error':np.abs(kp-kr)/np.maximum(np.abs(kr),1e-12),
            'spectrum_pred':ep,'spectrum_reference':er,
            'horizontal_mean_uy_rms':np.sqrt(np.mean(uy_bar**2,axis=-1)),
            'reference_horizontal_mean_uy_rms':np.sqrt(np.mean(reference_uy_bar**2,axis=-1)),
            'q_mean_flow_component':mean_flow_q,'q_covariance_component':qp-mean_flow_q,
            'reference_q_mean_flow_component':reference_mean_flow_q,'reference_q_covariance_component':qr-reference_mean_flow_q}

@torch.no_grad()
def evaluate(run_dir,catalog,protocol,device,budget,split='test',max_seconds=None,save_fields=True):
    run_dir=Path(run_dir);destination=run_dir/('test_metrics.json' if split=='test' else 'validation_rollout_metrics.json')
    reference_hashes=({'coarse':sha(catalog.reference_coarse.path),'native':sha(catalog.reference_native.path)} if hasattr(catalog,'reference_coarse') else {})
    if destination.exists():
        cached=json.loads(destination.read_text())
        if cached['checkpoint_sha256']!=sha(run_dir/'best.pt') or cached['split']!=split or cached['manifest_sha256']!=sha(catalog.path) or cached.get('reference_manifest_sha256',{})!=reference_hashes:raise RuntimeError('Evaluation cache provenance changed')
        return cached
    checkpoint=load_checkpoint(run_dir/'best.pt');model=create_model(catalog,protocol,device,checkpoint['config']['spec']);model.load_state_dict(checkpoint['model']);model.eval()
    origin=protocol['evaluation']['origins'][0];horizons=protocol['evaluation']['horizons'];maxh=max(horizons)
    selected_records=catalog.by_split[split];by_ra={};started=time.monotonic();inference_seconds=0.;all_pred=[];all_ref=[];all_persist=[];all_ids=[]
    mean=torch.tensor(catalog.mean,device=device).reshape(1,4,1,1);std=torch.tensor(catalog.std,device=device).reshape(1,4,1,1)
    for ra in catalog.rayleighs:
        records=[r for r in selected_records if float(r['rayleigh'])==ra];predictions=[];references=[];persists=[]
        for offset in range(0,len(records),2):
            if budget.should_stop(120) or (max_seconds is not None and time.monotonic()-started>=max_seconds):
                budget.save();raise RuntimeError('Evaluation time budget exhausted before completing all ensembles')
            group=records[offset:offset+2];arrays=[catalog.mmap(r) for r in group]
            raw=np.stack([np.asarray(a[origin-3:origin+1]) for a in arrays]);normalized=(raw-catalog.mean[None,None,:,None,None])/catalog.std[None,None,:,None,None]
            context=torch.from_numpy(normalized.astype(np.float32)).to(device);condition=torch.full((len(group),),math.log10(ra),device=device)
            outputs={};sync(device);tic=time.monotonic()
            for h in range(1,maxh+1):
                if h%10==0 and (budget.should_stop(120) or (max_seconds is not None and time.monotonic()-started>=max_seconds)):raise RuntimeError('GPU or evaluation-stage budget reached during autoregressive evaluation')
                pred=model(context,condition);context=torch.cat((context[:,1:],pred[:,None]),dim=1)
                if h in horizons:outputs[h]=(pred*std+mean).cpu().numpy()
            sync(device);inference_seconds+=time.monotonic()-tic
            predictions.append(np.stack([outputs[h] for h in horizons],axis=1))
            references.append(np.stack([np.stack([np.asarray(a[origin+h]) for h in horizons]) for a in arrays]))
            persists.append(np.stack([np.repeat(np.asarray(a[origin])[None],len(horizons),axis=0) for a in arrays]))
        pred=np.concatenate(predictions);reference=np.concatenate(references);persistence=np.concatenate(persists)
        all_pred.append(pred);all_ref.append(reference);all_persist.append(persistence);all_ids.extend([r['id'] for r in records])
        entry={'trajectory_count':len(records),'independent_noise_groups':len(set(r['group_id'] for r in records)),'q_scale_training':catalog.q_scale[ra],'horizons':{}}
        for hi,h in enumerate(horizons):
            result={}
            for name,values in [('model',pred[:,hi]),('persistence',persistence[:,hi])]:
                valid=np.isfinite(values).all(axis=(1,2,3));failures=int((~valid).sum())
                if failures:
                    result[name]={'status':'nonfinite_rollout','nonfinite_trajectories':failures,'no_failed_cases_discarded':True};continue
                measure=field_metrics(values,reference[:,hi],catalog.std);difference=measure['q_pred']-measure['q_reference']
                w1=float(np.mean(np.abs(np.sort(measure['q_pred'])-np.sort(measure['q_reference']))))
                per_group={}
                for gid in sorted(set(r['group_id'] for r in records)):
                    inds=[i for i,r in enumerate(records) if r['group_id']==gid]
                    per_group[str(gid)]={'field_nrmse':float(measure['nrmse'][inds].mean()),'q_mae':float(np.abs(difference[inds]).mean()),'q_bias':float(difference[inds].mean()),
                        'horizontal_mean_uy_rms_mean':float(measure['horizontal_mean_uy_rms'][inds].mean()),'reference_horizontal_mean_uy_rms_mean':float(measure['reference_horizontal_mean_uy_rms'][inds].mean()),
                        'q_mean_flow_component_mean':float(measure['q_mean_flow_component'][inds].mean()),'q_mean_flow_component_abs_mean':float(np.abs(measure['q_mean_flow_component'][inds]).mean()),
                        'q_covariance_component_mean':float(measure['q_covariance_component'][inds].mean()),'reference_q_mean_flow_component_mean':float(measure['reference_q_mean_flow_component'][inds].mean()),'reference_q_covariance_component_mean':float(measure['reference_q_covariance_component'][inds].mean())}
                common={}
                if hasattr(catalog,'reference_coarse'):
                    coarse_catalog=catalog.reference_coarse;native_catalog=catalog.reference_native
                    coarse_records=[coarse_catalog.by_physical_key[(float(r['rayleigh']),float(r['amplitude']),int(r['group_id']))] for r in records]
                    native_records=[native_catalog.by_physical_key[(float(r['rayleigh']),float(r['amplitude']),int(r['group_id']))] for r in records]
                    native_q=np.asarray([r['q_native'][origin+h] for r in native_records],dtype=np.float64)
                    coarse_true=np.stack([np.asarray(coarse_catalog.mmap(r)[origin+h],dtype=np.float64) for r in coarse_records])
                    fx=values.shape[-2]//coarse_true.shape[-2];fy=values.shape[-1]//coarse_true.shape[-1]
                    if fx not in (1,2) or fy!=fx:raise RuntimeError('Unsupported cross-resolution block average')
                    common_prediction=values.astype(np.float64).reshape(len(values),4,coarse_true.shape[-2],fx,coarse_true.shape[-1],fy).mean(axis=(3,5))
                    common_field=np.sqrt(np.mean(((common_prediction-coarse_true)/coarse_catalog.std[None,:,None,None])**2,axis=(1,2,3)))
                    native_difference=measure['q_pred']-native_q
                    native_w1=float(np.mean(np.abs(np.sort(measure['q_pred'])-np.sort(native_q))))
                    coarse_q=np.asarray([r['q_coarse'][origin+h] for r in coarse_records],dtype=np.float64)
                    common={'common_native_reference_q_w1':native_w1,'common_native_reference_q_w1_train_scaled':native_w1/native_catalog.q_scale[ra],
                        'common_native_reference_q_mae':float(np.abs(native_difference).mean()),'common_native_reference_q_bias':float(native_difference.mean()),
                        'common_coarse_grid_field_nrmse':float(common_field.mean()),'reference_native_vs_coarse_flux_mae':float(np.abs(native_q-coarse_q).mean()),
                        'common_coarse_grid_field_nrmse_by_trajectory':common_field.tolist(),
                        'common_flux_reference':'Native-grid reference q_c; normalized using native-training per-Rayleigh q standard deviation',
                        'common_field_reference':'Native predictions averaged2x2 when needed; coarse reference and coarse-training channel scales for every model'}
                result[name]={'status':'finite','nonfinite_trajectories':0,**common,'field_nrmse':float(measure['nrmse'].mean()),
                    'well_vrmse':float(measure['vrmse'].mean()),'q_w1':w1,'q_w1_train_scaled':w1/catalog.q_scale[ra],
                    'q_mae':float(np.abs(difference).mean()),'q_bias':float(difference.mean()),'kinetic_energy_relative_error':float(measure['kinetic_relative_error'].mean()),
                    'mean_flow_diagnostics':{'horizontal_mean_uy_rms_mean':float(measure['horizontal_mean_uy_rms'].mean()),'horizontal_mean_uy_rms_max':float(measure['horizontal_mean_uy_rms'].max()),
                        'reference_horizontal_mean_uy_rms_mean':float(measure['reference_horizontal_mean_uy_rms'].mean()),
                        'reference_q_mean_flow_component_mean':float(measure['reference_q_mean_flow_component'].mean()),
                        'reference_q_mean_flow_component_abs_mean':float(np.abs(measure['reference_q_mean_flow_component']).mean()),
                        'reference_q_covariance_component_mean':float(measure['reference_q_covariance_component'].mean()),
                        'q_mean_flow_component_mean':float(measure['q_mean_flow_component'].mean()),'q_mean_flow_component_abs_mean':float(np.abs(measure['q_mean_flow_component']).mean()),
                        'q_covariance_component_mean':float(measure['q_covariance_component'].mean()),
                        'counterfactual_projected_q_mae':float(np.abs(measure['q_covariance_component']-measure['q_reference']).mean()),
                        'counterfactual_scope':'Posthoc diagnostic only; not a separate trained arm or autoregressive projected rollout'},
                    'horizontal_energy_wavenumber_index':list(range(len(measure['spectrum_pred']))),'spectrum_convention':'One-sided rFFT with interior modes doubled; sum equals spatial mean kinetic energy; angular k=2pi*n/4.',
                    'horizontal_energy_spectrum_prediction':measure['spectrum_pred'].tolist(),'horizontal_energy_spectrum_reference':measure['spectrum_reference'].tolist(),
                    'per_trajectory':[{ 'id':r['id'],'noise_group':r['group_id'],'amplitude':r['amplitude'],'field_nrmse':float(measure['nrmse'][i]),'q_prediction':float(measure['q_pred'][i]),'q_reference':float(measure['q_reference'][i]),'horizontal_mean_uy_rms':float(measure['horizontal_mean_uy_rms'][i]),
                        'q_mean_flow_component':float(measure['q_mean_flow_component'][i]),'q_covariance_component':float(measure['q_covariance_component'][i]),
                        'reference_horizontal_mean_uy_rms':float(measure['reference_horizontal_mean_uy_rms'][i]),'reference_q_mean_flow_component':float(measure['reference_q_mean_flow_component'][i]),'reference_q_covariance_component':float(measure['reference_q_covariance_component'][i])} for i,r in enumerate(records)],'by_noise_group':per_group}
            entry['horizons'][str(h)]=result
        by_ra[str(int(ra))]=entry;budget.save()
    macro={}
    for h in horizons:
        macro[str(h)]={}
        for name in ['model','persistence']:
            values=[entry['horizons'][str(h)][name] for entry in by_ra.values()]
            if any(v['status']!='finite' for v in values):macro[str(h)][name]={'status':'nonfinite_rollout','scaled_w1':None,'field_nrmse':None}
            else:macro[str(h)][name]={'status':'finite','scaled_w1':float(np.mean([v['q_w1_train_scaled'] for v in values])),
                'field_nrmse':float(np.mean([v['field_nrmse'] for v in values])),'raw_w1_macro':float(np.mean([v['q_w1'] for v in values]))}
            if all(v['status']=='finite' and 'common_native_reference_q_w1_train_scaled' in v for v in values):
                macro[str(h)][name]['common_native_reference_scaled_w1']=float(np.mean([v['common_native_reference_q_w1_train_scaled'] for v in values]))
                macro[str(h)][name]['common_coarse_grid_field_nrmse']=float(np.mean([v['common_coarse_grid_field_nrmse'] for v in values]))
    metrics={'evidence':'computed descriptive finite-ensemble results, not stationary-distribution or statistical-significance claims','split':split,'manifest_sha256':sha(catalog.path),'reference_manifest_sha256':reference_hashes,
        'origin':origin,'horizons':horizons,'selected_step':checkpoint['step'],'checkpoint_sha256':sha(run_dir/'best.pt'),
        'macro_by_horizon':macro,'by_rayleigh':by_ra,'inference_seconds':inference_seconds,'autoregressive_field_updates':len(selected_records)*maxh,
        'seconds_per_trajectory_forecast_step':inference_seconds/(len(selected_records)*maxh),'evaluation_seconds':time.monotonic()-started,
        'field_nrmse_definition':'Per-trajectory sqrt(mean(((pred-ref)/train_channel_std)^2)); mean trajectories within Ra, then mean Ra.',
        'w1_definition':'Mean absolute difference between sorted equal-mass predicted/reference scalar flux samples at the same forecast frame horizon, separately per Ra; each trajectory retains its recorded snapshot times in the manifest.',
        'mean_flow_decomposition':'q = mean_y(mean_x b * mean_x uy) + mean_y(mean_x((b-mean_x b)*(uy-mean_x uy))); diagnostics do not alter predictions or targets.',
        'flux_definition':'Arithmetic spatial mean of unnormalized nondimensional b*uy on the phase-specific declared grid; no failed rollout clipping/discarding.'}
    if save_fields:
        np.savez_compressed(run_dir/(split+'_selected_fields.npz'),prediction=np.concatenate(all_pred),reference=np.concatenate(all_ref),persistence=np.concatenate(all_persist),
            trajectory_ids=np.asarray(all_ids,dtype='U'),horizons=np.asarray(horizons),origin=np.array(origin),channel_std=catalog.std)
    atomic_json(destination,metrics);budget.save();return metrics

def conservative_steps(seconds,cost,initial_validation_seconds):
    value=int(max(0.,seconds-2*initial_validation_seconds)/cost)
    if value<1:raise RuntimeError('Measured throughput cannot fit even one update in the declared budget')
    return (value//100)*100 if value>=100 else value

def arm_spec(protocol,arm):
    expected={'field':(0.,False),'flux':(.01,False),'projected_field':(0.,True),'projected_flux':(.01,True)}
    if arm not in expected:raise ValueError('Unknown factorial arm '+arm)
    weight,projection=expected[arm]
    recorded=protocol.get('variant_specs',{}).get(arm,{})
    if recorded and (float(recorded['lambda_flux'])!=weight or bool(recorded['project_mean_uy'])!=projection):raise RuntimeError('Factorial arm definition mismatch')
    return {'variant':arm,'lambda_flux':weight,'project_mean_uy':projection,'unroll_steps':4}

def calibrate(output,catalog,protocol,prov,device,budget,validation_records,workers,allocated_deadline=None):
    path=output/'calibration_plan.json'
    if path.exists():
        plan=json.loads(path.read_text())
        for key in ['manifest_sha256','protocol_sha256','trainer_sha256','model_source_sha256','effective_phase_protocol_sha256']:
            if plan['provenance'][key]!=prov[key]:raise RuntimeError('Calibration provenance changed')
        return plan
    started=time.monotonic();costs={};batch=protocol['optimization']['batch_size'];mean,std=norm_tensors(catalog,device)
    reserve=protocol['budget']['reserve_final_evaluation_seconds']+protocol['budget']['reserve_shutdown_and_overhead_seconds']
    def guard():
        if budget.should_stop(reserve) or (allocated_deadline is not None and budget.used>=allocated_deadline):raise RuntimeError('Calibration allocation/stage deadline reached')
    for variant in protocol['variants']:
        guard();seed_all(protocol.get('calibration',{}).get('seed',20261114));spec=arm_spec(protocol,variant)
        model=create_model(catalog,protocol,device,spec);optimizer=torch.optim.Adam(model.parameters(),lr=protocol['optimization']['learning_rate'])
        dataset=StreamWindows(catalog,20261114,0,batch*15,protocol['optimization']['first_target'])
        loader_args={'batch_size':batch,'num_workers':workers,'pin_memory':device.type=='cuda'}
        if workers:loader_args.update({'multiprocessing_context':'spawn','prefetch_factor':2})
        loader=DataLoader(dataset,**loader_args);timed_start=None
        for index,(context,target,ra,scales) in enumerate(loader):
            guard()
            if index==3:sync(device);timed_start=time.monotonic()
            context=context.to(device);target=target.to(device);ra=ra.to(device);scales=scales.to(device)
            optimizer.zero_grad(set_to_none=True);pred=autoregressive(model,context,ra,4)
            loss,_,_=losses(pred,target,mean,std,scales,spec['lambda_flux'])
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite calibration loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),protocol['optimization']['gradient_clip_norm'],error_if_nonfinite=True);optimizer.step()
        sync(device);costs[variant]=(time.monotonic()-timed_start)/12
        del loader
    tic=time.monotonic();validate(model,validation_records,protocol,device,mean,std,stop_check=guard);sync(device);validation_seconds=time.monotonic()-tic
    context=torch.from_numpy(np.stack([validation_records[i][0] for i in range(2)])).to(device)
    ra=torch.tensor([validation_records[i][2] for i in range(2)],dtype=torch.float32,device=device)
    sync(device);tic=time.monotonic()
    with torch.no_grad():
        for h in range(100):
            if h%10==0:guard()
            pred=model(context,ra);context=torch.cat((context[:,1:],pred[:,None]),dim=1)
    sync(device);estimate_eval=(time.monotonic()-tic)*math.ceil(len(catalog.by_split['val'])/2)*1.5+30
    effective={v:(costs[v]+validation_seconds/protocol['validation']['interval_steps'])*1.15 for v in costs}
    shared=max(effective.values());target=min(protocol['principal']['target_training_validation_seconds'],.8*protocol['principal']['max_seconds_per_run'])
    steps=conservative_steps(target,shared,validation_seconds)
    plan={'provenance':prov,'training_step_seconds':costs,'validation_four_step_seconds':validation_seconds,
        'validation_100_step_evaluation_seconds_estimate':estimate_eval,'effective_step_seconds_with_validation_and_safety':effective,
        'principal_steps':{v:steps for v in protocol['variants']},'common_steps_all_four_arms':steps,
        'target_training_validation_seconds':target,'calibration_seconds':time.monotonic()-started,
        'notes':'Timing only; all four arms use slowest-arm common count; both grids frozen before any test; no lambda search.'}
    guard();atomic_json(path,plan);budget.save();return plan


def verify_test_gate(output,principal_specs,prov):
    summaries=[]
    for name,spec in principal_specs:
        path=output/'principal'/name/'training_summary.json'
        if not path.exists():raise RuntimeError('Phase test gate closed: missing principal run '+name)
        summary=json.loads(path.read_text());cfg=json.loads((path.parent/'frozen_config.json').read_text())
        if summary['status']!='complete' or summary['steps_completed']!=spec['steps'] or summary.get('last_validation_step')!=spec['steps'] or summary['spec']!=spec:raise RuntimeError('Phase test gate closed: incomplete/mismatched run '+name)
        for key in ['manifest_sha256','protocol_sha256','trainer_sha256','model_source_sha256','effective_phase_protocol_sha256']:
            if cfg['provenance'][key]!=prov[key]:raise RuntimeError('Phase test gate closed: changed provenance')
        if sha(path.parent/'best.pt')!=summary['best_checkpoint_sha256']:raise RuntimeError('Phase test gate closed: modified checkpoint')
        summaries.append((name,summary))
    seeds=sorted(set(s['seed'] for _,s in principal_specs))
    for seed in seeds:
        quartet=[s for name,s in summaries if s['spec']['seed']==seed]
        if {s['spec']['variant'] for s in quartet}!={'field','flux','projected_field','projected_flux'} or len(quartet)!=4:raise RuntimeError('Incomplete four-arm block')
        for key in ['steps_completed','initialization_sha256','sampler_seed','sampler_next_sample']:
            if len({s[key] for s in quartet})!=1:raise RuntimeError('Four-arm controls differ on '+key)
    return summaries

def summarize_study(output,results,protocol,budget):
    h=str(protocol['evaluation']['primary_horizon']);rows=[]
    comparisons={'flux_without_projection':('field','flux'),'flux_with_projection':('projected_field','projected_flux'),
        'projection_without_flux':('field','projected_field'),'projection_with_flux':('flux','projected_flux')}
    for seed in protocol['training_seeds']:
        values={arm:results[f'{arm}_seed{seed}']['macro_by_horizon'][h]['model'] for arm in protocol['variants']}
        complete=all(v['status']=='finite' for v in values.values());contrasts={}
        for name,(control,intervention) in comparisons.items():
            if values[control]['status']=='finite' and values[intervention]['status']=='finite':
                contrasts[name]={'status':'finite','control':control,'intervention':intervention,
                    'scaled_w1_improvement':values[control]['scaled_w1']-values[intervention]['scaled_w1'],
                    'relative_field_degradation':values[intervention]['field_nrmse']/max(values[control]['field_nrmse'],1e-12)-1}
            else:contrasts[name]={'status':'nonfinite_arm','control':control,'intervention':intervention,'scaled_w1_improvement':None,'relative_field_degradation':None}
        interaction=flux_effect=projection_effect=None
        if complete:
            a,b,c,d=[values[arm]['scaled_w1'] for arm in ['field','flux','projected_field','projected_flux']]
            interaction=(d-c)-(b-a);flux_effect=.5*((b-a)+(d-c));projection_effect=.5*((c-a)+(d-b))
        rows.append({'seed':seed,'status':'finite' if complete else 'nonfinite_rollout','arms':values,'contrasts':contrasts,
            'cost_interaction':interaction,'mean_flux_cost_effect':flux_effect,'mean_projection_cost_effect':projection_effect,'no_failed_seed_discarded':True})
    all_finite=all(r['status']=='finite' for r in rows);guard=protocol['evaluation'].get('field_guardrail_max_relative_degradation',.05);decisions={}
    for name in comparisons:
        if all(r['contrasts'][name]['status']=='finite' for r in rows):
            improvements=[r['contrasts'][name]['scaled_w1_improvement'] for r in rows]
            degradation=[r['contrasts'][name]['relative_field_degradation'] for r in rows]
            decisions[name]={'status':'finite','positive_seeds':sum(x>0 for x in improvements),'median_scaled_w1_improvement':float(np.median(improvements)),
                'median_relative_field_degradation':float(np.median(degradation)),
                'descriptive_guardrail_satisfied':bool(sum(x>0 for x in improvements)>=2 and np.median(improvements)>0 and np.median(degradation)<=guard)}
        else:decisions[name]={'status':'nonfinite_contrast','descriptive_guardrail_satisfied':False,'no_failed_seed_discarded':True}
    uncertainty={}
    for arm in protocol['variants']:
        values=[results[f'{arm}_seed{seed}']['macro_by_horizon'][h]['model'] for seed in protocol['training_seeds']]
        uncertainty[arm]=({key:{'mean':float(np.mean([v[key] for v in values])),'sample_std_across_training_seeds':float(np.std([v[key] for v in values],ddof=1))} for key in ['scaled_w1','field_nrmse']} if all(v['status']=='finite' for v in values) else {'status':'nonfinite seed retained; no finite-only average'})
    summary={'status':'complete','evidence':'computed exploratory factorial finite-ensemble comparison; no significance or stationary-measure claim',
        'primary_horizon':int(h),'paired_seed_factorial':rows,'contrast_decisions':decisions,'training_seed_variability':uncertainty,
        'interaction_definition':'(projected_flux - projected_field) - (flux - field), in macro training-scaled W1 cost units; negative means projection makes the flux intervention more favorable',
        'median_cost_interaction':float(np.median([r['cost_interaction'] for r in rows])) if all_finite else None,
        'negative_interaction_seed_count':sum(r['cost_interaction']<0 for r in rows) if all_finite else None,
        'negative_interaction_consistency':bool(all_finite and sum(r['cost_interaction']<0 for r in rows)>=2 and np.median([r['cost_interaction'] for r in rows])<0),
        'projected_flux_benefit_guardrail':decisions['flux_with_projection']['descriptive_guardrail_satisfied'],
        'joint_negative_interaction_and_projected_flux_benefit':bool(all_finite and sum(r['cost_interaction']<0 for r in rows)>=2 and np.median([r['cost_interaction'] for r in rows])<0 and decisions['flux_with_projection']['descriptive_guardrail_satisfied']),
        'all_four_arms_finite':all_finite,'noise_group_uncertainty':'Two held-out noise groups; seed spread is not a confidence interval over physical initial conditions.',
        'allocated_gpu_seconds':budget.used,'allocated_gpu_hours':budget.used/3600,'report_sources':[str(output/'principal'/name/'test_metrics.json') for name in results]}
    atomic_json(output/'study_summary.json',summary);return summary


def smoke_test(args,protocol,device,budget):
    """Real input fields, very few optimization steps, no scientific test results."""
    path=Path(args.smoke_data);out=Path(args.output);out.mkdir(parents=True,exist_ok=True);seed=20261115;seed_all(seed);spec=arm_spec(protocol,args.smoke_arm)
    loaded=np.load(path,mmap_mode='r' if path.suffix=='.npy' else None,allow_pickle=False)
    if path.suffix=='.npz':
        fields=loaded['fields'][int(loaded['train_indices'][0])];y=loaded['y'];source_note='first declared training trajectory from pilot NPZ'
    else:
        fields=loaded;ny=fields.shape[-1];factor=128//ny;y=(np.arange(ny)*factor+(factor-1)/2)/127
        source_note='single real source trajectory; normalization for code smoke only'
    mean=fields[20:].astype(np.float64).mean(axis=(0,2,3)).astype(np.float32);std=fields[20:].astype(np.float64).std(axis=(0,2,3)).astype(np.float32)
    raw=np.stack([np.asarray(fields[96:104]) for _ in range(protocol['optimization']['batch_size'])]);z=(raw-mean[None,None,:,None,None])/std[None,None,:,None,None]
    context=torch.from_numpy(z[:,:4].astype(np.float32)).to(device);target=torch.from_numpy(z[:,4:].astype(np.float32)).to(device)
    ra=torch.full((len(context),),6.,device=device);mean_t=torch.tensor(mean,device=device).reshape(1,1,4,1,1);std_t=torch.tensor(std,device=device).reshape(1,1,4,1,1)
    p=protocol['model'];model=build_conditioned_model(y,p,channel_mean=mean,channel_std=std,projection=spec['project_mean_uy']).to(device)
    initial_hash=state_sha(model)
    expected=context[:,-1].clone()
    if spec['project_mean_uy']:
        uy=expected[:,2]*std[2]+mean[2];expected[:,2]-=uy.mean(dim=-2,keepdim=True)/std[2]
    assert torch.allclose(model(context,ra),expected,atol=2e-6,rtol=1e-6)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001);scales=torch.full((len(context),),.01,device=device)
    values=[];started=time.monotonic()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True);pred=autoregressive(model,context,ra,4);loss,field,flux=losses(pred,target,mean_t,std_t,scales,spec['lambda_flux'])
        assert torch.isfinite(loss);loss.backward();assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in model.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();values.append(float(loss))
    sync(device)
    with torch.no_grad():
        output=model(context,ra);shift=16 if p.get('architecture')=='unet' else 11
        shift_error=float((model(torch.roll(context,shift,dims=-2),ra)-torch.roll(output,shift,dims=-2)).abs().max())
        conditioning_effect=float((model(context,ra+4)-output).abs().mean())
    condition=ra.clone().requires_grad_();pred=autoregressive(model,context,condition,4);loss=convective_flux(pred,mean_t,std_t).square().mean()
    condition_grad=torch.autograd.grad(loss,condition)[0];assert torch.isfinite(condition_grad).all() and condition_grad.abs().sum()>0
    assert shift_error<2e-4 and conditioning_effect>0
    checkpoint=out/'smoke_checkpoint.pt';atomic_torch(checkpoint,{'model':cpu_state(model),'optimizer':optimizer.state_dict(),'step':3,'torch_rng':torch.get_rng_state()})
    restored=build_conditioned_model(y,p,channel_mean=mean,channel_std=std,projection=spec['project_mean_uy']).to(device);saved=load_checkpoint(checkpoint);restored.load_state_dict(saved['model'])
    with torch.no_grad():restore_error=float((restored(context,ra)-output).abs().max())
    assert restore_error==0
    physical_rollout=pred.detach()*std_t+mean_t
    uy_mean_max=float(physical_rollout[:,:,2].mean(dim=-2).abs().max())
    if spec['project_mean_uy']:assert uy_mean_max<2e-6
    result={'status':'PASS','evidence':'code execution check only; not a scientific model comparison','source':str(path),'source_usage':source_note,
        'shape':list(context.shape),'model':model.specification(),'seed':seed,'arm':args.smoke_arm,'spec':spec,'initialization_sha256':initial_hash,'physical_horizontal_mean_uy_max_abs':uy_mean_max,'three_training_step_losses':values,
        'horizontal_shift_cells':shift,'horizontal_shift_max_abs_error_nonzero_head':shift_error,'rayleigh_conditioning_output_difference':conditioning_effect,
        'rayleigh_conditioning_gradient_l1':float(condition_grad.abs().sum()),'checkpoint_restore_max_abs_error':restore_error,
        'seconds':time.monotonic()-started,'device':str(device),'gpu_name':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'torch_version':torch.__version__,'allocated_gpu_seconds':budget.used,
        'cuda_peak_memory_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None}
    atomic_json(out/'smoke_result.json',result);budget.save();print(json.dumps(result),flush=True)

def _self_test_impl(protocol):
    """Fast synthetic control-flow tests, isolated from scientific results."""
    import tempfile
    tests=[]
    assert arm_spec(protocol,'projected_flux')=={'variant':'projected_flux','lambda_flux':.01,'project_mean_uy':True,'unroll_steps':4};tests.append('four-arm definitions fixed')
    p=np.random.default_rng(17).normal(size=(2,4,16,8));m=field_metrics(p,p,np.ones(4))
    np.testing.assert_allclose(m['spectrum_pred'].sum(),.5*np.mean(p[:,1]**2+p[:,2]**2),rtol=1e-12)
    assert np.all(m['nrmse']==0);tests.append('one-sided spectral energy normalization and zero prediction error')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);budget=AllocationBudget(root/'ledger.json',100.,allow_local=True);budget.save();before=budget.used
        second=AllocationBudget(root/'ledger.json',100.,allow_local=True);assert second.used>=before-.01
        try:AllocationBudget(root/'ledger.json',101.,allow_local=True)
        except RuntimeError:tests.append('budget reset refused')
        else:raise AssertionError('Budget reset accepted')
        try:verify_test_gate(root,[('field_seed1',{'seed':1})],{})
        except RuntimeError:tests.append('test gate rejects missing training')
        else:raise AssertionError('Test gate accepted missing training')
    # Small synthetic state-machine exercise: interrupt after one update,
    # resume, and compare against uninterrupted optimization at identical samples.
    import copy
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);toy_protocol=copy.deepcopy(protocol)
        toy_protocol['data'].update({'frames_per_trajectory':12,'resolution':[16,8]})
        toy_protocol['model'].update({'width':4,'modes_x':2,'modes_y':2,'blocks':2,'y_padding':2})
        toy_protocol['optimization'].update({'batch_size':2,'first_target':4})
        toy_protocol['validation'].update({'targets':[4],'batch_size':2,'interval_steps':1})
        records=[];rng=np.random.default_rng(234)
        for i,split in enumerate(['train','val','test']):
            name=f'toy_{i}.npy';np.save(root/name,rng.normal(size=(12,4,16,8)).astype(np.float32))
            records.append({'id':str(i),'path':name,'split':split,'rayleigh':1e6,'group_id':i,'amplitude':1.})
        manifest={'schema_version':1,'trajectories':records,'y':np.linspace(0,1,8).tolist(),
            'normalization':{'channel_mean':[0.]*4,'channel_std':[1.]*4,'q_std_by_rayleigh':{'1000000.0':1.}}}
        atomic_json(root/'manifest.json',manifest)
        catalog=Catalog(root/'manifest.json',toy_protocol,require_complete=False)
        validation_records=fixed_validation_data(catalog,toy_protocol)
        device=torch.device('cpu');torch.set_num_threads(1)
        budget=AllocationBudget(root/'budget.json',100.,allow_local=True)
        spec={'seed':1234,'lambda_flux':.03,'unroll_steps':4,'steps':3,'max_seconds':30.,'global_reserve_seconds':0,'stage':'synthetic_unit_check'}
        prov={k:'synthetic-unit-check-only' for k in ['manifest_sha256','protocol_sha256','trainer_sha256','model_source_sha256','effective_phase_protocol_sha256']}
        original_stop=budget.should_stop;calls=[0]
        def interrupted_stop(reserve=0):
            calls[0]+=1
            return calls[0]>=4
        budget.should_stop=interrupted_stop
        first=train_run(root/'resumed',spec,catalog,toy_protocol,prov,device,budget,validation_records,0)
        assert first['status']=='interrupted_or_budget_limited' and first['steps_completed']==1
        budget.should_stop=original_stop
        resumed=train_run(root/'resumed',spec,catalog,toy_protocol,prov,device,budget,validation_records,0)
        full=train_run(root/'uninterrupted',spec,catalog,toy_protocol,prov,device,budget,validation_records,0)
        state_a=load_checkpoint(root/'resumed'/'latest.pt')['model'];state_b=load_checkpoint(root/'uninterrupted'/'latest.pt')['model']
        assert resumed['status']==full['status']=='complete'
        assert all(torch.equal(state_a[k],state_b[k]) for k in state_a)
        tests.append('checkpoint resume exactly matches uninterrupted synthetic training and sample order')
        try:train_run(root/'resumed',{**spec,'steps':4},catalog,toy_protocol,prov,device,budget,validation_records,0)
        except RuntimeError:tests.append('completed-run reuse rejects modified configuration')
        else:raise AssertionError('Completed run accepted changed configuration')
    print(json.dumps({'status':'PASS','evidence':'synthetic unit checks only; no scientific result','checks':tests}),flush=True)


def self_test(protocol):
    # Synthetic ledger tests must not inherit the caller's real Slurm clocks.
    names=['SLURM_JOB_ID','SLURM_RESTART_COUNT','GPU_JOB_BUDGET_SECONDS']
    saved={name:os.environ.pop(name,None) for name in names}
    try:_self_test_impl(protocol)
    finally:
        for name,value in saved.items():
            if value is not None:os.environ[name]=value


def effective_protocol(protocol,phase,manifest,ceiling):
    effective=copy.deepcopy(protocol);effective['phase_id']=phase['id'];effective['phase_role']=phase['role']
    effective['model']={**protocol['model'],**phase['model'],'architecture':phase['architecture']}
    effective['data']['resolution']=phase['resolution'];effective['data']['manifest']=str(manifest)
    effective['variants']=phase['variants'];effective['principal']['variants']=phase['variants']
    effective['principal']['run_count']=len(phase['variants'])*len(protocol['training_seeds'])
    effective['principal']['max_seconds_per_run']=ceiling
    effective['principal']['target_training_validation_seconds']=min(protocol['principal']['target_training_validation_seconds'],ceiling*.8)
    effective['optimization']['flux_scale']='Training-only per-Rayleigh standard deviation of flux on this phase grid, frames20..199'
    return effective

def resolve_manifest(args,phase):
    explicit=args.native_manifest if phase['resolution']==[512,128] else args.coarse_manifest
    return Path(explicit or phase['manifest']).resolve()

def validate_cross_grid(coarse,native):
    if set(coarse.by_physical_key)!=set(native.by_physical_key):raise RuntimeError('Native and coarse trajectory identities differ')
    for key,left in coarse.by_physical_key.items():
        right=native.by_physical_key[key]
        for name in ['source_url','source_row','split','group_id','times']:
            if left[name]!=right[name]:raise RuntimeError('Cross-grid provenance mismatch: '+str(key)+' / '+name)
    for catalog in [coarse,native]:catalog.reference_coarse=coarse;catalog.reference_native=native

def execution_contexts(args,protocol,device,budget):
    output=Path(args.output);path=output/'execution_config.json'
    old=json.loads(path.read_text()) if path.exists() else None
    count=sum(len(p['variants'])*len(protocol['training_seeds']) for p in protocol['phases'])
    if count!=protocol['principal']['run_count']:raise RuntimeError('Principal run count disagrees with phase table')
    if old:ceiling=old['resolved_per_run_ceiling_seconds']
    else:
        reserve=protocol['budget']['calibration_max_seconds']+protocol['budget']['reserve_final_evaluation_seconds']+protocol['budget']['reserve_shutdown_and_overhead_seconds']
        ceiling=min(protocol['principal']['max_seconds_per_run'],math.floor((protocol['budget']['total_gpu_seconds']-budget.used-reserve)/count))
        if ceiling<=0:raise RuntimeError('Insufficient remaining allocation for the declared complete study')
    contexts={};catalog_cache={};phase_records=[]
    for phase in protocol['phases']:
        manifest=resolve_manifest(args,phase);effective=effective_protocol(protocol,phase,manifest,ceiling)
        if str(manifest) not in catalog_cache:catalog_cache[str(manifest)]=Catalog(manifest,effective)
        catalog=catalog_cache[str(manifest)];prov=provenance(catalog,effective,args.protocol,device)
        contexts[phase['id']]={'protocol':effective,'catalog':catalog,'provenance':prov,'phase':phase}
        phase_records.append({'id':phase['id'],'architecture':phase['architecture'],'manifest_sha256':sha(manifest),
            'dataset_hash':catalog.manifest['dataset_hash'],'resolution':phase['resolution'],'model':effective['model'],'variants':phase['variants']})
    coarse=contexts[protocol['evaluation']['primary_phase']]['catalog']
    native=next(c['catalog'] for c in contexts.values() if c['phase']['resolution']==[512,128])
    validate_cross_grid(coarse,native)
    execution={'schema_version':1,'protocol_sha256':sha(args.protocol),'trainer_sha256':sha(__file__),
        'model_source_sha256':sha(Path(__file__).with_name('models.py')),'resolved_per_run_ceiling_seconds':ceiling,
        'principal_run_count':count,'phases':phase_records,'cross_grid_join':'exact source URL/row, split/group identity and all recorded timestamps verified',
        'prior_allocation_charged':'scheduler-reconciled global ledger, including explicitly supplied prior jobs'}
    if old:
        if old!=execution:raise RuntimeError('Frozen execution paths, data, source, model or protocol changed; resume refused')
    else:atomic_json(path,execution)
    attempt={'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'hostname':socket.gethostname(),
        'resolved_manifest_paths':{phase['id']:str(resolve_manifest(args,phase)) for phase in protocol['phases']},
        'recorded_at_allocated_gpu_seconds':budget.used,'execution_config_sha256':sha(path)}
    atomic_json(output/'current_storage_paths.json',attempt)
    atomic_json(output/'storage_attempts'/('job_'+str(os.environ.get('SLURM_JOB_ID','local'))+'_'+str(time.time_ns())+'.json'),attempt)
    return contexts,execution

def planned_runs(protocol,contexts,plans):
    result={};reserve=protocol['budget']['reserve_final_evaluation_seconds']+protocol['budget']['reserve_shutdown_and_overhead_seconds']
    for phase in sorted(protocol['phases'],key=lambda p:p['priority']):
        phase_id=phase['id'];entries=[];effective=contexts[phase_id]['protocol']
        for seed in protocol['training_seeds']:
            for variant in phase['variants']:
                spec={'phase_id':phase_id,'architecture':phase['architecture'],'seed':seed,**arm_spec(protocol,variant),
                    'steps':plans[phase_id]['principal_steps'][variant],'max_seconds':effective['principal']['max_seconds_per_run'],
                    'global_reserve_seconds':reserve,'stage':'principal','lambda_policy':'fixed .01 before any factorial test; no tuning'}
                entries.append((f'{variant}_seed{seed}',spec))
        result[phase_id]=entries
    return result

def summarize_all_phases(output,phase_summaries,protocol,budget):
    primary=protocol['evaluation']['primary_phase']
    summary={'status':'complete','evidence':'computed exploratory factorial study; descriptive contrasts, no significance claim',
        'primary_phase':primary,'primary_contrast_decisions':phase_summaries[primary]['contrast_decisions'],
        'phase_summaries':{k:str(output/'phases'/k/'study_summary.json') for k in phase_summaries},
        'completed_principal_runs':sum(len(p['variants'])*len(protocol['training_seeds']) for p in protocol['phases']),
        'allocated_gpu_seconds':budget.used,'allocated_gpu_hours':budget.used/3600,'fixed_lambda_flux':.01,
        'test_gate_policy':'Each phase is tested after all twelve phase checkpoints are locked; all phase training plans were frozen before the first test.'}
    atomic_json(output/'study_summary.json',summary);return summary

def run_suite(args,protocol,device,budget):
    output=Path(args.output);contexts,execution=execution_contexts(args,protocol,device,budget)
    stage_path=output/'calibration_stage.json'
    if not stage_path.exists():atomic_json(stage_path,{'started_at_allocated_gpu_seconds':budget.used})
    stage=json.loads(stage_path.read_text());deadline=stage['started_at_allocated_gpu_seconds']+protocol['budget']['calibration_max_seconds'];plans={}
    for phase in protocol['phases']:
        ctx=contexts[phase['id']];phase_dir=output/'phases'/phase['id'];phase_dir.mkdir(parents=True,exist_ok=True)
        if not (phase_dir/'calibration_plan.json').exists() and budget.used>=deadline:raise RuntimeError('Calibration stage ceiling exhausted')
        validation_records=fixed_validation_data(ctx['catalog'],ctx['protocol'])
        plans[phase['id']]=calibrate(phase_dir,ctx['catalog'],ctx['protocol'],ctx['provenance'],device,budget,validation_records,args.workers,allocated_deadline=deadline)
        del validation_records
    runs=planned_runs(protocol,contexts,plans)
    plan_path=output/'principal_run_plan.json';frozen={'phases':{k:[{'name':n,'spec':s} for n,s in v] for k,v in runs.items()},
        'execution_config_sha256':sha(output/'execution_config.json'),'calibration_plan_sha256':{k:sha(output/'phases'/k/'calibration_plan.json') for k in plans},
        'policy':'All phase choices frozen before any factorial test; fixedlambda .01, no test-responsive changes.'}
    if plan_path.exists() and json.loads(plan_path.read_text())!=frozen:raise RuntimeError('Frozen factorial training plan changed')
    if not plan_path.exists():atomic_json(plan_path,frozen)
    phase_summaries={};completed=0
    for phase_id,entries in runs.items():
        ctx=contexts[phase_id];phase_dir=output/'phases'/phase_id;validation_records=fixed_validation_data(ctx['catalog'],ctx['protocol'])
        for name,spec in entries:
            if budget.should_stop(spec['global_reserve_seconds']):
                atomic_json(output/'status.json',{'status':'partial','stage':'principal','phase':phase_id,'next_run':name,'completed_phases':list(phase_summaries),'reason':'interrupted_or_budget_limited'});return
            trained=train_run(phase_dir/'principal'/name,spec,ctx['catalog'],ctx['protocol'],ctx['provenance'],device,budget,validation_records,args.workers)
            if trained['status']!='complete':
                atomic_json(output/'status.json',{'status':'partial','stage':'principal','phase':phase_id,'run':name,'completed_phases':list(phase_summaries),'reason':'interrupted_or_budget_limited'});return
        del validation_records
        verify_test_gate(phase_dir,entries,ctx['provenance']);completed+=len(entries)
        gate=phase_dir/'test_gate.json'
        gate_data={'all_phase_runs_complete':True,'phase_run_count':len(entries),'all_phase_plans_frozen':True,'principal_plan_sha256':sha(plan_path),
            'phase_id':phase_id,'opened_at_allocated_gpu_seconds':budget.used,'no_test_selection':True}
        if gate.exists():
            old=json.loads(gate.read_text())
            if old['principal_plan_sha256']!=sha(plan_path) or old['phase_id']!=phase_id:raise RuntimeError('Existing phase gate provenance changed')
        else:atomic_json(gate,gate_data)
        # Per-phase evaluation clocks avoid counting later training as evaluation time.
        # Interrupted allocations/staging still conservatively count toward an unfinished phase's clock.
        eval_clock=phase_dir/'evaluation_stage.json'
        if not eval_clock.exists():atomic_json(eval_clock,{'started_at_allocated_gpu_seconds':budget.used,'max_seconds':protocol['budget']['reserve_final_evaluation_seconds']/len(runs)})
        eval_state=json.loads(eval_clock.read_text());results={}
        for name,spec in entries:
            remaining=eval_state['max_seconds']-(budget.used-eval_state['started_at_allocated_gpu_seconds'])
            cached=phase_dir/'principal'/name/'test_metrics.json'
            if remaining<=0 and not cached.exists():raise RuntimeError('Phase evaluation stage reached its declared ceiling')
            results[name]=evaluate(phase_dir/'principal'/name,ctx['catalog'],ctx['protocol'],device,budget,'test',max_seconds=max(0.,remaining),save_fields=True)
        phase_summaries[phase_id]=summarize_study(phase_dir,results,ctx['protocol'],budget)
        atomic_json(output/'status.json',{'status':'in_progress','stage':'phase_complete','completed_phases':list(phase_summaries),'completed_principal_runs':completed,'primary_results_available':protocol['evaluation']['primary_phase'] in phase_summaries,'allocated_gpu_seconds':budget.used})
    summarize_all_phases(output,phase_summaries,protocol,budget)
    atomic_json(output/'status.json',{'status':'complete','completed_principal_runs':completed,'completed_phases':list(phase_summaries),'allocated_gpu_seconds':budget.used});budget.save()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',default='factorial_study/protocol.json');parser.add_argument('--coarse-manifest');parser.add_argument('--native-manifest')
    parser.add_argument('--output',default='generated/factorial_study');parser.add_argument('--device',choices=['cuda','cpu'],default='cuda');parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--prior-job',action='append',default=[]);parser.add_argument('--dry-run',action='store_true');parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--smoke-test',action='store_true');parser.add_argument('--smoke-data');parser.add_argument('--phase',default='fno_coarse');parser.add_argument('--smoke-arm',choices=['all','field','flux','projected_field','projected_flux'],default='all')
    args=parser.parse_args();protocol=json.loads(Path(args.protocol).read_text())
    assert protocol['schema_version']==1
    assert protocol['budget']['total_gpu_seconds']==int(protocol['budget']['total_gpu_hours']*3600)
    assert protocol['evaluation']['origins']==[99] and protocol['evaluation']['horizons']==[1,10,50,100]
    assert len({p['id'] for p in protocol['phases']})==len(protocol['phases'])
    assert sum(len(p['variants'])*len(protocol['training_seeds']) for p in protocol['phases'])==protocol['principal']['run_count']
    if args.self_test:self_test(protocol);return
    if args.dry_run:
        result={'status':'protocol_valid','budget_seconds':protocol['budget']['total_gpu_seconds'],'principal_run_count':protocol['principal']['run_count'],'phases':[]}
        catalogs={}
        for phase in protocol['phases']:
            path=resolve_manifest(args,phase);row={'id':phase['id'],'architecture':phase['architecture'],'resolution':phase['resolution'],'manifest':str(path),'manifest_exists':path.exists()}
            if path.exists():
                current=json.loads(path.read_text());row['manifest_status']=current.get('status')
                if current.get('status')=='complete':
                    effective=effective_protocol(protocol,phase,path,protocol['principal']['max_seconds_per_run']);catalog=Catalog(path,effective)
                    row['dataset_hash']=catalog.manifest['dataset_hash'];catalogs[phase['id']]=catalog
            result['phases'].append(row)
        if all(p['id'] in catalogs for p in protocol['phases']):
            validate_cross_grid(catalogs[protocol['evaluation']['primary_phase']],next(catalogs[p['id']] for p in protocol['phases'] if p['resolution']==[512,128]));result['cross_grid_join']='PASS'
        print(json.dumps(result,indent=2));return
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    if args.device!='cuda' and not args.smoke_test:raise RuntimeError('Production study requires CUDA')
    if args.smoke_test and not args.smoke_data:raise ValueError('--smoke-data is required')
    device=torch.device(args.device);torch.set_num_threads(min(6,int(os.environ.get('SLURM_CPUS_PER_TASK','6'))));torch.backends.cudnn.benchmark=False
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True);lock=(output/'.suite.lock').open('a+')
    try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another controller owns this output ledger')
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,signal_stop)
    budget=None
    try:
        budget=AllocationBudget(output/'gpu_budget_ledger.json',protocol['budget']['total_gpu_seconds'],allow_local=args.device=='cpu',prior_jobs=args.prior_job)
        if args.smoke_test:
            phase=next(p for p in protocol['phases'] if p['id']==args.phase)
            effective=effective_protocol(protocol,phase,resolve_manifest(args,phase),protocol['principal']['max_seconds_per_run'])
            if args.smoke_arm=='all':
                for arm in effective['variants']:
                    current=copy.copy(args);current.smoke_arm=arm;current.output=str(output/arm);smoke_test(current,effective,device,budget)
            else:smoke_test(args,effective,device,budget)
        else:run_suite(args,protocol,device,budget)
    except Exception as exc:
        atomic_json(output/'failure.json',{'status':'failed','error':str(exc),'traceback':traceback.format_exc(),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
            'allocated_gpu_seconds':budget.used if budget else None,'no_test_gate_bypass':True});raise
    finally:
        if budget is not None:budget.save()
        fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()

if __name__=='__main__':main()
