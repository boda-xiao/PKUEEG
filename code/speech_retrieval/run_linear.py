"""Prepare strictly story-local linear features and train the pinned PKUEEG decoder."""
import concurrent.futures as cf, hashlib, json, os, platform, shutil, sys, subprocess, traceback
from pathlib import Path
from datetime import datetime, timezone

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()

def save(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(p)

def now():
    return datetime.now(timezone.utc).isoformat()

def interpolate(src,dst):
    import numpy as np
    a=np.load(src,mmap_mode='r',allow_pickle=False)
    if a.ndim!=2 or not len(a) or a.dtype!=np.float32: raise ValueError((src,a.shape,a.dtype))
    if dst.exists():raise FileExistsError(dst)
    tmp=dst.with_suffix('.partial')
    z=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(2*len(a),a.shape[1]))
    # Zero origin. Endpoints at 0,20,... ms; hold only the final 10-ms sample.
    for start in range(0,len(a),1024):
        end=min(len(a),start+1024); right=min(end,len(a)-1)
        block=a[start:end]
        if not np.isfinite(block).all(): raise ValueError(src)
        z[2*start:2*end:2]=block
        if right>start:
            z[2*start+1:2*right:2]=(a[start:right]+a[start+1:right+1])*np.float32(.5)
    z[-1]=a[-1];z.flush();del z
    chk=np.load(tmp,mmap_mode='r',allow_pickle=False)
    for start in range(0,len(a),1024):
        end=min(len(a),start+1024); right=min(end,len(a)-1)
        if not np.array_equal(chk[2*start:2*end:2],a[start:end]):
            raise ValueError(f'Interpolated feature altered native frames: {src}')
        if right>start:
            ref=(a[start:right].astype('float64')+a[start+1:right+1])*0.5
            if not np.array_equal(chk[2*start+1:2*right:2],ref.astype('float32')):
                raise ValueError(f'Midpoint interpolation mismatch: {src}')
    if not np.array_equal(a[-1],chk[-1]):raise ValueError(f'Last frame mismatch: {src}')
    del chk
    tmp.rename(dst)
    return dict(n50=len(a),dimension=a.shape[1],n100=2*len(a),sha50=sha(src),sha100=sha(dst))

def run(a, audit):
    import numpy as np, yaml, scipy
    root=a.out.resolve(); dataset=a.dataset.resolve(strict=True);checkout=a.checkout.resolve(strict=True)
    if any(root==p or root.is_relative_to(p) or p.is_relative_to(root) for p in (dataset,checkout)):raise ValueError('Output, code and data must be separate')
    root.mkdir(parents=True,exist_ok=False)
    def state(stage,**kw):save(root/'run_state.json',dict(stage=stage,utc=now(),**kw))
    try:
        save(root/'input_audit.json',audit)
        state('preparing')
        code=checkout/'code/speech_retrieval';sys.path.insert(0,str(code))
        from ridge_decoder import load_config,portable_config,aggregate_outputs
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OMP_NUM_THREADS=str(a.threads),NUMEXPR_NUM_THREADS=str(a.threads))
        def call(args,log):
            with (root/log).open('x',encoding='utf8') as f:
                subprocess.run([sys.executable,'-B',str(code/'ridge_decoder.py'),*map(str,args)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        cfg=load_config(code/'config.yaml');fs=root/'features100';fs.mkdir()
        families=('envelope','wav2vec','bert')
        fresh_env=a.env100.resolve(strict=True)
        for k in families:(fs/k).mkdir()
        cfg['paths'].update(eeg_dir=str(dataset/'derivatives/preproc_40hz'),stimulus_dir=str(fs),output_dir=str(root/'output'))
        cfg['features']={k:dict(subdir=k,pattern=('{trial}_envelope.npy' if k=='envelope' else 'story-{trial:02d}.npy'),source_sfreq=100.0) for k in families}
        cfg['runtime'].update(feature_names=list(families),blas_threads=a.threads)
        if not (cfg['data']['analysis_sfreq']==100 and
                cfg['split']==dict(seed=20260805,n_validation_trials_per_day=2,n_test_trials_per_day=2) and
                cfg['evaluation']['correlation']=='flattened_pearson' and
                cfg['evaluation']['window_lengths_sec']==[3.,5.,10.]):
            raise ValueError('Unexpected sampling, split, scoring or windows for section 4.4')
        plan=root/'config.yaml';plan.write_text(yaml.safe_dump(portable_config(cfg,root),sort_keys=False))
        manifests=[]
        srcs=dict(bert=(a.bert50,a.bert_pattern,768),wav2vec=(a.wav50,a.wav_pattern,1024))
        for i in range(1,51):
            ep=fs/'envelope'/f'{i}_envelope.npy'
            shutil.copyfile(fresh_env/ep.name,ep)
            e=np.load(ep,mmap_mode='r',allow_pickle=False)
            if e.ndim not in (1,2) or e.ndim==2 and e.shape[1]!=1 or not np.isfinite(e).all():raise ValueError(ep)
            row=dict(story=i,envelope=dict(sha100=sha(ep),n100=len(e)))
            for k,(folder,pattern,dim) in srcs.items():
                src=folder/pattern.format(trial=i)
                row[k]=interpolate(src,fs/k/f'story-{i:02d}.npy')
                if row[k]['dimension']!=dim:raise ValueError(f'Unexpected feature dimensions: {src}')
            manifests.append(row)
            if i%10==0:state('preparing',stories=i)
        save(root/'feature_manifest.json',manifests)
        save(root/'runtime.json',dict(
            python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,
            decoder_base_commit='9cafde22dac729457f2f76ee1deffe76a41a8be5',
            dataset='ds008834',version='1.0.4',inputs='verified OpenNeuro derivatives',
            manifest_sha256=audit['manifest_sha256'],wrapper_sha256=sha(Path(__file__)),
            code_sha256={p.relative_to(checkout).as_posix():sha(p) for p in
                         [code/'config.yaml',code/'run_experiment.py',code/'ridge_decoder.py',
                          *sorted((code/'exp4').glob('*.py'))]},
            interpolation='per story, float32, y[2i]=x[i]; y[2i+1]=(x[i]+x[i+1])/2; y[-1]=x[-1]; envelope unchanged.'))
        state('validating');call(['--config',plan,'--output-dir',root/'validation','--validate-only'],'validation.log')
        v=json.loads((root/'validation/dataset_validation.json').read_text())
        if (v['n_subjects'],v['n_eeg_files'])!=(25,1250):raise ValueError('Incomplete validated EEG trials')
        state('training',workers=a.workers,threads=a.threads)
        (root/'workers').mkdir()
        def fit(j):
            subs=[f'sub-{i:02d}' for i in range(j+1,26,a.workers)]
            folder=root/'workers'/f'w{j+1}'
            call(['--config',plan,'--subjects',*subs,'--output-dir',folder],f'train{j+1}.log')
            return j
        with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
            for f in cf.as_completed([ex.submit(fit,j) for j in range(a.workers)]):
                j=f.result();state('training',last_worker_completed=j+1)
        res=root/'output';res.mkdir()
        for i in range(25):
            sid=f'sub-{i+1:02d}';p=root/'workers'/f'w{i%a.workers+1}'/sid
            if not (p/'completed.json').is_file():raise ValueError(f'Worker did not complete: {sid}')
            p.rename(res/sid)
        aggregate_outputs(res)
        state('auditing_all_candidates')
        subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('verify_run.py')),'--output-root',str(res),'--report',str(root/'public_result_audit.json')],check=True)
        state('repeat_check',subject='sub-01')
        rep=root/'independent_repeat';call(['--config',plan,'--subjects','sub-01','--output-dir',rep],'repeat.log')
        files=['metrics.csv']+[f'{d}/split.json' for d in ('day1','day2','day3')]+[f'{d}/{k}/test_retrieval_windows.csv' for d in ('day1','day2','day3') for k in families]
        for rel in files:
            if sha(res/'sub-01'/rel)!=sha(rep/'sub-01'/rel):raise ValueError(f'Independent repeat differs: {rel}')
        state('checking_reference')
        subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('compare_reference.py')),str(res)],check=True)
        state('completed',repeat_comparisons=len(files),group_table_sha256=sha(res/'summary_group.csv'))
    except BaseException as exc:
        state('failed',error=repr(exc),traceback=traceback.format_exc());raise
