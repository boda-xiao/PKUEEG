"""Audit section 4.4 retrieval candidates, splits and reported statistics."""
import argparse
import collections
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

SUBS = tuple(f'sub-{i:02d}' for i in range(1,26))
DAYS = {'day1':range(1,18),'day2':range(18,34),'day3':range(34,51)}
FEATS = ('envelope','wav2vec','bert')
WINS = (3.,5.,10.)

def require(condition, message):
    if not condition: raise ValueError(str(message))

def write(path,data):
    with path.open('x',encoding='utf8') as f: json.dump(data,f,indent=2,ensure_ascii=False)


def digest_file(path,is_git=False):
    h=hashlib.sha1() if is_git else hashlib.sha256()
    if is_git: h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def split(subject,day):
    import numpy as np
    trials=list(DAYS[day]); arr=np.asarray(trials)
    np.random.default_rng(np.random.SeedSequence([20260805,int(subject[-2:]),int(day[-1])])).shuffle(arr)
    return {'train':sorted(set(trials)-set(arr[:4])),'validation':sorted(arr[2:4]),'test':sorted(arr[:2])}

def results(a):
    root=a.output_root
    wanted=set(itertools.product(SUBS,DAYS,FEATS,WINS)); srows={}
    for r in rows(root/'summary_subject.csv'):
        k=(r['subject'],r['day'],r['feature'],float(r['window_sec']))
        require(k not in srows,k); srows[k]=r
    require(set(srows)==wanted,'Expected 675 unique subject/day/feature/window rows')
    nsplit=n_candidates=0;split_dig=hashlib.sha256();can_dig=hashlib.sha256(); run_sigs=set()
    for s in SUBS:
        marker=json.loads((root/s/'completed.json').read_text(encoding='utf8'))
        require(marker['subject']==s and set(marker['features'])==set(FEATS) and set(marker['days'])==set(DAYS) and set(marker['windows_sec'])==set(WINS),s)
        run_sigs.add(marker['run_signature'])
        for day in DAYS:
            want=split(s,day); p=root/s/day/'split.json'; sp=json.loads(p.read_text(encoding='utf8'))
            require(sp['subject']==s and sp['day']==day and sp['seed']==20260805 and sorted(sp['day_trials'])==list(DAYS[day]) and all(sorted(sp[k])==v for k,v in want.items()),p)
            nsplit+=1;split_dig.update(json.dumps([s,day,{k:list(map(int,v)) for k,v in want.items()}],sort_keys=True).encode());ret=None
            for feat in FEATS:
                rr=rows(root/s/day/feat/'test_retrieval_windows.csv'); windows={};counts=collections.Counter();hits=collections.Counter();seen=set()
                for row in rr:
                    require((row['subject'],row['day'],row['feature'])==(s,day,feat),row)
                    w=float(row['window_sec']);t=int(row['trial']);seg=int(row['segment_index']);start=int(row['start_sample']);cand=tuple(json.loads(row['candidate_segment_indices']));times=tuple(json.loads(row['candidate_start_sec']));scores=json.loads(row['candidate_scores']);pos=int(row['positive_label']);pred=int(row['predicted_label']); hit=int(row['correct']);start_s=float(row['start_sec'])
                    require(t in sp['test'] and w in WINS and seg>=0 and 0<=pos<5 and 0<=pred<5 and
                            len(cand)==len(set(cand))==len(times)==len(set(times))==len(scores)==5 and
                            all(math.isfinite(v) for v in (*times,*scores)) and cand[pos]==seg and
                            math.isclose(times[pos],start_s,abs_tol=1e-8) and math.isclose(float(row['end_sec'])-start_s,w) and
                            math.isclose(start/100,start_s,abs_tol=1e-8) and
                            all(abs(t0-start_s)>=w-1e-8 for i,t0 in enumerate(times) if i!=pos) and
                            pred==max(range(5),key=scores.__getitem__) and hit==int(pred==pos),row)
                    key=(t,w,seg,start);require(key not in windows,key);windows[key]=(cand,times,pos)
                    counts[w]+=1;hits[w]+=hit;seen.add((t,w))
                require(seen==set(itertools.product(sp['test'],WINS)),(s,day,feat))
                for w in WINS:
                    r=srows[s,day,feat,w]
                    require(int(r['n_test_trials'])==2 and int(r['n_correct'])==hits[w] and int(r['n_windows'])==counts[w] and float(r['chance_accuracy'])==.2 and math.isclose(float(r['accuracy']),hits[w]/counts[w]),(s,day,feat,w))
                if ret is None:
                    ret=windows;n_candidates+=len(windows)
                    can_dig.update(json.dumps([s,day,sorted(windows.items())],separators=(',',':')).encode())
                else:require(ret==windows,'Unmatched candidates '+str((s,day,feat)))
    require(len(run_sigs)==1,'Inconsistent run signatures')
    seen=set()
    for r in rows(root/'summary_group.csv'):
        k=(r['day'],r['feature'],float(r['window_sec']));require(k not in seen,k);seen.add(k)
        ss=[srows[(s,)+k] for s in SUBS]; vals=[float(row['accuracy']) for row in ss];tot=sum(int(row['n_windows']) for row in ss);hits=sum(int(row['n_correct']) for row in ss)
        require(int(r['n_subjects'])==25 and int(r['total_windows'])==tot and int(r['total_correct'])==hits and float(r['chance_accuracy'])==.2,k)
        for field,v in [('macro_accuracy_mean',statistics.mean(vals)),('macro_accuracy_std',statistics.stdev(vals)),('macro_accuracy_sem',statistics.stdev(vals)/5),('micro_accuracy',hits/tot)]:
            require(math.isclose(float(r[field]),v,rel_tol=1e-10,abs_tol=1e-12),(k,field))
    require(seen==set(itertools.product(DAYS,FEATS,WINS)),'Missing group rows')
    return dict(status='PASS',subject_cells=len(srows),group_cells=len(seen),day_splits=nsplit,split_signature=split_dig.hexdigest(),matched_candidates_per_feature=n_candidates,candidates_signature=can_dig.hexdigest(),macro_sem='sample stdev of 25 participant accuracies / 5',chance=.2)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = results(args)
    write(args.report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
