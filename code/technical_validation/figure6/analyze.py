"""PKUEEG Figure 6. Pair day-specific EEG and behavior by subject, not row order."""
from pathlib import Path
import argparse, csv, hashlib, json, math
from collections import Counter
from io import BytesIO
import numpy as np
from openpyxl import load_workbook

DAYS = ('day1', 'day2', 'day3')
SYSTEM = ('NeuroScan', 'NeuroScan', 'Neuracle')
IDS = tuple(f'sub-{i:02d}' for i in range(1,26))
KEYS = {(day, sid) for day in DAYS for sid in IDS}
SEED, N_PERM = 20260907, 200_000

def session_tables(behavior, neural, wide):
    b_bytes, n_bytes, w_bytes = (p.read_bytes() for p in (behavior, neural, wide))
    b = load_workbook(BytesIO(b_bytes),read_only=True,data_only=True)
    sheet = b['准确率核对']
    rows = iter(sheet.values)
    assert tuple(next(rows)[:5])==('被试','实验天','总题数','正确数','准确率')
    counts = {}
    for row in rows:
        if not any(x is not None for x in row): continue
        sid,day,n,h,acc = row[:5]
        key = (day,sid)
        assert key in KEYS and key not in counts
        assert type(n)==type(h)==int and n>0 and 0<=h<=n and 0<=acc<=1 and abs(acc-h/n)<1e-14
        counts[key] = (n,h,acc)
    b.close()
    nbook=load_workbook(BytesIO(n_bytes),read_only=True,data_only=True)
    nrows=list(nbook['每日预测得分'].values)
    header=next(i for i,r in enumerate(nrows) if len(r)>=5 and r[1]=='被试编号')
    assert tuple(nrows[header][2:5])==('第 1 天（r）','第 2 天（r）','第 3 天（r）')
    score={}
    for row in nrows[header+1:]:
        if not any(x is not None for x in row): continue
        _,sid,*vals=row
        assert sid in IDS
        for day,x in zip(DAYS,vals[:3]):
            assert (day,sid) not in score and math.isfinite(x) and -1<=x<=1
            score[day,sid]=float(x)
    nbook.close()
    ref={}
    for row in csv.DictReader(w_bytes.decode('utf-8-sig').splitlines()):
        for day in DAYS:
            key=(day,row['subject'])
            assert key not in ref
            ref[key]=float(row[day])
    assert set(counts)==set(score)==set(ref)==KEYS
    assert all(abs(score[k]-ref[k])<1e-14 for k in KEYS)
    pairs=[dict(day=day,participant_id=sid,system=SYSTEM[i],total_questions=counts[day,sid][0],
                correct_answers=counts[day,sid][1],accuracy=counts[day,sid][2],eeg_r=score[day,sid])
           for i,day in enumerate(DAYS) for sid in IDS]
    assert Counter(p['day'] for p in pairs)==dict.fromkeys(DAYS,25)
    hashes={p.name:hashlib.sha256(v).hexdigest() for p,v in zip((behavior,neural,wide),(b_bytes,n_bytes,w_bytes))}
    return pairs,hashes

def pearson_p(r,n):
    # Exact null density of Pearson r: (1-u^2)^((n-4)/2) / Beta(1/2,(n-2)/2).
    # Integrate the two symmetric tails by 96-node Gaussian quadrature.
    a=abs(float(r)); nodes,weights=np.polynomial.legendre.leggauss(96)
    z=a+(nodes+1)*(1-a)/2
    c=math.exp(math.lgamma((n-1)/2)-math.lgamma(0.5)-math.lgamma((n-2)/2))
    return float((1-a)*c*np.dot(weights,(1-z*z)**((n-4)/2)))

def permutation(xc,yc,index):
    observed=abs(xc @ yc); rng=np.random.default_rng(SEED+index); hits=0
    for done in range(0,N_PERM,10000):
        order=np.argsort(rng.random((min(10000,N_PERM-done),len(yc))),axis=1)
        hits+=int(np.count_nonzero(np.abs(yc[order] @ xc)>=observed-1e-15))
    return hits,(hits+1)/(N_PERM+1)

def estimates(pairs):
    result=[]
    for i,day in enumerate(DAYS):
        p=[v for v in pairs if v['day']==day]; n=len(p)
        x=np.array([v['eeg_r'] for v in p]);y=np.array([v['accuracy'] for v in p])
        xc=x-x.mean();yc=y-y.mean()
        assert n==25 and np.linalg.norm(xc)>0 and np.linalg.norm(yc)>0
        xc/=np.linalg.norm(xc);yc/=np.linalg.norm(yc)
        r=float(xc @ yc); hits,p_perm=permutation(xc,yc,i)
        assert abs(r-np.corrcoef(x,y)[0,1])<1e-13
        lo,hi=np.tanh(np.arctanh(r)+np.array([-1,1])*1.96/math.sqrt(n-3))
        result.append(dict(day=day,system=SYSTEM[i],n=n,mean_accuracy_percent=float(y.mean()*100),
                       mean_eeg_r=float(x.mean()),r=r,ci_low=float(lo),ci_high=float(hi),
                       p_two_sided=pearson_p(r,n),permutation_exceedances=hits,
                       p_permutation_two_sided=p_perm))
    ps=np.array([v['p_permutation_two_sided'] for v in result]); order=np.argsort(ps)
    adj=np.minimum.accumulate((ps[order]*len(ps)/np.arange(1,len(ps)+1))[::-1])[::-1]
    for j,k in enumerate(order):result[k]['q_permutation_BH_3days']=min(1.,float(adj[j]))
    return result

def tab(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t')
        w.writeheader();w.writerows(rows)

def main():
    if __package__:
        from .draw_figure6 import draw
    else:
        from draw_figure6 import draw
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--behavior',type=Path,required=True)
    ap.add_argument('--eeg',type=Path,required=True)
    ap.add_argument('--eeg-csv',type=Path,required=True,help='Wide table of the same 75 rerun EEG scores; cross-check only.')
    ap.add_argument('--out',type=Path,required=True,help='A new output directory (never overwrite).')
    args=ap.parse_args()
    pairs,hashes=session_tables(args.behavior,args.eeg,args.eeg_csv)
    res=estimates(pairs)
    args.out.mkdir(parents=True,exist_ok=False)
    tab(args.out/'day_statistics.tsv',res);tab(args.out/'paired_subject_days.tsv',pairs)
    meta={'input_sha256':hashes,'scope':'Within-day, across participants; 25 same participants across three days; no pooled analysis.',
          'neural_metric':'fisher_mean_pooled_channel_r, held-out stories, ds008834 v1.0.4 (2026-12-07 rerun)',
          'behavior':'Daily correct_answers / total_questions from the specified workbook. Previously traced to integer reconstruction of historical session targets, not authenticated response logs.',
          'ci':'Fisher z +/- 1.96 / sqrt(n-3). Pointwise 95% CI for mean OLS response shown in panels a-c (df=23, t=2.069).',
          'p':'Parametric: two-sided exact Pearson null. Permutation: shuffle subjects within day, two-sided, plus-one correction.',
          'permutations':N_PERM,'seeds':[SEED+i for i in range(3)],'adjustment':'Benjamini-Hochberg on 3 permutation p-values.'}
    (args.out/'run_info.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    draw(pairs,res,args.out)
    print(json.dumps(res,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
