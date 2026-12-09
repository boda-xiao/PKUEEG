"""PKUEEG Figure 6. Pair day-specific EEG and behavior by subject, not row order."""
from pathlib import Path
import argparse, csv, hashlib, json, math
from io import BytesIO, StringIO
import numpy as np

DAYS = ('day1', 'day2', 'day3')
SYSTEM = ('NeuroScan', 'NeuroScan', 'Neuracle')
IDS = tuple(f'sub-{i:02d}' for i in range(1,26))
KEYS = {(day, sid) for day in DAYS for sid in IDS}
SEED, N_PERM = 20260907, 200_000
NEURAL_METRIC = 'fisher_mean_pooled_channel_r'


def _reader(raw, delimiter, required, name):
    """Read UTF-8 data while allowing additional columns in real TRF outputs."""
    reader = csv.DictReader(StringIO(raw.decode('utf-8-sig'), newline=''),
                            delimiter=delimiter, strict=True)
    fields = reader.fieldnames or []
    if len(set(fields)) != len(fields) or not set(required).issubset(fields):
        raise ValueError(f'{name}: expected unique column names including {", ".join(required)}')
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f'{name}, line {reader.line_num}: wrong number of fields')
        yield row


def _key(table, day, subject, source):
    key = (day, subject)
    if key not in KEYS:
        raise ValueError(f'{source}: unexpected participant/day {key!r}')
    if key in table:
        raise ValueError(f'{source}: duplicate participant/day {key!r}')
    return key


def _counts(total, correct, accuracy, source):
    if (type(total) is not int or type(correct) is not int or total <= 0
            or not 0 <= correct <= total or not isinstance(accuracy, (int, float))
            or not 0 <= accuracy <= 1 or abs(accuracy - correct/total) > 1e-12):
        raise ValueError(f'{source}: invalid counts or accuracy inconsistent with correct_answers / total_questions')
    return total, correct, float(accuracy)


def _score(x, source):
    value = float(x)
    if not math.isfinite(value) or not -1 <= value <= 1:
        raise ValueError(f'{source}: EEG prediction score must be finite and in [-1, 1]')
    return value


def _pairs(counts, scores):
    for label, table in [('behavior', counts), ('EEG', scores)]:
        if table.keys() != KEYS:
            raise ValueError(f'{label}: expected 25 participants × 3 days; missing {sorted(KEYS - table.keys())}')
    return [dict(day=day, participant_id=sid, system=SYSTEM[i],
                 total_questions=counts[day,sid][0], correct_answers=counts[day,sid][1],
                 accuracy=counts[day,sid][2], eeg_r=scores[day,sid])
            for i,day in enumerate(DAYS) for sid in IDS]


def load_public_tables(behavior, neural_summary):
    """Pair the published behavior TSV and the TRF subject_day_summary.csv by ID."""
    behavior, neural_summary = Path(behavior), Path(neural_summary)
    behavior_bytes, neural_bytes = behavior.read_bytes(), neural_summary.read_bytes()
    counts, scores = {}, {}
    if behavior.name == neural_summary.name:
        raise ValueError('Behavior and EEG inputs need distinct filenames for input checksums')
    for row in _reader(behavior_bytes, '\t', ('participant_id', 'session_id', 'total_questions',
                        'correct_answers', 'comprehension_accuracy'), behavior.name):
        session = row['session_id']
        if not session.startswith('ses-'):
            raise ValueError(f'{behavior.name}: expected a session_id such as ses-day1; got {session!r}')
        k = _key(counts, session.removeprefix('ses-'), row['participant_id'], behavior.name)
        counts[k] = _counts(int(row['total_questions']), int(row['correct_answers']),
                            float(row['comprehension_accuracy']), f'{behavior.name}, {k!r}')
    for row in _reader(neural_bytes, ',', ('subject', 'day', NEURAL_METRIC), neural_summary.name):
        k = _key(scores, row['day'], row['subject'], neural_summary.name)
        scores[k] = _score(row[NEURAL_METRIC], f'{neural_summary.name}, {k!r}')
    hashes = {behavior.name: hashlib.sha256(behavior_bytes).hexdigest(),
              neural_summary.name: hashlib.sha256(neural_bytes).hexdigest()}
    return _pairs(counts, scores), hashes

def session_tables(behavior, neural, wide):
    """Compatibility reader for the original workbooks and wide cross-check CSV."""
    from openpyxl import load_workbook
    b_bytes, n_bytes, w_bytes = (p.read_bytes() for p in (behavior, neural, wide))
    b = load_workbook(BytesIO(b_bytes),read_only=True,data_only=True)
    sheet = b['准确率核对']
    rows = iter(sheet.values)
    if tuple(next(rows, ())[:5]) != ('被试','实验天','总题数','正确数','准确率'):
        raise ValueError('Unexpected behavior workbook header')
    counts = {}
    for row in rows:
        if not any(x is not None for x in row): continue
        sid,day,n,h,acc = row[:5]
        key = _key(counts, day, sid, behavior.name)
        counts[key] = _counts(n,h,acc,behavior.name)
    b.close()
    nbook=load_workbook(BytesIO(n_bytes),read_only=True,data_only=True)
    nrows=list(nbook['每日预测得分'].values)
    header=next((i for i,r in enumerate(nrows) if len(r)>=5 and r[1]=='被试编号'), None)
    if header is None or tuple(nrows[header][2:5]) != ('第 1 天（r）','第 2 天（r）','第 3 天（r）'):
        raise ValueError('Unexpected EEG workbook header')
    score={}
    for row in nrows[header+1:]:
        if not any(x is not None for x in row): continue
        _,sid,*vals=row
        for day,x in zip(DAYS,vals[:3]):
            key = _key(score, day, sid, neural.name)
            score[key]=_score(x, neural.name)
    nbook.close()
    ref={}
    for row in _reader(w_bytes, ',', ('subject', *DAYS), wide.name):
        for day in DAYS:
            key=_key(ref, day, row['subject'], wide.name)
            ref[key]=_score(row[day], wide.name)
    pairs = _pairs(counts, score)
    if ref.keys() != KEYS or any(abs(score[k]-ref[k])>=1e-14 for k in KEYS):
        raise ValueError('The wide EEG CSV does not match the EEG workbook')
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
        if n!=25 or np.ptp(x)==0 or np.ptp(y)==0:
            raise ValueError(f'{day}: Pearson r requires 25 paired subjects and variation in both measures')
        xc=x-x.mean();yc=y-y.mean()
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
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--behavior',type=Path,required=True,
                    help='Public reference/pkueeg_comprehension_accuracy.tsv, or the behavior workbook in legacy mode.')
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--neural-summary',type=Path,
                      help='subject_day_summary.csv written by pkueeg_trf_prediction.py (all subjects and days).')
    mode.add_argument('--eeg',type=Path,help='Legacy mode: EEG-score workbook; requires --eeg-csv.')
    ap.add_argument('--eeg-csv',type=Path,help='Legacy mode only: wide EEG CSV cross-check for --eeg.')
    ap.add_argument('--out',type=Path,required=True,help='A new output directory (never overwrite).')
    args=ap.parse_args()
    if (args.eeg is None) != (args.eeg_csv is None):
        ap.error('--eeg and --eeg-csv must be used together in legacy mode')
    if args.out.exists():
        ap.error('--out must be a new directory')
    try:
        if args.neural_summary is not None:
            pairs,hashes=load_public_tables(args.behavior,args.neural_summary)
            input_mode='behavior_tsv_and_trf_summary_csv'
        else:
            pairs,hashes=session_tables(args.behavior,args.eeg,args.eeg_csv)
            input_mode='legacy_workbooks_and_wide_csv'
    except (ValueError, KeyError, OSError, csv.Error) as exc:
        ap.error(str(exc))
    if __package__:
        from .draw_figure6 import draw
    else:
        from draw_figure6 import draw
    res=estimates(pairs)
    args.out.mkdir(parents=True,exist_ok=False)
    tab(args.out/'day_statistics.tsv',res);tab(args.out/'paired_subject_days.tsv',pairs)
    meta={'input_mode':input_mode,'input_sha256':hashes,'scope':'Within-day, across participants; 25 same participants across three days; no pooled analysis.',
          'neural_metric':NEURAL_METRIC,
          'behavior':'Participant-by-recording-day comprehension summary. Counts are not independently verified against item-level response records.',
          'ci':'Fisher z +/- 1.96 / sqrt(n-3). Pointwise 95% CI for mean OLS response shown in panels a-c (df=23, t=2.069).',
          'p':'Parametric: two-sided exact Pearson null. Permutation: shuffle subjects within day, two-sided, plus-one correction.',
          'permutations':N_PERM,'seeds':[SEED+i for i in range(3)],'adjustment':'Benjamini-Hochberg on 3 permutation p-values.'}
    (args.out/'run_info.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    draw(pairs,res,args.out)
    print(json.dumps(res,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
