from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json, sys
import numpy as np

root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root/"tools"))
import compare_adoption_rules as ar
import describe_order_ambiguity as amb
from trust_guard import certify_order
ts=root/"trust-study"
sources=set()
def text_json(p):
    sources.add(p)
    return json.loads(p.read_text(encoding="utf-8"))
def lines(p):
    sources.add(p)
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]
def array(p):
    sources.add(p)
    return np.load(p)
label={"cause_first","effect_first"}
shape={}
sen={}
adopted={}
for video in ('cradle','carom','external'):
    if video=='cradle':
        t=text_json(ts/'real/truth.json')['events']
        item={(p['contact_frame'],p['side'],p['d']):p for p in t if p['true_gap_frames'] is not None}
        pos=array(ts/'real/truth_gaps.npy')
        logs=[ts/'real/records.jsonl',ts/'models/cradle/records.jsonl']
        def key(r): return r['contact_frame'],r['side'],r['d']
        def prog(p):
            idx=ar.cradle.window_indices(p['contact_frame'])
            return ar.cradle.event_progress(pos[idx],p,p['d'])
    else:
        t=text_json(ts/video/'truth.json')['pairs']
        item={p['pair_id']:p for p in t if p['usable']}
        pos=array(ts/video/'truth_positions.npy')
        logs=ar.LOGS[video]
        def key(r): return r['pair_id']
        def prog(p):
            lo,hi=p['window']; sliced=pos[lo:hi+1]
            return ar.rc.progress(sliced,p['first']),ar.rc.progress(sliced,p['second'])
    readable={}
    def signed(a,b):
        k=~(np.isnan(a)|np.isnan(b))
        return list(a[k]),list(b[k])
    source_order={}
    for k,p in item.items():
        a,b=signed(*prog(p))
        d=ar.cradle.tier_order(certify_order(a,b,margin=2.0)) if a else "unmeasurable"
        source_order[k]=d
    registry={}
    for f in logs:
        for row in lines(f):
            if row['method'] not in ar.NAMES or key(row) not in item: continue
            k=(key(row),row['stride'],row['phase'])
            registry.setdefault(row['method'],{})[k]=row
    shape[video]={}
    for name,rows in registry.items():
        out={'outputs':len(rows),'unreadable':0,'reported_with_separating':0,'dense_separating':0,'dense_without_support':0,'both_same_30fps_interval':0,'reversal':0,'distinct_separating_pairs':0}
        unique=set()
        for k,row in rows.items():
            o=row['output']['order']
            if o not in label:
                out['unreadable']+=1
                continue
            if row['tier1']['order'] in label:
                out['reported_with_separating']+=1
                unique.add(k[0])
            if o=='effect_first':
                out['reversal']+=1
                p=item[k[0]]
                s=source_order[k[0]]=='cause_first'
                out['dense_separating' if s else 'dense_without_support']+=1
                a,b=(p['cause_frame'],p['effect_frame']) if video=='cradle' else (p['first_time'],p['second_time'])
                out['both_same_30fps_interval']+=int(np.floor(a)==np.floor(b))
                if video!='cradle' and p['family']=='crossing' and abs(row['output']['gap_frames'])>=1:
                    adopted.setdefault(video,[]).append(dict(pair_id=k[0],stride=k[1],phase=k[2],model=ar.NAMES[name],dense_separating=bool(s),source_gap=p['true_gap_frames']))
        out['distinct_separating_pairs']=len(unique)
        shape[video][ar.NAMES[name]]=out
    common=set.intersection(*(set(d) for d in registry.values()))
    readable_common={k for k in common if all(d[k]['output']['order'] in label for d in registry.values())}
    shape[video]['common']={'scheduled':len(common),'readable':len(readable_common),
        'reversed_by_model':{ar.NAMES[n]:sum(d[k]['output']['order']=='effect_first' for k in readable_common) for n,d in registry.items()}}
    if video=='cradle': continue
    tracked={}
    for rec in lines(ts/'order-aware'/video/'recordings.jsonl'):
        rk=rec['segment_start'],rec['stride'],rec['phase']
        f=ts/'order-aware'/video/'positions'/f'{rk[0]}_s{rk[1]}_p{rk[2]}.npz'
        sources.add(f)
        with np.load(f) as a:
            tracked[rk]=(rec['kept_first']+rec['stride']*np.arange(rec['kept_frames']),a['input'])
    matches=0
    sweep={m:Counter() for m in (2,3,4,6,9)}
    for (pid,stride,phase),r in registry['neural_rife_v46'].items():
        p=item[pid]
        lo,hi=p['window']
        start=0 if video=='external' else p['segment'][0]
        t,a=tracked[start,stride,phase]
        z=a[(t>=lo)&(t<=hi)]
        a,b=signed(ar.rc.progress(z,p['first']), ar.rc.progress(z,p['second']))
        baseline=ar.cradle.tier_order(certify_order(a,b,margin=2.0)) if a else "unmeasurable"
        assert baseline==r['tier1']['order'],(video,pid,stride,phase,baseline,r['tier1'])
        matches+=1
        # Hold the original backward-motion cutoff (4 px) fixed to isolate position margin.
        for m,c in sweep.items():
            if baseline=='unmeasurable': c['unmeasurable']+=1; continue
            first=any(x>m and y< -m for x,y in zip(a,b))
            second=any(y>m and x< -m for x,y in zip(a,b))
            c['reference_match' if first and not second else 'reference_reversal' if second and not first else 'withheld']+=1
    sen[video]={'logged_cases_reproduced':matches,'sweep':sweep}

def groups(files):
    ans={}
    for p in files:
        for r in lines(p):
            if r["method"] not in ar.NAMES: continue
            ans.setdefault((r["seed"],r['stride']),{})[ar.NAMES[r["method"]]]=r
    return ans
syn=groups([*sorted((ts/'holdout').glob('records_shard*.jsonl')),*sorted((ts/'models-holdout').glob('records_shard*.jsonl'))])
common=[v for v in syn.values() if len(v)==3 and all(r['output']['measured'] for r in v.values())]
syn_counts={}
for m in ('RIFE','IFRNet','CAIN'):
    rr=[v[m] for v in syn.values()]
    syn_counts[m]={'total':len(rr),'unreadable':sum(not r['output']['measured'] for r in rr),
                   'kept_changed':sum(bool(r['anchor_max_pixel_difference']) for r in rr),
                   'common_reversed':sum(not d[m]['output_correct'] for d in common)}
key_exact=0
margin_between_frames=Counter()
scenes={v['seed']:v for v in text_json(ts/'holdout/scenes.json')}
for (seed,stride),v in syn.items():
    s=scenes[seed]
    motions={c:amb.rts.Motion(**s['motions'][c]) for c in ('red','blue')}
    f,g=sorted(motions,key=lambda c: motions[c].crossing)
    step=stride/amb.rts.FPS
    idx=amb.interval_of(motions[f].crossing,step)
    if idx!=amb.interval_of(motions[g].crossing,step):
        if v['RIFE']['tier1']['order'] not in ('red_first','blue_first'):
            between=[j*step for j in range(idx+1,amb.interval_of(motions[g].crossing,step)+1)]
            margin_between_frames['inputs']+=1
            for margin in (0,.5,1,1.5):
                cleared=any(amb.rts.progress_at(t,s["family"],motions[f])>margin and amb.rts.progress_at(t,s["family"],motions[g]) < -margin for t in between)
                margin_between_frames[str(margin)]+=int(cleared)
        continue
    lo=idx*step; hi=lo+step
    windows={c:amb.crossing_window(amb.rts.progress_at(lo,s['family'],m),amb.rts.progress_at(hi,s['family'],m),lo,hi,0) for c,m in motions.items()}
    gap=motions[g].crossing-motions[f].crossing
    key_exact += int(max(windows[g][0],windows[f][0]-gap) <= min(windows[g][1],windows[f][1]-gap))
result={'sparse_margin_sweep':sen,'recorded_output':shape,'adopted_reversals':adopted,
        'synthetic':{'common_readable_inputs':len(common),'models':syn_counts,'fixed_gap_exact':key_exact,'intervening_frame_margin_check':margin_between_frames},
        'sha256':{p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}}
print(json.dumps({k:v for k,v in result.items() if k not in ('sha256','adopted_reversals')},indent=1))
print('Adopted reversals: dense frame support',Counter((video,r['dense_separating']) for video, rows in adopted.items() for r in rows))
Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
