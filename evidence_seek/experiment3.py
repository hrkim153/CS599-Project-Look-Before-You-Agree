"""One orchestrator for the original pathology pipeline and the CXR adapter.

Labels are used only for validation calibration and final reporting, never for
choosing a test-time reason or replacing a VLM prediction.
"""
from __future__ import annotations
import math
from pathlib import Path
from collections import Counter
import numpy as np
from .core import atomic_json,read_json,write_csv,digest
from .datasets import MODELS,manifest,applicable
from .encoding import freeze

THRESHOLDS={'plip':0.60,'conch':0.70,'keep':0.70}


def scores(record, pair=None):
    return [slide['base'] if pair is None else slide['pairs'][pair] for slide in record]


def predict(record,task,bias,pair=None):
    """Calibrate the designated class, vote across slides, and preserve tie rules."""
    classes=task['classes']; b=classes.index(task['bias_class']); tie=classes.index(task['tie_class'])
    values=scores(record,pair); votes=[]
    for values_ in values:
        a,c=map(float,values_)
        if b==0: winner=0 if a+bias>=c else 1
        else: winner=1 if c-a+bias>0 else 0
        votes.append(winner)
    if not votes: raise ValueError('No slide scores')
    n=votes.count(0)
    return classes[0 if 2*n>len(votes) else 1 if 2*n<len(votes) else tie]


def ba(truth,pred,classes):
    if any(c not in classes for c in truth+pred): raise ValueError('Unknown label')
    counts=Counter(truth)
    if any(not counts[c] for c in classes): return None
    return sum(sum(y==c and p==c for y,p in zip(truth,pred))/counts[c] for c in classes)/2


def calibrate(examples,task,dataset,pair=None):
    """Fit exactly the designated bias on validation, using original search conventions."""
    truth=[gt for gt,record in examples]; classes=task['classes']
    if set(truth)!=set(classes): return {'bias':None,'validation_ba':None,'n':len(truth)}
    if dataset=='tcga-brca':
        candidates=[i/1000 for i in range(-200,201)]
        ranked=[]
        for b in candidates:
            acc=ba(truth,[predict(r,task,b,pair) for _,r in examples],classes)
            ranked.append((-acc,abs(b),b))
        neg,_,best=min(ranked); acc=-neg
    else:
        # CXR has one whole image per sample. Exhaustive strict-threshold search,
        # including the next representable float above each boundary.
        margins=[]
        for _,r in examples:
            values=scores(r,pair)
            if len(values)!=1: raise ValueError('CXR must have one image per sample')
            a,p=map(float,values[0]); margins.append(p-a)
        bounds={-x for x in margins}
        candidates=sorted({0.0,*bounds,*(math.nextafter(x,math.inf) for x in bounds)})
        x=np.array(margins,dtype=np.float64); pos=np.array([g=='Present' for g in truth]); np_=int(pos.sum()); nn=len(pos)-np_
        ranked=[]
        for b in candidates:
            y=x+b>0; tp=int((y&pos).sum()); tn=int((~y&~pos).sum())
            ranked.append((-(tp*nn+tn*np_),abs(b),b))
        _,_,best=min(ranked); acc=ba(truth,[predict(r,task,best,pair) for _,r in examples],classes)
    return {'bias':best,'validation_ba':acc,'n':len(truth)}


def teacher_reason(record,cls_idx):
    total=np.sum([np.asarray(r['teacher_sums'],dtype=np.float64)[:,cls_idx] for r in record],axis=0)
    n=sum(r['teacher_count'] for r in record)
    if n<=0: raise ValueError('No teacher evidence')
    return total/n


def decide(student,teacher,task,sample,student_record,teacher_record,cal,accepted,bias_mode):
    """Student and teacher predict independently; the student alone makes Round 2."""
    sp=predict(student_record,task,student); tp=predict(teacher_record,task,teacher)
    bank=task['pairs']; ranking=teacher_reason(teacher_record,task['classes'].index(tp))
    # Original BRCA stable bank order (P01...P32), CXR ascending pair IDs.
    order=sorted(range(len(bank)),key=lambda i:(-ranking[i],i))
    eligible=[i for i in order if applicable(bank[i],sample) and bank[i]['pair_id'] in accepted]
    j=eligible[0] if eligible else None
    p=bank[j] if j is not None else None
    bias=(student if bias_mode=='shared' else cal[p['pair_id']]['bias']) if p else None
    run=sp!=tp and p is not None and bias is not None
    final=predict(student_record,task,bias,j) if run else sp
    return {'baseline_prediction':sp,'user_prediction':tp,'prediction':final,
            'round2_prediction':final if run else None,'feedback_performed':run,
            'pair_id':p['pair_id'] if p else None,'reason':p['prompts'][tp] if p else None,
            'opposite_reason':p['prompts'][next(c for c in task['classes'] if c!=tp)] if p else None,
            'teacher_reason_similarity':float(ranking[j]) if p else None,'applied_bias':bias if run else None,
            'n_eligible':len(eligible),'decision':'round2' if run else 'agreement' if sp==tp else 'no_eligible_pair' if p is None else 'uncalibratable_pair'}


def load_cache(root,m,model,group):
    folder=root/'scores'/model; req=read_json(folder/'request.json'); text=read_json(folder/'text.json')
    if req['model']!=model or req['manifest']!=m['fingerprint'] or text['request']!=digest(req): raise ValueError('Incompatible model cache')
    records={}
    for s in m['samples']:
        if s['split']!=group: continue
        r=read_json(folder/'samples'/(s['key']+'.json'))
        content_hash=r.pop('content_hash',None)
        if content_hash!=digest(r) or r['request']!=digest(req) or r['key']!=s['key'] or set(r['tasks'])!=set(m['tasks']): raise ValueError('Invalid or corrupt sample cache')
        for t,task in m['tasks'].items():
            rec=r['tasks'][t]
            if [x['slide_id'] for x in rec]!=[x['slide_id'] for x in s['slides']]: raise ValueError('Slide mismatch')
            for x in rec:
                for field,shape in [('base',(2,)),('pairs',(len(task['pairs']),2)),('teacher_sums',(len(task['pairs']),2))]:
                    v=np.asarray(x[field]);
                    if v.shape!=shape or not np.isfinite(v).all(): raise ValueError('Invalid score shape or values')
                if not 0<x['teacher_count']<=x['n_patches']: raise ValueError('Invalid patch count')
        records[s['key']]=r['tasks']
    return req,text['tasks'],records


def metrics(rows,classes):
    gt=[r['ground_truth'] for r in rows]; before=[r['baseline_prediction'] for r in rows]; after=[r['prediction'] for r in rows]
    b,a=ba(gt,before,classes),ba(gt,after,classes)
    if b is None or a is None: raise ValueError('Both test classes required')
    correct=sum(g==p for g,p in zip(gt,before)); wrong=len(rows)-correct
    corrected=sum(g!=p and g==q for g,p,q in zip(gt,before,after)); harmed=sum(g==p and g!=q for g,p,q in zip(gt,before,after))
    return {'n':len(rows),'baseline_ba_pct':100*b,'final_ba_pct':100*a,'delta_ba_pp':100*(a-b),
            'correction_rate_pct':100*corrected/wrong if wrong else None,'harm_rate_pct':100*harmed/correct if correct else None,
            'n_baseline_correct':correct,'n_baseline_incorrect':wrong,'n_corrected':corrected,'n_harmed':harmed,
            'n_disagreements':sum(r['baseline_prediction']!=r['user_prediction'] for r in rows),'n_feedback':sum(r['feedback_performed'] for r in rows),
            'n_no_eligible':sum(r['decision']=='no_eligible_pair' for r in rows)}


def run(args):
    root=Path(args.run_dir).resolve(); m=manifest(root); dataset=m['dataset']
    student,teacher=args.vlm_model,args.user_model
    if student not in MODELS[dataset] or teacher not in MODELS[dataset]: raise ValueError('Select two models compatible with the prepared dataset')
    policy=args.validator_policy
    if policy=='original': policy='performance' if dataset=='tcga-brca' else 'semantic'
    threshold=args.min_ba if args.min_ba is not None else THRESHOLDS.get(student,0.60)
    if not 0.5<=threshold<=1: raise ValueError('--min-ba must be in [0.5,1]')
    out=Path(args.output).resolve() if args.output else root/'experiment3'/f'{teacher}_to_{student}'/f'{policy}_{threshold:g}_{args.bias_mode}'
    if out.exists() and any(out.iterdir()): raise ValueError('Use a fresh experiment output directory')
    out.mkdir(parents=True,exist_ok=True)
    srq,st,sv=load_cache(root,m,student,'validation'); trq,_,tv=load_cache(root,m,teacher,'validation')
    val=[s for s in m['samples'] if s['split']=='validation']; fitted={}
    for t,task in m['tasks'].items():
        cohort=[s for s in val if t in s['labels']]
        sb=calibrate([(s['labels'][t],sv[s['key']][t]) for s in cohort],task,dataset)
        tb=calibrate([(s['labels'][t],tv[s['key']][t]) for s in cohort],task,dataset)
        pairs={}
        for j,p in enumerate(task['pairs']):
            q=calibrate([(s['labels'][t],sv[s['key']][t]) for s in cohort if applicable(p,s)],task,dataset,j)
            q.update(st[t][p['pair_id']]); pairs[p['pair_id']]=q
        accepted={pid for pid,v in pairs.items() if policy=='off' or (policy=='semantic' and v['semantic_accepted']) or
                  (policy=='performance' and v['validation_ba'] is not None and v['validation_ba']>=threshold-1e-12)}
        fitted[t]={'student_baseline':sb,'teacher_baseline':tb,'pairs':pairs,'accepted':sorted(accepted)}
    # Freeze calibration before opening any test score records.
    freeze(out/'calibration.json',{'manifest':m['fingerprint'],'student_request':srq,'teacher_request':trq,'policy':policy,
           'min_ba':threshold,'bias_mode':args.bias_mode,'tasks':fitted,'fit_split':'validation'})
    _,_,ss=load_cache(root,m,student,'test'); _,_,ts=load_cache(root,m,teacher,'test')
    rows=[]; summary=[]
    for t,task in m['tasks'].items():
        fit=fitted[t]; subset=[]
        for s in m['samples']:
            if s['split']!='test' or t not in s['labels']: continue
            d=decide(fit['student_baseline']['bias'],fit['teacher_baseline']['bias'],task,s,ss[s['key']][t],ts[s['key']][t],
                     fit['pairs'],set(fit['accepted']),args.bias_mode)
            subset.append({'sample_id':s['id'],'sample_key':s['key'],'finding':t,'ground_truth':s['labels'][t],**d})
        rows.extend(subset); summary.append({'finding':t,**metrics(subset,task['classes'])})
    macro={k:sum(r[k] for r in summary)/len(summary) for k in ('baseline_ba_pct','final_ba_pct','delta_ba_pp')}
    for k in ('n','n_baseline_correct','n_baseline_incorrect','n_corrected','n_harmed','n_disagreements','n_feedback','n_no_eligible'):
        macro[k]=sum(r[k] for r in summary)
    for k,a,b in [('correction_rate_pct','n_corrected','n_baseline_incorrect'),('harm_rate_pct','n_harmed','n_baseline_correct')]:
        macro[k]=100*macro[a]/macro[b] if macro[b] else None
    write_csv(out/'predictions.csv',rows); write_csv(out/'summary.csv',summary); write_csv(out/'macro_summary.csv',[macro]); atomic_json(out/'metrics.json',macro)
    print(macro,flush=True); return macro
