"""Dataset adapters: produce the same two-class task/sample schema for both modalities."""
from __future__ import annotations
import csv
import gzip
import re
from collections import Counter, defaultdict
from pathlib import Path
from .core import atomic_json, digest, read_json, write_csv, clip_prompt_groups
from .cxr_prompts import FIVE_FINDINGS, A4_PROMPT_GROUPS
from . import data, merge_clinical, split

CONFIG = Path(__file__).resolve().parents[1] / 'configs'
MODELS = {'tcga-brca': ('plip','conch','keep'), 'mimic-cxr': ('biomedclip','medsiglip')}
BRCA_TASK = 'cancer_type_detailed'
CXR_LABELS = dict(zip(FIVE_FINDINGS, ['Atelectasis','Cardiomegaly','Consolidation','Edema','Pleural Effusion']))


def rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def entry(path, slide_id):
    path = Path(path).resolve()
    st = path.stat()
    return {'path': str(path), 'slide_id': slide_id, 'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def check_entry(e):
    st = Path(e['path']).stat()
    if (st.st_size, st.st_mtime_ns) != (e['size'], e['mtime_ns']):
        raise ValueError(f"Input changed since preparation: {e['path']}")


def brca_inventory(wsi_dir, out):
    """Create the minimal clinical-slide index from GDC diagnostic SVS filenames.

    Supply the original clinical_wsi_dataset.csv instead to reproduce its exact pool.
    """
    records = []
    pattern = re.compile(r'^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-01[A-Z0-9]-[A-Z0-9]{2}-DX\d+(?:\.|$)', re.I)
    for p in sorted(Path(wsi_dir).rglob('*')):
        if not p.is_file() or p.suffix.lower() != '.svs':
            continue
        m = pattern.match(p.stem)
        if m:
            records.append({'dataset_id':'tcga_brca','slide_id':p.stem,'patient_id':m[1].upper()})
    if not records:
        raise ValueError('No TCGA primary diagnostic SVS files found; preserve original GDC filenames')
    write_csv(out, records, ['dataset_id','slide_id','patient_id'])
    return out


def brca(args, root):
    cfg = read_json(args.config or CONFIG/'brca.json')
    cfg.update(seed=args.seed, subset_seed=args.seed, subset_per_class=2*args.per_class)
    wsi = Path(args.data_dir).resolve()
    if not wsi.is_dir():
        raise ValueError(f'Missing WSI directory: {wsi}')
    reference = read_json(CONFIG/'brca_reference_split.json') if args.reference_split else None
    if reference:
        if args.clinical_csv or (args.seed,args.split_seed,args.per_class)!=(2026,2026,50):
            raise ValueError('--reference-split requires the original seeds/size and no --clinical-csv')
        cfg['subset_per_class']=0
        clinical=root/'clinical_wsi_dataset.csv'
        write_csv(clinical,[{'dataset_id':p['dataset_id'],'patient_id':p['patient_id'],'slide_id':sid}
                           for pts in reference['groups'].values() for p in pts for sid in p['slide_ids']])
    else:
        clinical = Path(args.clinical_csv) if args.clinical_csv else brca_inventory(wsi,root/'clinical_wsi_dataset.csv')
    if not args.cbioportal_tsv:
        raise ValueError('--cbioportal-tsv is required for TCGA-BRCA')
    merged = root/'merged_clinical.csv'
    merge_clinical.merge(clinical, args.cbioportal_tsv, merged)
    pool = data.prepare(merged,wsi,root/'cohort',cfg)
    if reference:
        lookup={(p['dataset_id'],p['patient_id']):p for p in pool['patients']}
        parts={g:[lookup[(p['dataset_id'],p['patient_id'])] for p in pts] for g,pts in reference['groups'].items()}
        for g,pts in parts.items():
            if Counter(p['labels'][BRCA_TASK] for p in pts)!=Counter({'IDC':50,'ILC':50}):
                raise ValueError('Reference split label counts changed; check the original cBioPortal export')
            for p,ref in zip(pts,reference['groups'][g]):
                if [s['slide_id'] for s in p['slides']]!=ref['slide_ids']: raise ValueError('Reference slide mismatch')
    else:
        parts = split.split_patients(pool['patients'],args.per_class,args.split_seed)
    pairs = read_json(CONFIG/'brca_pairs.json')
    task = {'classes':['IDC','ILC'], 'bias_class':'IDC', 'tie_class':'IDC',
            'prompts':clip_prompt_groups(BRCA_TASK, ['IDC','ILC'], cfg),
            'pairs':[{'pair_id':p['pair_id'],'prompts':{c:p[c] for c in ('IDC','ILC')}} for p in pairs]}
    samples = []
    for group, patients in parts.items():
        for p in patients:
            samples.append({'key':p['key'],'id':p['patient_id'],'split':group,'labels':p['labels'],'slides':p['slides']})
    return {'dataset':'tcga-brca','unit':'patient','config':cfg,'tasks':{BRCA_TASK:task},'samples':samples,
            'source_cohort':pool['fingerprint'],'reference_split':bool(reference),'seed':args.seed,'split_seed':args.split_seed}


def cxr(args, root):
    if not args.official_labels or not args.metadata:
        raise ValueError('--official-labels and --metadata are required for MIMIC-CXR')
    directory = Path(args.data_dir).resolve()
    label_index = {}
    for r in rows(args.official_labels):
        if r['study_id'] in label_index: raise ValueError('Duplicate official study label')
        label_index[r['study_id']] = r
    meta = defaultdict(list)
    for r in rows(args.metadata): meta[r['study_id']].append(r)
    tasks = {}
    for finding in FIVE_FINDINGS:
        bank = read_json(CONFIG/f'cxr_patterns_{finding}.json')
        tasks[finding] = {'classes':['Absent','Present'],'bias_class':'Present','tie_class':'Absent',
                          'prompts':A4_PROMPT_GROUPS[finding], 'pairs':bank['pairs']}
    samples, seen, subjects = [],set(),defaultdict(set)
    for r in rows(directory/'mimic-cxr.csv'):
        group = {'valid':'validation','test':'test'}.get(r['split'])
        if not group: continue
        filename = r['filename']
        match = re.fullmatch(r's(\d+)\.jpg', filename)
        if not match or filename in seen: raise ValueError(f'Invalid or duplicate study filename: {filename}')
        seen.add(filename)
        sid = match[1]
        if len(meta[sid]) != 1:
            raise ValueError(f'{sid}: expected exactly one official image; cannot infer DICOM identity')
        m = meta[sid][0]
        if sid not in label_index: raise ValueError(f'Missing official labels for study {sid}')
        labels = {}
        for f,column in CXR_LABELS.items():
            raw = label_index[sid][column].strip()
            if raw in {'0','0.0','1','1.0'}: labels[f] = 'Present' if float(raw) else 'Absent'
        e = entry(directory/r['split']/filename, filename)
        if directory not in Path(e['path']).parents: raise ValueError('Image outside dataset root')
        if m.get('subject_id'): subjects[group].add(m['subject_id'])
        samples.append({'key':digest([r['split'],filename])[:24],'id':filename,'split':group,
                        'labels':labels,'slides':[e], 'metadata':{'view':m.get('ViewPosition',''),
                        'position':m.get('PatientOrientationCodeSequence_CodeMeaning','') or 'UNKNOWN',
                        'study_id':sid,'dicom_id':m['dicom_id']}})
    samples.sort(key=lambda s:(s['split'],s['id']))
    overlap = subjects['validation'] & subjects['test']
    if overlap: print(f'WARNING: {len(overlap)} subjects overlap across the supplied image splits; preserving original split.',flush=True)
    return {'dataset':'mimic-cxr','unit':'image','config':{'clip_top_k':1},'tasks':tasks,'samples':samples,
            'subject_overlap_count':len(overlap),'checkpoint_config':read_json(CONFIG/'cxr_checkpoints.json')}


def prepare(args):
    root = Path(args.run_dir).resolve()
    if root.exists() and any(root.iterdir()): raise ValueError('Prepare requires a fresh run directory')
    root.mkdir(parents=True,exist_ok=True)
    m = brca(args,root) if args.dataset=='tcga-brca' else cxr(args,root)
    if len({s['key'] for s in m['samples']})!=len(m['samples']): raise ValueError('Duplicate sample keys')
    inventory = {}
    for group in ('validation','test'):
        subset=[s for s in m['samples'] if s['split']==group]
        inventory[group]={'n_samples':len(subset),'labels':{t:dict(Counter(s['labels'][t] for s in subset if t in s['labels'])) for t in m['tasks']}}
        for task,t in m['tasks'].items():
            if set(inventory[group]['labels'][task])!=set(t['classes']): raise ValueError(f'{group}/{task}: both classes required')
    m['fingerprint']=digest(m)
    atomic_json(root/'manifest.json',m)
    atomic_json(root/'inventory.json',inventory)
    print(inventory,flush=True)
    if m['dataset']=='mimic-cxr':
        counts=[(inventory[g]['n_samples'],sum(sum(x.values()) for x in inventory[g]['labels'].values())) for g in ('validation','test')]
        if counts != [(711,1087),(1455,2282)]: print(f'WARNING: cohort differs from supplied CXR experiment: {counts}',flush=True)
    return m


def manifest(root):
    m=read_json(Path(root)/'manifest.json')
    fp=m.pop('fingerprint')
    if digest(m)!=fp: raise ValueError('Manifest changed')
    m['fingerprint']=fp
    return m


def applicable(pair,sample):
    app=pair.get('applicability')
    if not app: return True
    md=sample.get('metadata',{})
    view=(md.get('view') or '').upper()
    position=(md.get('position') or '').lower()
    return view in app['views'] and (app['position']=='any' or position==app['position'])
