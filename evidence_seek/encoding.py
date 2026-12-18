"""Frozen model inference. Shared scores and evidence cache for both datasets."""
from __future__ import annotations
import importlib.metadata as im
from pathlib import Path
import numpy as np
from .core import atomic_json,digest,read_json
from .datasets import MODELS,manifest,check_entry
from .pathology_models import top_k_pool,normalized_prompt_means


def freeze(path,value):
    if path.exists():
        if read_json(path)!=value: raise ValueError(f'Existing cache has different inputs: {path}. Use a fresh run.')
    else: atomic_json(path,value)


def unit(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4):
        raise ValueError('Expected finite unit embeddings')
    return x


def score_slide(z, prototypes, pairs, classes, k, baseline_scores=None):
    """Original top-m classification and original teacher-label evidence selection."""
    scores=z@prototypes.T if baseline_scores is None else baseline_scores
    _,base,_=top_k_pool(scores,classes,k)
    pair_scores=np.stack([z @ pair.T for pair in pairs],axis=1)
    pair_pooled=[]
    for j in range(len(pairs)):
        _,pooled,_=top_k_pool(pair_scores[:,j,:],classes,k)
        pair_pooled.append([pooled[c] for c in classes])
    # Per-class top-m baseline patches. The teacher ranks reasons in its own space.
    top=[np.argsort(-scores[:,j],kind='stable')[:k] for j in range(2)]
    teacher_sums=np.stack([(z[idx] @ pairs[:,j,:].T).sum(axis=0,dtype=np.float64) for j,idx in enumerate(top)],axis=1)
    return {'base':[base[c] for c in classes], 'pairs':pair_pooled,
            'teacher_sums':teacher_sums.tolist(),'teacher_count':len(top[0]),'n_patches':len(z)}


def encode(args):
    root=Path(args.run_dir).resolve(); m=manifest(root)
    name=args.model
    if name not in MODELS[m['dataset']]: raise ValueError(f'{name} is incompatible with {m["dataset"]}')
    folder=root/'scores'/name; folder.mkdir(parents=True,exist_ok=True)
    import torch
    from huggingface_hub import HfApi, snapshot_download
    if args.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('Allocate a GPU or use --device cpu')
    if m['dataset']=='tcga-brca':
        from .pathology_models import ClipBackend
        from .text import encode_texts
        from .wsi import Slide
        import copy
        cfg=copy.deepcopy(m['config']); cfg.update(device=args.device,batch_size=args.batch_size)
        checkpoint=cfg['models'][name]['checkpoint']
        # Resolve a Hub snapshot once, or load an explicit local checkpoint.
        local=Path(args.checkpoint).resolve() if args.checkpoint else None
        if local:
            if not local.exists(): raise ValueError(f'Missing local checkpoint {local}')
            cfg['models'][name]['checkpoint']=str(local)
            checkpoint_info={'local':str(local),'revision':args.revision}
        else:
            repo=checkpoint.removeprefix('hf_hub:')
            request_path=folder/'request.json'
            old=read_json(request_path)['checkpoint'] if request_path.exists() else {}
            revision=(HfApi().model_info(repo,revision=args.revision).sha if args.revision else
                      old.get('revision') or HfApi().model_info(repo).sha)
            if name=='conch':
                from huggingface_hub import hf_hub_download
                cfg['models'][name]['checkpoint']=hf_hub_download(repo,'pytorch_model.bin',revision=revision)
            else:
                cfg['models'][name]['checkpoint']=snapshot_download(repo,revision=revision)
            checkpoint_info={'repo':repo,'revision':revision}
        init=lambda:ClipBackend(name,cfg,folder/'feature_cache')
        text_fn=lambda model,text:encode_texts(model,text)
        def image_fn(model,e):
            with Slide(e,cfg) as slide: return model.features(slide,slide.bounds)[0]
    else:
        from .cxr_models import ContrastiveBackend
        from PIL import Image
        if args.checkpoint or args.revision: raise ValueError('CXR revisions are pinned in configs/cxr_checkpoints.json; prepare a new run to change them')
        checkpoint_info=m['checkpoint_config'][name]
        init=lambda:ContrastiveBackend(name,[g for task in m['tasks'].values() for g in task['prompts']],args.device,
                        checkpoint_info['revision'],checkpoint_info.get('text_revision'),normalize_each=True)
        text_fn=lambda model,text:model.encode_texts(text).numpy()
        def image_fn(model,e):
            with Image.open(e['path']) as image: return model.encode_image(image.convert('RGB')).detach().cpu().numpy()
    packages={}
    for package in ('torch','torchvision','transformers','timm','open_clip_torch','huggingface-hub','numpy','Pillow','openslide-python','conch'):
        try: packages[package]=im.version(package)
        except im.PackageNotFoundError: pass
    req={'manifest':m['fingerprint'],'model':name,'checkpoint':checkpoint_info,'device':args.device,
         'batch_size':args.batch_size,'packages':packages,'code_sha256':digest({p.name:p.read_text() for p in sorted(Path(__file__).parent.glob('*.py'))}),'scoring':'normalized_prototypes_top_m_v1'}
    freeze(folder/'request.json',req)
    signature=digest(req)
    # One worker per model; resumable records, never silently drop failed samples.
    records=folder/'samples'; records.mkdir(exist_ok=True)
    pending=[]
    for sample in m['samples']:
        for e in sample['slides']: check_entry(e)
        path=records/(sample['key']+'.json')
        if path.exists():
            old=read_json(path)
            content_hash=old.pop('content_hash',None)
            if old['request']!=signature or old['key']!=sample['key'] or content_hash!=digest(old): raise ValueError(f'Stale or corrupt cache: {path}')
        else: pending.append(sample)
    if not pending and (folder/'text.json').exists():
        print(f'{name}: complete cache reused'); return
    model=init(); texts={}; validators={}
    if m['dataset']=='mimic-cxr' and model.info!=checkpoint_info:
        raise ValueError('Loaded CXR checkpoint differs from the pinned configuration')
    for t,task in m['tasks'].items():
        groups=task['prompts']; classes=task['classes']; bank=task['pairs']
        group_vectors=[unit(text_fn(model,g)) for g in groups]
        z=np.concatenate(group_vectors)
        counts=[len(g) for g in groups]
        # Preserve the original normalized class prototype, rather than the unnormalized equation in the report.
        prototypes=model.texts(t,classes) if m['dataset']=='tcga-brca' else normalized_prompt_means(z,counts)
        raw_means=np.stack([v.mean(axis=0) for v in np.split(z,np.cumsum(counts)[:-1])])
        emb=unit(text_fn(model,[p['prompts'][c] for p in bank for c in classes])).reshape(len(bank),2,-1)
        if m['dataset']=='mimic-cxr':
            semantic=np.stack([(emb@g.T).mean(axis=-1) for g in group_vectors],axis=-1)
        else:
            semantic=emb@raw_means.T
        validators[t]={p['pair_id']:{'semantic_scores':s.tolist(),'semantic_accepted':bool(s[0,0]>s[0,1] and s[1,1]>s[1,0])} for p,s in zip(bank,semantic)}
        texts[t]=(prototypes,emb)
    freeze(folder/'text.json',{'request':signature,'tasks':validators})
    for i,s in enumerate(pending,1):
        per_task={t:[] for t in m['tasks']}
        for e in s['slides']:
            z=unit(image_fn(model,e))
            cxr_scores=None
            if m['dataset']=='mimic-cxr':
                with torch.inference_mode():
                    cxr_scores=(torch.from_numpy(z).to(args.device) @ model.text.T).cpu().numpy()
            for j,(t,task) in enumerate(m['tasks'].items()):
                prototypes,emb=texts[t]
                baseline=None if cxr_scores is None else cxr_scores[:,2*j:2*j+2]
                per_task[t].append({'slide_id':e['slide_id'],**score_slide(z,prototypes,emb,task['classes'],m['config']['clip_top_k'],baseline)})
        record={'request':signature,'key':s['key'],'tasks':per_task}
        atomic_json(records/(s['key']+'.json'),{**record,'content_hash':digest(record)})
        print(f'{name}: {i}/{len(pending)} pending samples ({s["split"]})',flush=True)
