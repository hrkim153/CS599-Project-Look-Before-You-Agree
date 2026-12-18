"""Model-free tests. All image identifiers, labels and scores here are synthetic."""
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
from evidence_seek.core import atomic_json, digest, read_json
from evidence_seek.datasets import applicable, prepare, manifest, CXR_LABELS, BRCA_TASK
from evidence_seek.encoding import score_slide
from evidence_seek.experiment3 import predict, calibrate, decide, metrics, run, teacher_reason


def task(dataset):
    classes=['IDC','ILC'] if dataset=='tcga-brca' else ['Absent','Present']
    return {'classes':classes,'bias_class':'IDC' if dataset=='tcga-brca' else 'Present','tie_class':classes[0],
            'prompts':[[classes[0]],[classes[1]]], 'pairs':[{'pair_id':'p1','prompts':dict(zip(classes,['feature A','feature B']))},
                         {'pair_id':'p2','prompts':dict(zip(classes,['feature C','feature D']))}]}


def record(classes, baseline, feedback=None, reasons=None, sid='slide'):
    feedback=feedback or baseline
    return [{'slide_id':sid,'base':baseline,'pairs':[feedback,feedback],
             'teacher_sums':reasons or [[0.8,0.8],[0.1,0.1]],'teacher_count':1,'n_patches':1}]


def score(label,classes):
    return [0.7,0.2] if label==classes[0] else [0.2,0.7]


class ScoringTests(unittest.TestCase):
    def test_independent_top_m(self):
        z=np.eye(2,dtype=np.float32); proto=z.copy(); pairs=np.stack([z,z[::-1]])
        r=score_slide(z,proto,pairs,['IDC','ILC'],1)
        self.assertEqual(r['base'],[1.0,1.0]); self.assertEqual(r['pairs'],[[1.0,1.0],[1.0,1.0]])
        self.assertEqual(r['teacher_sums'],[[1.0,1.0],[0.0,0.0]])
        np.testing.assert_allclose(teacher_reason([r],0),[1.0,0.0])

    def test_ties_and_patient_vote(self):
        t=task('tcga-brca'); rec=record(t['classes'],[0.2,0.2]); self.assertEqual(predict(rec,t,0),'IDC')
        rec+=record(t['classes'],[0.0,0.8]); self.assertEqual(predict(rec,t,0),'IDC')
        t=task('mimic-cxr'); self.assertEqual(predict(record(t['classes'],[0.2,0.2]),t,0),'Absent')

    def test_calibration_grid_and_exhaustive(self):
        t=task('tcga-brca'); c=t['classes']
        result=calibrate([('IDC',record(c,[0.00,0.10])),('ILC',record(c,[0.00,0.15]))],t,'tcga-brca')
        self.assertEqual(result['bias'],0.1); self.assertEqual(result['validation_ba'],1.0)
        t=task('mimic-cxr'); c=t['classes']
        result=calibrate([('Present',record(c,[0.10,0.00])),('Absent',record(c,[0.15,0.00]))],t,'mimic-cxr')
        self.assertGreater(result['bias'],0.10); self.assertEqual(result['validation_ba'],1.0)
        self.assertIsNone(calibrate([('Present',record(c,[0,1]))],t,'mimic-cxr')['bias'])

    def test_orchestrator_and_label_independence(self):
        t=task('tcga-brca'); c=t['classes']; s=record(c,[0.2,0.7],[0.7,0.2]); u=record(c,[0.7,0.2]); cal={'p1':{'bias':0.0},'p2':{'bias':None}}
        d=decide(0,0,t,{'labels':{'task':'IDC'}},s,u,cal,{'p1'},'individual')
        self.assertEqual(d['prediction'],'IDC'); self.assertEqual(d['pair_id'],'p1'); self.assertTrue(d['feedback_performed'])
        self.assertEqual(d,decide(0,0,t,{'labels':{'task':'ILC'}},s,u,cal,{'p1'},'individual'))
        self.assertEqual(decide(0,0,t,{},s,s,cal,{'p1'},'individual')['decision'],'agreement')
        self.assertEqual(decide(0,0,t,{},s,u,cal,set(),'individual')['prediction'],'ILC')
        self.assertEqual(decide(0,0,t,{},s,u,cal,{'p2'},'individual')['decision'],'uncalibratable_pair')
        # A reason may fail to persuade the receiving VLM even if the user predicts the opposite class.
        resistant=record(c,[0.2,0.7],[0.2,0.7]); self.assertEqual(decide(0,0,t,{},resistant,u,cal,{'p1'},'individual')['prediction'],'ILC')

    def test_view_filter(self):
        p={'applicability':{'views':['PA'],'position':'erect'}}
        self.assertTrue(applicable(p,{'metadata':{'view':'PA','position':'ERECT'}}))
        self.assertFalse(applicable(p,{'metadata':{'view':'AP','position':'ERECT'}}))
        self.assertFalse(applicable(p,{'metadata':{'view':'PA','position':'UNKNOWN'}}))


class PipelineTests(unittest.TestCase):
    def make_cache(self,root,m,model,teacher=False):
        folder=root/'scores'/model; req={'model':model,'manifest':m['fingerprint']}; sig=digest(req)
        atomic_json(folder/'request.json',req)
        atomic_json(folder/'text.json',{'request':sig,'tasks':{t:{p['pair_id']:{'semantic_scores':[[1,0],[0,1]],'semantic_accepted':True} for p in d['pairs']} for t,d in m['tasks'].items()}})
        for sample in m['samples']:
            rec={}
            for t,d in m['tasks'].items():
                classes=d['classes']; gt=sample['labels'][t]; correct=score(gt,classes)
                base=correct if teacher or sample['split']=='validation' else score(classes[1-classes.index(gt)],classes)
                rec[t]=record(classes,base,correct,sid=sample['slides'][0]['slide_id'])
            item={'request':sig,'key':sample['key'],'tasks':rec}
            atomic_json(folder/'samples'/(sample['key']+'.json'),{**item,'content_hash':digest(item)})

    def test_complete_cpu_evaluation_both_datasets(self):
        for dataset,student,teacher,ntask in [('tcga-brca','plip','keep',1),('mimic-cxr','biomedclip','medsiglip',5)]:
            with self.subTest(dataset=dataset), TemporaryDirectory() as tmp:
                root=Path(tmp); tasks={f'task{i}':task(dataset) for i in range(ntask)}; classes=next(iter(tasks.values()))['classes']
                samples=[]
                for split in ('validation','test'):
                    for c in classes:
                        key=split+c; samples.append({'key':key,'id':key,'split':split,'labels':{t:c for t in tasks},'slides':[{'slide_id':key}]})
                m={'dataset':dataset,'tasks':tasks,'samples':samples}; m['fingerprint']=digest(m); atomic_json(root/'manifest.json',m)
                self.make_cache(root,m,student); self.make_cache(root,m,teacher,True)
                result=run(SimpleNamespace(run_dir=root,vlm_model=student,user_model=teacher,validator_policy='original',min_ba=None,bias_mode='individual',output=root/'out'))
                self.assertEqual(result['baseline_ba_pct'],0.0); self.assertEqual(result['final_ba_pct'],100.0)
                self.assertEqual(result['correction_rate_pct'],100.0); self.assertIsNone(result['harm_rate_pct'])
                self.assertEqual(result['n_feedback'],2*ntask)
                self.assertEqual(read_json(root/'out/calibration.json')['fit_split'],'validation')
                self.assertTrue((root/'out/predictions.csv').is_file())

    def test_cxr_preparation_explicit_labels(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/'data'; data.mkdir(); labels=[]; md=[]; inv=[]
            for i,(split_,label) in enumerate([('valid','0'),('valid','1'),('test','0'),('test','1'),('test','-1')]):
                sid=str(1000+i); fn='s'+sid+'.jpg'; (data/split_).mkdir(exist_ok=True); (data/split_/fn).touch()
                inv.append({'filename':fn,'split':split_}); labels.append({'study_id':sid,**{c:label for c in CXR_LABELS.values()}})
                md.append({'study_id':sid,'subject_id':str(i),'dicom_id':f'dicom-{i}','ViewPosition':'PA','PatientOrientationCodeSequence_CodeMeaning':'ERECT'})
            def write(path,records):
                op=gzip.open if str(path).endswith('.gz') else open
                with op(path,'wt',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
            write(data/'mimic-cxr.csv',inv); write(root/'labels.csv.gz',labels); write(root/'meta.csv.gz',md)
            m=prepare(SimpleNamespace(dataset='mimic-cxr',run_dir=root/'run',data_dir=data,official_labels=root/'labels.csv.gz',metadata=root/'meta.csv.gz'))
            self.assertEqual(len(m['samples']),5); self.assertEqual(len(m['tasks']),5)
            self.assertEqual([s['labels'] for s in m['samples'] if s['id']=='s1004.jpg'],[{}])
            self.assertEqual(manifest(root/'run'),m)

    def test_brca_prepare_small_new_cohort(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); wsi=root/'wsi'; wsi.mkdir(); clinical=[]
            for i in range(4):
                pid=f'TCGA-ZZ-{i:04d}'; sid=pid+'-01Z-00-DX1.synthetic'; (wsi/(sid+'.svs')).touch()
                clinical.append({'Patient ID':pid,'Sample ID':pid+'-01','Cancer Type Detailed':'Breast Invasive Ductal Carcinoma' if i<2 else 'Breast Invasive Lobular Carcinoma','Sample Type':'Primary'})
            with (root/'clinical.tsv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(clinical[0]),delimiter='\t'); w.writeheader(); w.writerows(clinical)
            m=prepare(SimpleNamespace(dataset='tcga-brca',run_dir=root/'run',data_dir=wsi,cbioportal_tsv=root/'clinical.tsv',config=None,clinical_csv=None,reference_split=False,seed=2026,split_seed=2026,per_class=1))
            self.assertEqual(len(m['samples']),4); self.assertEqual(len(m['tasks'][BRCA_TASK]['prompts'][0]),30); self.assertEqual(len(m['tasks'][BRCA_TASK]['pairs']),32)
            self.assertTrue({s['id'] for s in m['samples'] if s['split']=='validation'}.isdisjoint({s['id'] for s in m['samples'] if s['split']=='test'}))


if __name__=='__main__': unittest.main()
