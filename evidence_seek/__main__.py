"""Experiment 3 command line: prepare -> encode each model -> run."""
import argparse
from .datasets import MODELS,prepare


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare',help='Freeze validation/test data and prompt banks; no GPU')
    p.add_argument('--dataset',choices=list(MODELS),required=True)
    p.add_argument('--data-dir',required=True); p.add_argument('--run-dir',required=True)
    p.add_argument('--reference-split',action='store_true',help='Use reconstructed paper TCGA identifiers'); p.add_argument('--clinical-csv'); p.add_argument('--cbioportal-tsv'); p.add_argument('--config')
    p.add_argument('--official-labels'); p.add_argument('--metadata')
    p.add_argument('--seed',type=int,default=2026); p.add_argument('--split-seed',type=int,default=2026)
    p.add_argument('--per-class',type=int,default=50)
    p=sub.add_parser('encode',help='Compute cached baseline/feedback/evidence scores for one frozen model')
    p.add_argument('--run-dir',required=True); p.add_argument('--model',choices=sum(MODELS.values(),()),required=True)
    p.add_argument('--device',default='cuda:0'); p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--checkpoint',help='Local pathology model checkpoint or snapshot'); p.add_argument('--revision',help='Pathology Hub commit')
    p=sub.add_parser('run',help='Validation calibration and Experiment 3 feedback evaluation on CPU')
    p.add_argument('--run-dir',required=True); p.add_argument('--output')
    p.add_argument('--vlm-model','--student',dest='vlm_model',choices=sum(MODELS.values(),()),required=True)
    p.add_argument('--user-model','--teacher',dest='user_model',choices=sum(MODELS.values(),()),required=True)
    p.add_argument('--validator-policy',choices=['original','performance','semantic','off'],default='performance')
    p.add_argument('--min-ba',type=float); p.add_argument('--bias-mode',choices=['individual','shared'],default='individual')
    args=parser.parse_args()
    if args.command=='prepare': prepare(args)
    elif args.command=='encode':
        if args.batch_size<1: parser.error('--batch-size must be positive')
        from .encoding import encode
        encode(args)
    else:
        from .experiment3 import run
        run(args)

if __name__=='__main__': main()
