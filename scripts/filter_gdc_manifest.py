"""Select only the reference TCGA diagnostic SVSs from a GDC TSV download manifest."""
import argparse,csv,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True); p.add_argument('--output',required=True)
    p.add_argument('--reference',default=str(Path(__file__).resolve().parents[1]/'configs/brca_reference_split.json'))
    args=p.parse_args()
    ref=json.loads(Path(args.reference).read_text())
    wanted={sid.casefold() for pts in ref['groups'].values() for patient in pts for sid in patient['slide_ids']}
    with open(args.manifest,newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f,delimiter='\t'); fields=reader.fieldnames; selected=[r for r in reader if Path(r['filename']).stem.casefold() in wanted]
    found={Path(r['filename']).stem.casefold() for r in selected}
    if found!=wanted or len(selected)!=len(wanted):
        raise ValueError(f'Expected {len(wanted)} unique SVSs; found {len(found)}. Missing: {sorted(wanted-found)}')
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t'); w.writeheader(); w.writerows(selected)
    print(f'{len(selected)} files selected')

if __name__=='__main__': main()
