"""Join primary-tumor histology to WSI rows using explicit TCGA patient IDs."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
from .core import atomic_json, digest, write_csv

LABELS = {'Breast Invasive Ductal Carcinoma': 'IDC',
          'Breast Invasive Lobular Carcinoma': 'ILC'}
PATIENT = re.compile(r'^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}$')
SLIDE = re.compile(r'^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(\d{2})')


def merge(clinical_csv, cbioportal_tsv, output):
    clinical_csv, cbioportal_tsv, output = map(lambda p: Path(p).resolve(),
                                             (clinical_csv, cbioportal_tsv, output))
    if output in (clinical_csv, cbioportal_tsv):
        raise ValueError('Merged output must not overwrite either input')
    with clinical_csv.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if not {'dataset_id', 'patient_id', 'slide_id'} <= set(fields):
            raise ValueError('Clinical CSV requires dataset_id, patient_id, slide_id')
        rows = list(reader)
    with cbioportal_tsv.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f, delimiter='\t')
        required = {'Patient ID', 'Sample ID', 'Cancer Type Detailed', 'Sample Type'}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f'cBioPortal TSV requires {sorted(required)}')
        source = list(reader)
    groups = defaultdict(list)
    for row in source:
        if row['Sample Type'].strip().casefold() != 'primary':
            continue
        pid = row['Patient ID'].strip().upper()
        sample = row['Sample ID'].strip().upper()
        if not PATIENT.fullmatch(pid) or sample != pid + '-01':
            raise ValueError(f'Inconsistent primary sample identity: {pid}/{sample}')
        groups[pid].append(row)
    labels, conflicts = {}, set()
    for pid, records in groups.items():
        values = {r['Cancer Type Detailed'].strip() for r in records}
        if len(values) != 1:
            conflicts.add(pid)
        else:
            labels[pid] = next(iter(values))
    included, excluded, seen = [], [], set()
    additions = ['cancer_type_detailed', 'histology_label', 'histology_sample_id']
    out_fields = fields + [x for x in additions if x not in fields]
    for row in rows:
        pid = row['patient_id'].strip().upper()
        sid = row['slide_id'].strip()
        match = SLIDE.match(Path(sid).name.upper())
        reason = None
        if not PATIENT.fullmatch(pid):
            reason = 'invalid_patient_id'
        elif not match:
            reason = 'unrecognized_slide_barcode'
        elif match[1] != pid:
            reason = 'slide_patient_mismatch'
        elif match[2] != '01':
            reason = 'not_primary_tumor_slide'
        elif pid in conflicts:
            reason = 'conflicting_primary_histology'
        elif pid not in labels:
            reason = 'no_primary_patient_match'
        elif labels[pid] not in LABELS:
            reason = 'not_idc_or_ilc'
        key = (row['dataset_id'].strip(), pid, sid)
        if not reason and key in seen:
            reason = 'duplicate_slide_row'
        if reason:
            excluded.append({**row, 'exclusion_reason': reason})
            continue
        seen.add(key)
        included.append({**row, 'patient_id': pid, 'cancer_type_detailed': labels[pid],
                         'histology_label': LABELS[labels[pid]], 'histology_sample_id': pid + '-01'})
    patients = {r['patient_id']: r['histology_label'] for r in included}
    summary = {'clinical_csv': str(clinical_csv), 'cbioportal_tsv': str(cbioportal_tsv),
               'clinical_sha256': digest(clinical_csv.read_text()),
               'cbioportal_sha256': digest(cbioportal_tsv.read_text()),
               'join_key': 'patient_id', 'sample_policy': 'primary tumor only (TCGA sample type 01)',
               'input_rows': len(rows), 'included_rows': len(included), 'excluded_rows': len(excluded),
               'included_patients': len(patients), 'patient_class_counts': dict(Counter(patients.values())),
               'row_class_counts': dict(Counter(r['histology_label'] for r in included)),
               'source_primary_class_counts': dict(Counter(labels.values())),
               'conflicting_primary_patients': sorted(conflicts),
               'exclusion_counts': dict(Counter(r['exclusion_reason'] for r in excluded))}
    write_csv(output, included, out_fields)
    write_csv(output.with_suffix('.excluded.csv'), excluded, fields + ['exclusion_reason'])
    atomic_json(output.with_suffix('.summary.json'), summary)
    if set(patients.values()) != {'IDC', 'ILC'}:
        raise ValueError('The matched cohort must contain both IDC and ILC; inspect merge summary')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clinical-csv', required=True)
    parser.add_argument('--cbioportal-tsv', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    import json
    print(json.dumps(merge(args.clinical_csv, args.cbioportal_tsv, args.output), indent=2))


if __name__ == '__main__':
    main()
