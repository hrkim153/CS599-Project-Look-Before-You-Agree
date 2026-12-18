"""Inspect labels and resolve slides without guessing patient identities."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
from .core import TARGETS, atomic_json, digest, normalize_label, write_csv

EXTENSIONS = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".vms", ".vmu", ".bif"}
REQUIRED = ["dataset_id", "slide_id", "patient_id", "cancer_type_detailed"]


def sample_patients(patients, per_class, seed):
    """Select patients without replacement, independent of row/model order."""
    import random
    if not isinstance(per_class, int) or per_class < 0:
        raise ValueError("subset_per_class must be a nonnegative integer")
    ordered = sorted(patients, key=lambda p: (p["dataset_id"], p["patient_id"]))
    if per_class == 0:
        return ordered
    selected = []
    for label in ("IDC", "ILC"):
        pool = [p for p in ordered if p["labels"]["cancer_type_detailed"] == label]
        if len(pool) < per_class:
            raise ValueError(f"Need {per_class} {label} patients; only {len(pool)} available")
        rng = random.Random(digest(["patient_subset_v1", seed, label]))
        selected.extend(rng.sample(pool, per_class))
    return sorted(selected, key=lambda p: (p["dataset_id"], p["patient_id"]))


def prepare(csv_path, wsi_dir, output, config):
    source = Path(csv_path).resolve()
    root = Path(wsi_dir).resolve()
    out = Path(output)
    if (out / "manifest.json").exists():
        raise ValueError("Output already contains a manifest; use a new directory to re-prepare")
    if not root.is_dir():
        raise ValueError(f"WSI directory does not exist: {root}")
    with source.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = set(REQUIRED) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        rows = list(reader)
    from .merge_clinical import LABELS
    for row in rows:
        raw = row["cancer_type_detailed"].strip()
        row["cancer_type_detailed"] = LABELS.get(raw, raw.upper())
        if row["cancer_type_detailed"] not in {"IDC", "ILC"}:
            raise ValueError("Only IDC/ILC are accepted; run merge_clinical first")
    by_name = defaultdict(set)
    by_lower = defaultdict(set)
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            by_name[path.name].add(str(path.resolve()))
            by_name[path.stem].add(str(path.resolve()))
            by_lower[path.name.casefold()].add(str(path.resolve()))
            by_lower[path.stem.casefold()].add(str(path.resolve()))
    groups = defaultdict(list)
    for row in rows:
        if not row["patient_id"].strip() or not row["slide_id"].strip():
            raise ValueError("Blank patient_id or slide_id")
        groups[(row["dataset_id"].strip(), row["patient_id"].strip())].append(row)
    patients, issues, raw_counts, normalized_counts = [], [], {}, {}
    for t in TARGETS:
        raw_counts[t] = dict(Counter(r[t] for r in rows))
        normalized_counts[t] = dict(Counter(normalize_label(r[t], config.get("label_aliases", {}).get(t),
                                               config.get("unknown_values")) for r in rows))
        normalized_counts[t] = {str(k): v for k, v in normalized_counts[t].items()}
    owners = {}
    for (dataset, pid), records in sorted(groups.items()):
        labels = {}
        for t in TARGETS:
            values = {normalize_label(r[t], config.get("label_aliases", {}).get(t),
                                      config.get("unknown_values")) for r in records} - {None}
            if len(values) > 1:
                raise ValueError(f"Conflicting patient labels: {dataset}/{pid}, {t}: {sorted(values)}")
            labels[t] = next(iter(values), None)
        slides = []
        for sid in sorted({r["slide_id"].strip() for r in records}):
            candidates = by_name.get(sid, set())
            if not candidates:
                candidates = by_name.get(Path(sid).stem, set())
            if not candidates:
                candidates = by_lower.get(sid.casefold(), set())
            if len(candidates) != 1:
                raise ValueError(f"Expected exactly one file for {sid}; found {sorted(candidates)}")
            path = next(iter(candidates))
            if path in owners and owners[path] != (dataset, pid):
                raise ValueError(f"One slide assigned to multiple patients: {path}")
            owners[path] = (dataset, pid)
            stat = Path(path).stat()
            entry = {"slide_id": sid, "path": path, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            if path not in {s["path"] for s in slides}:
                slides.append(entry)
        patients.append({"key": digest([dataset, pid])[:24], "dataset_id": dataset,
                         "patient_id": pid, "labels": labels, "slides": slides})
        for t, value in labels.items():
            if value is None:
                issues.append({"dataset_id": dataset, "patient_id": pid, "target": t,
                               "reason": "unknown_or_missing_label"})
    available_counts = dict(Counter(p["labels"]["cancer_type_detailed"] for p in patients))
    subset_seed = config.get("subset_seed", config.get("seed", 2026))
    patients = sample_patients(patients, config.get("subset_per_class", 0), subset_seed)
    subset = {"algorithm": "patient_subset_v1", "seed": subset_seed,
              "per_class": config.get("subset_per_class", 0), "available_counts": available_counts,
              "patient_keys": [p["key"] for p in patients]}
    subset["cohort_hash"] = digest(subset["patient_keys"])
    atomic_json(out / "subset.json", subset)
    write_csv(out / "subset_patients.csv", [
        {"dataset_id": p["dataset_id"], "patient_id": p["patient_id"],
         "label": p["labels"]["cancer_type_detailed"], "n_slides": len(p["slides"])}
        for p in patients])
    classes = {t: sorted({p["labels"][t] for p in patients if p["labels"][t] is not None}) for t in TARGETS}
    for t, vocabulary in classes.items():
        if len(vocabulary) < 2:
            raise ValueError(f"{t} has fewer than two known classes: {vocabulary}")
    manifest = {"version": 1, "source_csv": str(source), "csv_sha256": digest(source.read_text()),
                "subset": subset, "wsi_dir": str(root), "classes": classes, "patients": patients, "config": config}
    manifest["fingerprint"] = digest(manifest)
    atomic_json(out / "manifest.json", manifest)
    atomic_json(out / "label_inventory.json", {"raw_row_counts": raw_counts,
                "normalized_row_counts": normalized_counts, "classes": classes,
                "patient_counts": {t: dict(Counter(p["labels"][t] for p in patients
                                                   if p["labels"][t] is not None)) for t in TARGETS}})
    write_csv(out / "excluded_labels.csv", issues, ["dataset_id", "patient_id", "target", "reason"])
    return manifest
