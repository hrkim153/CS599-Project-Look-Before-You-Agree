from .core import seeded
TARGET="cancer_type_detailed"
CLASSES=("IDC","ILC")

def split_patients(pool_patients, per_class, seed):
    """Patient-level, class-balanced and reproducible; no overlap even across slides."""
    if per_class < 1:
        raise ValueError("--per-class must be positive")
    if len({p["key"] for p in pool_patients}) != len(pool_patients):
        raise ValueError("Duplicate patient keys")
    groups = {"validation": [], "test": []}
    for label in CLASSES:
        eligible = sorted((p for p in pool_patients if p["labels"].get(TARGET) == label),
                          key=lambda p: (p["dataset_id"], p["patient_id"], p["key"]))
        if len(eligible) != 2 * per_class:
            raise ValueError(f"Need exactly {2 * per_class} {label} patients; found {len(eligible)}")
        draw = seeded(seed, "shared_fresh_vlm_split_v1", label).sample(eligible, 2 * per_class)
        groups["validation"].extend(draw[:per_class])
        groups["test"].extend(draw[per_class:])
    for name in groups:
        groups[name].sort(key=lambda p: (p["dataset_id"], p["patient_id"], p["key"]))
    v, t = ({p["key"] for p in groups[g]} for g in ("validation", "test"))
    if v & t or len(v) != 2*per_class or len(t) != 2*per_class:
        raise ValueError("Split contains overlapping or duplicate patient keys")
    vslides, tslides = (
        {(p["dataset_id"], s["path"]) for p in groups[g] for s in p["slides"]}
        for g in ("validation", "test")
    )
    if vslides & tslides:
        raise ValueError("Slide overlap across validation and test")
    return groups


