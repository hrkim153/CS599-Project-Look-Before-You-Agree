"""Deterministic sampling, contrastive prompts, and auditable persistence."""
import csv
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

TARGETS = {"cancer_type_detailed": "breast carcinoma histological subtype"}
CLASS_DESCRIPTIONS = {"IDC": "invasive ductal carcinoma", "ILC": "invasive lobular carcinoma"}
UNKNOWN = {"", "unknown", "indeterminate", "[indeterminate]", "not available", "not reported", "not evaluated", "not assessed",
           "not performed", "not applicable", "n/a", "na", "nan", "null", "none",
           "[not available]", "[not evaluated]", "[unknown]", "[not applicable]", "--"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def seeded(seed, *keys):
    import random
    return random.Random(int(digest([seed, *keys])[:16], 16))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or sorted({k for row in rows for k in row})
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    os.replace(tmp, path)


def normalize_label(value, aliases=None, unknown=None):
    s = " ".join(str(value).strip().split())
    key = s.casefold()
    if key in UNKNOWN | {str(v).casefold() for v in (unknown or [])}:
        return None
    aliases = {k.casefold(): v for k, v in (aliases or {}).items()}
    if key in aliases:
        return normalize_label(aliases[key])
    return key.upper() if key in {"idc", "ilc"} else key.capitalize()


def vote(labels, classes):
    counts = Counter(labels)
    if not counts or set(counts) - set(classes):
        raise ValueError("No valid votes, or a vote is outside the class vocabulary")
    # A fixed class order breaks ties; no labels, user answers, or confidence enter voting.
    winner = min(classes, key=lambda c: (-counts[c], classes.index(c)))
    return winner, {c: counts[c] for c in classes}


# Neutral wording variants; no subtype-specific morphology is introduced.
DEFAULT_CLIP_TEMPLATE = [
    "a photomicrograph of {class_description}.",
    "a histopathological image of {class_description}.",
    "an H&E stained image of {class_description}.",
    "Microscopic breast tissue demonstrating {class_description}.",
    "A breast histology field depicting {class_description}.",
    "This tissue section contains {class_description}.",
    "Hematoxylin and eosin microscopy demonstrating {class_description}.",
    "The diagnosis in this breast tissue image is {class_description}.",
    "A microscopic view of breast tissue with {class_description}.",
    "Histological examination of breast tissue reveals {class_description}.",
]
# Three wording variants per class; no mixed tumors, grades, or extra subtypes.
DEFAULT_CLIP_CLASS_NAMES = {
    "IDC": ["invasive ductal carcinoma", "invasive ductal carcinoma of the breast",
            "breast invasive ductal carcinoma"],
    "ILC": ["invasive lobular carcinoma", "invasive lobular carcinoma of the breast",
            "breast invasive lobular carcinoma"],
}
def prompt_template(cfg, target):
    prompts = (cfg or {}).get("prompts", {})
    key = "clip_template"
    return prompts.get("targets", {}).get(target, {}).get(key, prompts.get(key, DEFAULT_CLIP_TEMPLATE))


def clip_prompt_groups(target, classes, cfg=None):
    """Return one prompt list per class, allowing unequal synonym counts."""
    templates = prompt_template(cfg, target)
    templates = templates if isinstance(templates, list) else [templates]
    names = (cfg or {}).get("clip_class_names", DEFAULT_CLIP_CLASS_NAMES)
    groups = []
    for c in classes:
        variants = names.get(c, [CLASS_DESCRIPTIONS.get(c, c)])
        texts = [template.format(target=target, task=TARGETS[target], biomarker=TARGETS[target],
                 class_label=c, class_description=name, classes_json=json.dumps(classes))
                 for name in variants for template in templates]
        # Label-only templates do not multiply identical sentences by synonym count.
        groups.append(list(dict.fromkeys(texts)))
    return groups


def clip_prompts(target, classes, cfg=None):
    return [text for group in clip_prompt_groups(target, classes, cfg) for text in group]


