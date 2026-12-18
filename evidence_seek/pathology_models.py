"""Model-specific inference adapters. External repositories stay in separate environments."""
import json
import os
import tempfile
from pathlib import Path
import numpy as np
from .core import digest, clip_prompts, clip_prompt_groups

MODEL_DEFAULTS = {
    "plip": {"kind": "clip", "patch_size": 224, "checkpoint": "vinid/plip", "roi_provider": True},
    "conch": {"kind": "clip", "patch_size": 448, "checkpoint": "hf_hub:MahmoodLab/conch", "roi_provider": True},
    "keep": {"kind": "clip", "patch_size": 224, "checkpoint": "Astaxanthin/KEEP", "roi_provider": True},

}


def normalized_prompt_means(unit_embeddings, counts):
    """Average unit prompt vectors within each class and normalize again."""
    vectors = np.asarray(unit_embeddings, dtype=np.float32)
    if vectors.ndim != 2 or not counts or any(n < 1 for n in counts) or sum(counts) != len(vectors):
        raise ValueError("Invalid prompt embedding groups")
    means, start = [], 0
    for count in counts:
        mean = vectors[start:start + count].mean(axis=0)
        norm = np.linalg.norm(mean)
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError("Nonfinite or zero-norm class prompt mean")
        means.append(mean / norm)
        start += count
    return np.stack(means)


def settings(cfg, name):
    if name not in MODEL_DEFAULTS:
        raise ValueError(f"Unsupported model: {name}")
    result = {**MODEL_DEFAULTS[name], **cfg.get("models", {}).get(name, {})}
    # Coordinates are not inferred from a free-form answer. Only audited adapters qualify.
    result["roi_provider"] = MODEL_DEFAULTS[name]["roi_provider"]
    return result


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    os.close(fd)
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def top_k_pool(scores, classes, k):
    """Average each class's highest k cosine scores within one slide or ROI."""
    scores = np.asarray(scores)
    if type(k) is not int or k < 1:
        raise ValueError("clip_top_k must be a positive integer")
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] != len(classes) or not classes:
        raise ValueError("Expected a nonempty patch-by-class score matrix")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite image/text similarities")
    effective_k = min(k, scores.shape[0])
    # Each class selects its own patches; average raw cosine scores, not probabilities.
    top_scores = np.partition(scores, scores.shape[0] - effective_k, axis=0)[-effective_k:]
    pooled = top_scores.mean(axis=0, dtype=np.float64)
    winner = classes[int(np.argmax(pooled))]
    return winner, dict(zip(classes, map(float, pooled))), effective_k


class Backend:
    def __init__(self, name, cfg, cache):
        import torch
        self.torch, self.name, self.cfg = torch, name, cfg
        self.spec = settings(cfg, name)
        self.cache = Path(cache)
        self.device = cfg.get("device", "cuda:0")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; check GPU allocation and the PyTorch build")
        self.dtype = getattr(torch, self.spec.get("dtype", cfg.get("dtype", "float16")))
        if self.device == "cpu":
            self.dtype = torch.float32
        self.batch_size = cfg.get("batch_size", 32)
        torch.manual_seed(cfg.get("seed", 2026))
        np.random.seed(cfg.get("seed", 2026))
        torch.set_grad_enabled(False)

    def region_key(self, slide, box):
        return digest([slide.entry, box, self.name, self.spec, slide.cfg])

    def batches(self, slide, box):
        metadata, images = [], []
        for meta, image in slide.tiles(box, self.spec["patch_size"]):
            metadata.append(meta)
            images.append(image)
            if len(images) == self.batch_size:
                yield metadata, images
                metadata, images = [], []
        if images:
            yield metadata, images

class ClipBackend(Backend):
    def __init__(self, name, cfg, cache):
        super().__init__(name, cfg, cache)
        torch = self.torch
        checkpoint = self.spec["checkpoint"]
        self.text_cache = {}
        if name == "conch":
            from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize
            self.model, self.transform = create_model_from_pretrained("conch_ViT-B-16", checkpoint)
            self.tokenizer, self.tokenize = get_tokenizer(), tokenize
        elif name == "plip":
            from transformers import CLIPModel, CLIPProcessor
            self.model = CLIPModel.from_pretrained(checkpoint)
            self.processor = CLIPProcessor.from_pretrained(checkpoint)
        else:
            from transformers import AutoModel, AutoTokenizer
            from torchvision import transforms as T
            self.model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True)
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
            self.transform = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(224), T.ToTensor(), T.Normalize((.485, .456, .406), (.229, .224, .225))])
        self.model = self.model.to(self.device).eval()
        self.model.requires_grad_(False)

    def encode_images(self, images, slide_features=False):
        torch = self.torch
        with torch.inference_mode():
            if self.name == "plip":
                inputs = self.processor(images=images, return_tensors="pt").to(self.device)
                z = self.model.get_image_features(**inputs)
            else:
                inputs = torch.stack([self.transform(im) for im in images]).to(self.device)
                if self.name == "conch":
                    z = self.model.encode_image(inputs, proj_contrast=not slide_features,
                                                normalize=not slide_features)
                else:
                    z = self.model.encode_image(inputs)
            if not slide_features:
                z = torch.nn.functional.normalize(z.float(), dim=-1)
        return z.detach().float().cpu().numpy()

    def features(self, slide, box, slide_features=False):
        key = digest([self.region_key(slide, box), slide_features])
        path = self.cache / "features" / (key + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                return data["features"], json.loads(str(data["metadata"].item()))
        features, metadata = [], []
        for metas, images in self.batches(slide, box):
            features.append(self.encode_images(images, slide_features))
            metadata.extend(metas)
        if not features:
            raise ValueError("No tissue patches survived the Otsu filter")
        z = np.concatenate(features)
        save_npz(path, features=z, metadata=np.array(json.dumps(metadata)))
        return z, metadata

    def texts(self, target, classes):
        torch = self.torch
        key = (target, tuple(classes))
        if key in self.text_cache:
            return self.text_cache[key]
        prompts = clip_prompts(target, classes, self.cfg)
        with torch.inference_mode():
            if self.name == "plip":
                inputs = self.processor(text=prompts, padding=True, truncation=True, return_tensors="pt").to(self.device)
                z = self.model.get_text_features(**inputs)
            elif self.name == "conch":
                inputs = self.tokenize(self.tokenizer, prompts).to(self.device)
                z = self.model.encode_text(inputs)
            else:
                inputs = self.tokenizer(prompts, max_length=256, padding="max_length", truncation=True,
                                        return_tensors="pt").to(self.device)
                z = self.model.encode_text(inputs)
            z = torch.nn.functional.normalize(z.float(), dim=-1).cpu().numpy()
        groups = clip_prompt_groups(target, classes, self.cfg)
        z = normalized_prompt_means(z, [len(group) for group in groups])
        self.text_cache[key] = z
        return z

