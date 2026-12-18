"""Contrastive CXR adapters from the companion implementation."""
import json
from pathlib import Path

CONTRASTIVE_REPOS = {
    "medsiglip": "google/medsiglip-448",
    "biomedclip": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
}


class ContrastiveBackend:
    def __init__(self, name, prompts, device, revision=None, text_revision=None, normalize_each=False):
        import torch
        from huggingface_hub import HfApi, snapshot_download
        self.torch, self.device, self.name = torch, device, name
        # Single prompts remain singleton groups for backward compatibility.
        groups = [[p] if isinstance(p, str) else p for p in prompts]
        if not groups or any(not g or any(not isinstance(p, str) or not p.strip() for p in g) for g in groups):
            raise ValueError("Expected nonempty text prompt groups")
        prompts = [p for group in groups for p in group]
        repo = CONTRASTIVE_REPOS[name]
        revision = revision or HfApi().model_info(repo).sha
        self.info = {"repo": repo, "revision": revision, "dtype": "float32"}
        if name == "medsiglip":
            from transformers import AutoModel, AutoProcessor
            self.processor = AutoProcessor.from_pretrained(repo, revision=revision)
            self.model = AutoModel.from_pretrained(repo, revision=revision).float().to(device).eval()
            inputs = self.processor(text=prompts, padding="max_length", truncation=True,
                                    max_length=64, return_tensors="pt").to(device)
            with torch.inference_mode():
                text = self.model.get_text_features(**inputs)
        else:
            import open_clip
            from open_clip.factory import _MODEL_CONFIGS
            local = Path(snapshot_download(repo, revision=revision,
                allow_patterns=["open_clip_config.json", "open_clip_pytorch_model.bin"]))
            config = json.loads((local / "open_clip_config.json").read_text())
            # Pin the auxiliary BERT config/tokenizer too; all learned weights
            # come from the BiomedCLIP checkpoint, not a second BERT checkpoint.
            text_repo = config["model_cfg"]["text_cfg"]["hf_model_name"]
            text_revision = text_revision or HfApi().model_info(text_repo).sha
            text_dir = snapshot_download(text_repo, revision=text_revision,
                allow_patterns=["config.json", "tokenizer*", "vocab.txt", "special_tokens_map.json"])
            self.info.update(text_repo=text_repo, text_revision=text_revision)
            config["model_cfg"]["text_cfg"].update(hf_model_name=text_dir, hf_tokenizer_name=text_dir)
            # Official local-loading pattern; registry is process-local.
            _MODEL_CONFIGS["cxr_biomedclip"] = config["model_cfg"]
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                "cxr_biomedclip", pretrained=str(local / "open_clip_pytorch_model.bin"),
                pretrained_hf=False, device=device, precision="fp32",
                **{f"image_{k}": v for k, v in config["preprocess_cfg"].items()})
            self.model.eval()
            self.tokenizer = open_clip.get_tokenizer("cxr_biomedclip")
            tokens = self.tokenizer(prompts).to(device)
            with torch.inference_mode():
                text = self.model.encode_text(tokens)
        self.model.requires_grad_(False)
        # Explicit convention: average raw encoder features, then L2-normalize
        # each class prototype. A4 does not specify pre-average normalization.
        features = text.float()
        # Optional controlled variant: give each phrase unit norm before averaging.
        if normalize_each:
            if not torch.isfinite(features).all() or (features.norm(dim=-1) == 0).any():
                raise ValueError("Invalid text embedding")
            features = torch.nn.functional.normalize(features, dim=-1)
        chunks = features.split([len(g) for g in groups])
        prototypes = torch.stack([chunk.mean(dim=0) for chunk in chunks])
        if not torch.isfinite(prototypes).all() or (prototypes.norm(dim=-1) == 0).any():
            raise ValueError("Invalid class prototype")
        self.text = torch.nn.functional.normalize(prototypes, dim=-1)

    def encode_texts(self, prompts, batch_size=32):
        """Individual unit embeddings for Experiment 2; never class prototypes."""
        torch = self.torch
        if not prompts or batch_size < 1 or any(not isinstance(p, str) or not p.strip() for p in prompts):
            raise ValueError("Expected nonempty text prompts and positive batch size")
        batches = []
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start:start + batch_size]
                if self.name == "medsiglip":
                    inputs = self.processor(text=batch, padding="max_length", truncation=True,
                                            max_length=64, return_tensors="pt").to(self.device)
                    features = self.model.get_text_features(**inputs)
                else:
                    features = self.model.encode_text(self.tokenizer(batch).to(self.device))
                features = features.float()
                if not torch.isfinite(features).all() or (features.norm(dim=-1) == 0).any():
                    raise ValueError("Invalid individual text embedding")
                batches.append(torch.nn.functional.normalize(features, dim=-1).cpu())
        return torch.cat(batches)

    def encode_image(self, image):
        """Unit image embedding using exactly the existing baseline preprocessing."""
        torch = self.torch
        with torch.inference_mode():
            if self.name == "medsiglip":
                inputs = self.processor(images=image, return_tensors="pt").to(self.device)
                features = self.model.get_image_features(**inputs)
            else:
                features = self.model.encode_image(self.preprocess(image).unsqueeze(0).to(self.device))
            features = torch.nn.functional.normalize(features.float(), dim=-1)
            if not torch.isfinite(features).all() or (features.norm(dim=-1) == 0).any():
                raise ValueError("Invalid image embedding")
            return features

    def scores(self, image):
        # Preserve Experiment 1 scoring and class prototype conventions.
        return (self.encode_image(image) @ self.text.T)[0].cpu().tolist()
