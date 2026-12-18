import numpy as np

def encode_texts(backend, prompts):
    """Same model/tokenization as ClipBackend.texts, without class aggregation."""
    torch = backend.torch
    out = []
    with torch.inference_mode():
        for start in range(0, len(prompts), 16):
            batch = prompts[start:start+16]
            if backend.name == 'plip':
                inp = backend.processor(text=batch, padding=True, truncation=True, return_tensors='pt').to(backend.device)
                z = backend.model.get_text_features(**inp)
            elif backend.name == 'conch':
                z = backend.model.encode_text(backend.tokenize(backend.tokenizer, batch).to(backend.device))
            elif backend.name == 'keep':
                inp = backend.tokenizer(batch, max_length=256, padding='max_length', truncation=True, return_tensors='pt').to(backend.device)
                z = backend.model.encode_text(inp)
            else:
                raise ValueError('Only CLIP backends supported')
            out.append(torch.nn.functional.normalize(z.float(), dim=-1).cpu().numpy())
    z = np.concatenate(out)
    if z.ndim != 2 or not np.isfinite(z).all() or not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-4):
        raise ValueError('Invalid text embeddings')
    return z


