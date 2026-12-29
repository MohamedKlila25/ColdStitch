"""Product representations from descriptions and photos."""

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def tfidf_embeddings(texts, fit_mask, dim, seed=0):
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=50_000)
    train = vec.fit_transform(np.asarray(texts, object)[fit_mask])
    svd = TruncatedSVD(min(dim, train.shape[1] - 1), random_state=seed).fit(train)
    return normalize(svd.transform(vec.transform(texts))).astype("float32")


def image_path(raw_dir, article_id: str) -> Path:
    return Path(raw_dir) / "images" / article_id[:3] / f"{article_id}.jpg"


def clip_embeddings(article_ids, texts, raw_dir, model_name, batch_size=64):
    """Text and image vectors, each L2-normalised. Articles without a photo get a zero image vector."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = CLIPModel.from_pretrained(model_name, dtype=dtype).to(device).eval()
    proc = CLIPProcessor.from_pretrained(model_name)
    dim = model.config.projection_dim
    max_len = model.config.text_config.max_position_embeddings  # the tokenizer does not declare it
    txt, img = np.zeros((len(texts), dim), "float32"), np.zeros((len(texts), dim), "float32")
    with torch.inference_mode():
        for s in range(0, len(texts), batch_size):
            batch = list(texts[s : s + batch_size])
            enc = proc(text=batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
            txt[s : s + len(batch)] = _project(model.text_model(**enc), model.text_projection)
            paths = [image_path(raw_dir, a) for a in article_ids[s : s + batch_size]]
            have = [i for i, p in enumerate(paths) if p.exists()]
            if have:
                pics = [Image.open(paths[i]).convert("RGB") for i in have]
                px = proc(images=pics, return_tensors="pt")["pixel_values"].to(device, dtype)
                img[s + np.array(have)] = _project(model.vision_model(pixel_values=px), model.visual_projection)
    return normalize(txt), normalize(img)


def _project(output, head):
    return head(output.pooler_output).float().cpu().numpy()


def reduce(parts, fit_mask, dim, seed=0):
    """Concatenate modalities and compress. The PCA is fitted on articles known before the cutoff only."""
    x = np.hstack(parts)
    pca = PCA(min(dim, x.shape[1], int(fit_mask.sum())), random_state=seed).fit(x[fit_mask])
    return normalize(pca.transform(x)).astype("float32")
