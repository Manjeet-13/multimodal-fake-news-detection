"""Step 2: Extract CLIP image features + RoBERTa text features and save them.
Run once:  python src/extract_features.py
"""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor

DATA = "data/processed"
OUT = "data/features"
BS = 32  # lower to 16 if you get CUDA out-of-memory
os.makedirs(OUT, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
print("Using:", device)

clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch16", torch_dtype=dtype).to(device).eval()
clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
tok = AutoTokenizer.from_pretrained("roberta-base")
roberta = AutoModel.from_pretrained("roberta-base", torch_dtype=dtype).to(device).eval()


@torch.no_grad()
def extract(split):
    df = pd.read_csv(os.path.join(DATA, f"{split}.csv"))
    img_feats, txt_feats = [], []
    for i in tqdm(range(0, len(df), BS), desc=split):
        b = df.iloc[i:i + BS]

        images = [Image.open(p).convert("RGB") for p in b["image_path"]]
        px = clip_proc(images=images, return_tensors="pt")["pixel_values"].to(device, dtype)
        f = clip.get_image_features(pixel_values=px).float()
        f = f / f.norm(dim=-1, keepdim=True)
        img_feats.append(f.cpu())

        t = tok(list(b["text"]), padding=True, truncation=True, max_length=64,
                return_tensors="pt").to(device)
        h = roberta(**t).last_hidden_state[:, 0].float()  # [CLS]-style token
        txt_feats.append(h.cpu())

    np.save(os.path.join(OUT, f"{split}_img.npy"), torch.cat(img_feats).numpy())
    np.save(os.path.join(OUT, f"{split}_txt.npy"), torch.cat(txt_feats).numpy())
    np.save(os.path.join(OUT, f"{split}_y.npy"), df["label"].values)


for s in ["train", "val", "test"]:
    extract(s)
print("Done. Features saved in", OUT)
