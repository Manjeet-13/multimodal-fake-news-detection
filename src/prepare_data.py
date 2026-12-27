"""Step 1: Make a small Fakeddit subset and download its images.

Put these Fakeddit files in data/raw/ first:
  multimodal_train.tsv, multimodal_validate.tsv, multimodal_test_public.tsv
Run:  python src/prepare_data.py
"""
import os
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

RAW = "data/raw"
IMG_DIR = "data/images"
OUT_DIR = "data/processed"
FILES = {
    "train": "multimodal_train.tsv",
    "val": "multimodal_validate.tsv",
    "test": "multimodal_test_public.tsv",
}
SIZES = {"train": 8000, "val": 1000, "test": 1000}  # start small!

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def download(row):
    path = os.path.join(IMG_DIR, f"{row['id']}.jpg")
    if os.path.exists(path):
        return path
    try:
        r = requests.get(row["image_url"], timeout=10)
        img = Image.open(BytesIO(r.content)).convert("RGB")
        img.thumbnail((512, 512))
        img.save(path, "JPEG")
        return path
    except Exception:
        return None


for split, fname in FILES.items():
    df = pd.read_csv(os.path.join(RAW, fname), sep="\t")
    df = df.dropna(subset=["clean_title", "image_url", "2_way_label"])
    # take extra rows because some image links are dead
    n = int(SIZES[split] * 1.4)
    df = df.sample(n=min(n, len(df)), random_state=42)

    rows = df.to_dict("records")
    with ThreadPoolExecutor(max_workers=16) as ex:
        paths = list(tqdm(ex.map(download, rows), total=len(rows), desc=split))

    df["image_path"] = paths
    df = df.dropna(subset=["image_path"]).head(SIZES[split])
    out = pd.DataFrame({
        "id": df["id"],
        "text": df["clean_title"],
        "image_path": df["image_path"],
        "label": df["2_way_label"].astype(int),
    })
    out.to_csv(os.path.join(OUT_DIR, f"{split}.csv"), index=False)
    print(split, "->", len(out), "samples | label counts:", out["label"].value_counts().to_dict())
