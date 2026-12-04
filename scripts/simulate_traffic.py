"""Send a stream of requests to a running API that drifts from lab photos to field photos.

Phase 1: only in-distribution images. Phase 2: a growing share of out-of-distribution
images. Each request gets a random crop / flip / brightness change so requests differ.

Usage:
  python -m scripts.simulate_traffic --id-images pv1.jpg pv2.jpg --ood-images pd1.jpg \
      --phases 200:0.0 200:0.2 200:0.5
(each phase is <requests>:<share of OOD images>)
"""
import argparse
import io
import json
import random
import urllib.request
import uuid

from PIL import Image, ImageEnhance, ImageOps


def augment(img: Image.Image, rng: random.Random) -> bytes:
    w, h = img.size
    s = rng.uniform(0.8, 1.0)
    cw, ch = int(w * s), int(h * s)
    x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
    out = img.crop((x, y, x + cw, y + ch))
    if rng.random() < 0.5:
        out = ImageOps.mirror(out)
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.85, 1.15))
    buf = io.BytesIO()
    out.convert("RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def post_image(url: str, data: bytes) -> dict:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"img.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n").encode() + data + \
        f"\r\n--{boundary}--\r\n".encode()
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/predict")
    ap.add_argument("--id-images", nargs="+", required=True)
    ap.add_argument("--ood-images", nargs="+", required=True)
    ap.add_argument("--phases", nargs="+", default=["200:0.0", "200:0.2", "200:0.5"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    id_imgs = [Image.open(p).convert("RGB") for p in a.id_images]
    ood_imgs = [Image.open(p).convert("RGB") for p in a.ood_images]
    for phase in a.phases:
        n, share = phase.split(":")
        n, share = int(n), float(share)
        unc = 0
        for _ in range(n):
            pool = ood_imgs if rng.random() < share else id_imgs
            unc += post_image(a.url, augment(rng.choice(pool), rng))["status"] == "uncertain"
        print(f"phase {n} requests, {share:.0%} OOD sent -> {unc / n:.0%} answered uncertain")


if __name__ == "__main__":
    main()
