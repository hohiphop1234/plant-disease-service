"""Load test for POST /predict with a stepped number of concurrent users.

Each simulated user sends one image after another with no think time, so the number of users
is the number of requests in flight. Images are generated in memory (leaf-like ellipses with
random colours and sizes, 256-600 px JPEGs) so no dataset images are needed.

  STAGES="1,2,4,8,16,32" STAGE_SECONDS=30 PREDICT_PATH=/predict \
    locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless --csv out/run

Optional: IMAGE_DIR=folder of .jpg/.png files to send instead of generated images.
"""
import io
import os
import random
from pathlib import Path

from locust import HttpUser, LoadTestShape, task
from PIL import Image, ImageDraw

STAGES = [int(x) for x in os.getenv("STAGES", "1,2,4,8,16,32").split(",")]
STAGE_SECONDS = int(os.getenv("STAGE_SECONDS", "30"))
PREDICT_PATH = os.getenv("PREDICT_PATH", "/predict")


def generated_images(n: int = 40, seed: int = 0) -> list[bytes]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        size = rng.randint(256, 600)
        img = Image.new("RGB", (size, size), tuple(rng.randint(180, 245) for _ in range(3)))
        w, h = rng.randint(size // 3, size - 10), rng.randint(size // 4, size - 10)
        x, y = rng.randint(0, size - w), rng.randint(0, size - h)
        colour = (rng.randint(20, 120), rng.randint(90, 200), rng.randint(20, 90))
        ImageDraw.Draw(img).ellipse([x, y, x + w, y + h], fill=colour)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        out.append(buf.getvalue())
    return out


def load_images() -> list[bytes]:
    folder = os.getenv("IMAGE_DIR")
    if folder:
        files = [p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        return [p.read_bytes() for p in files]
    return generated_images()


IMAGES = load_images()


class PredictUser(HttpUser):
    @task
    def predict(self):
        data = random.choice(IMAGES)
        with self.client.post(PREDICT_PATH, files={"file": ("leaf.jpg", data, "image/jpeg")},
                              name="POST /predict", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code} {r.error!r}"[:300])
            elif "status" not in r.json():
                r.failure("no status in response")


class StepShape(LoadTestShape):
    """1 -> 2 -> 4 -> ... users, STAGE_SECONDS each, then stop."""

    def tick(self):
        t = self.get_run_time()
        stage = int(t // STAGE_SECONDS)
        if stage >= len(STAGES):
            return None
        users = STAGES[stage]
        return users, users  # spawn rate = users per second: reach the step at once
