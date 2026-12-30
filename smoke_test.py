"""Checks the pipeline runs, using random-noise images. NOT real results."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

MODELS = ["custom", "resnet18", "vgg16", "mobilenet_v2", "densenet121"]

with tempfile.TemporaryDirectory() as tmp:
    rng = np.random.default_rng(0)
    for split, n in [("train", 6), ("test", 2)]:
        for c, name in enumerate(["CNV", "DME", "DRUSEN", "NORMAL"]):
            folder = Path(tmp, split, name)
            folder.mkdir(parents=True)
            for i in range(n):
                pid = c * 100 + i + (50 if split == "test" else 0)
                noise = rng.integers(0, 255, (128, 160), dtype=np.uint8)
                Image.fromarray(noise).save(folder / f"{name}-{pid}-1.jpeg")
    out = str(Path(tmp, "out"))
    models = sys.argv[1:] or MODELS
    for model in models:
        subprocess.run([sys.executable, "src/train.py", "--data", tmp,
                        "--model", model, "--no-pretrained", "--epochs", "1",
                        "--batch-size", "2", "--out", out], check=True)
    subprocess.run([sys.executable, "src/evaluate.py", "--data", tmp,
                    "--out", out], check=True)
    sys.path.append("src")
    from gradcam import load_model, predict_with_cam
    for model in Path(out).glob("*/best.pt"):
        predict_with_cam(*load_model(model), Image.new("L", (160, 128)))
    print("SMOKE TEST PASSED")
