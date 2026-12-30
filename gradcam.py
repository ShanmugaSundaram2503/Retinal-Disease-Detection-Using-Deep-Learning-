"""Model loading and Grad-CAM explanation."""
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import EVAL_TF
from models import build_model, target_layer


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["name"], pretrained=False)
    model.load_state_dict(checkpoint["state"])
    return model.eval(), checkpoint["name"]


def predict_with_cam(model, name, image):
    """Return class probabilities and a heatmap overlay (PIL image)."""
    store = {}

    def hook(_module, _inputs, output):
        store["act"] = output
        output.register_hook(lambda grad: store.update(grad=grad))
        return output.clone()  # DenseNet modifies this tensor in place

    handle = target_layer(model, name).register_forward_hook(hook)
    x = EVAL_TF(image.convert("RGB")).unsqueeze(0).requires_grad_(True)
    output = model(x)
    handle.remove()
    model.zero_grad()
    output[0, output.argmax()].backward()
    weights = store["grad"].mean((2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, image.size[::-1], mode="bilinear")[0, 0]
    cam = (cam / (cam.max() + 1e-8)).detach().numpy()
    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255
    base = np.array(image.convert("RGB"), dtype=float)
    overlay = Image.fromarray((0.6 * base + 0.4 * heat).astype(np.uint8))
    return output.softmax(1)[0].tolist(), overlay
