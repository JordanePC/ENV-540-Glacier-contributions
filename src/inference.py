"""Sliding-window inference on full images.

The model is trained on 256x256 crops; full images are 382-1492 px. We slide
a window over the image with overlap (stride < window), predict class
probabilities for each window and average them, weighting pixels near the
window center more than pixels near its borders (less context at borders).
"""
import numpy as np
import torch

def get_device():
    """cuda if available, else Apple MPS, else cpu."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def unpack(out):
    """(segmentation logits, sensor logits or None): models with a sensor head return a tuple."""
    return out if isinstance(out, tuple) else (out, None)

def _positions(size, window, stride):
    pos = list(range(0, max(size - window, 0) + 1, stride))
    if pos[-1] != max(size - window, 0):
        pos.append(size - window)  # make sure the last window touches the border
    return pos


def _center_weight(window, sigma_frac=0.25):
    g = np.exp(-0.5 * ((np.arange(window) - (window - 1) / 2) / (sigma_frac * window)) ** 2)
    return torch.from_numpy(np.outer(g, g).astype(np.float32))


@torch.no_grad()
def predict_proba(model, x, window=256, stride=128, batch_size=16, device="cpu"):
    """Class probabilities for a full image.

    x: tensor [1, H, W] (normalized). Returns tensor [C, H, W] on CPU.
    """
    model.eval()
    _, H, W = x.shape
    # pad small images up to the window size with the image minimum (~ no-data value)
    ph, pw = max(window - H, 0), max(window - W, 0)
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), value=float(x.min()))
    _, Hp, Wp = x.shape

    weight = _center_weight(window).to(device)
    coords = [(y, xx) for y in _positions(Hp, window, stride) for xx in _positions(Wp, window, stride)]
    probs, norm = None, torch.zeros(Hp, Wp, device=device)
    x = x.to(device)
    for i in range(0, len(coords), batch_size):
        batch_coords = coords[i:i + batch_size]
        tiles = torch.stack([x[:, y:y + window, xx:xx + window] for y, xx in batch_coords])
        p = torch.softmax(unpack(model(tiles))[0], dim=1) * weight # Only consider the segmentation output - neglect sensor
        if probs is None:
            probs = torch.zeros(p.shape[1], Hp, Wp, device=device)
        for (y, xx), pi in zip(batch_coords, p):
            probs[:, y:y + window, xx:xx + window] += pi
            norm[y:y + window, xx:xx + window] += weight
    return (probs / norm)[:, :H, :W].cpu()


def predict(model, x, **kwargs):
    """Predicted class map [H, W] (numpy uint8) for a full image."""
    return predict_proba(model, x, **kwargs).argmax(0).numpy().astype(np.uint8)
