import json
import urllib.request

_LABELS = None

def get_imagenet_labels():
    """Downloads ImageNet class labels once and caches them."""
    global _LABELS
    if _LABELS is not None:
        return _LABELS

    url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    try:
        with urllib.request.urlopen(url) as response:
            _LABELS = json.loads(response.read().decode())
    except Exception:
        # fallback: just return the class index as string
        _LABELS = [str(i) for i in range(1000)]

    return _LABELS


def get_label(class_idx):
    labels = get_imagenet_labels()
    if 0 <= class_idx < len(labels):
        return labels[class_idx]
    return str(class_idx)
