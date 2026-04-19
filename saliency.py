import torch
import numpy as np


def vanilla_saliency(model, input_tensor, target_class=None):
    """
    Computes a basic gradient map (Vanilla Saliency).
    The gradient tells us how much each pixel affects the model's confidence.
    """
    input_tensor = input_tensor.clone().requires_grad_(True)

    output = model(input_tensor)

    if target_class is None:
        target_class = output.argmax(dim=1).item()

    # zero out previous gradients, then backprop only for the target class
    model.zero_grad()
    score = output[0, target_class]
    score.backward()

    # take absolute value and collapse the 3 color channels into one map
    gradient = input_tensor.grad.data.abs()
    saliency_map = gradient.squeeze().numpy()           # shape: (3, 224, 224)
    saliency_map = saliency_map.max(axis=0)             # shape: (224, 224)

    return saliency_map, target_class


def smooth_grad(model, input_tensor, target_class=None, n_samples=50, noise_level=0.15, batch_size=10):
    """
    SmoothGrad with batched gradient computation.

    Instead of running one noisy image at a time, we stack batch_size noisy copies
    into a single forward+backward pass. This gives the same averaged result but
    runs faster because the model processes multiple images simultaneously.

    noise_level controls how strong the noise is (sigma as fraction of value range).
    batch_size controls how many noisy samples are processed per forward pass.
    """
    input_np = input_tensor.detach().numpy()              # shape: (1, 3, 224, 224)
    sigma = noise_level * (input_np.max() - input_np.min())

    if target_class is None:
        with torch.no_grad():
            out = model(input_tensor)
        target_class = out.argmax(dim=1).item()

    accumulated = np.zeros(input_np.shape[1:], dtype=np.float32)  # (3, 224, 224)
    processed = 0

    while processed < n_samples:
        current_batch = min(batch_size, n_samples - processed)

        # build a batch of noisy versions: (current_batch, 3, 224, 224)
        noise = np.random.normal(0, sigma, (current_batch,) + input_np.shape[1:]).astype(np.float32)
        noisy_batch = np.tile(input_np, (current_batch, 1, 1, 1)) + noise
        noisy_tensor = torch.tensor(noisy_batch, requires_grad=True)

        output = model(noisy_tensor)           # (current_batch, 1000)
        model.zero_grad()

        # sum target scores across the batch so one .backward() gives gradients for all
        score = output[:, target_class].sum()
        score.backward()

        # grads shape: (current_batch, 3, 224, 224) — sum over batch dimension
        grads = noisy_tensor.grad.data.abs().numpy()
        accumulated += grads.sum(axis=0)

        processed += current_batch

    avg_gradient = accumulated / n_samples        # average over all samples
    saliency_map = avg_gradient.max(axis=0)       # collapse color channels -> (224, 224)

    return saliency_map, target_class
