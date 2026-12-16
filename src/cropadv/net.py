"""Tiny on-device leaf net: a 4×4 spatial color pool and an int8 linear head.

The 32×32 frame is split into a 4×4 grid. Each cell contributes its mean red,
green, and blue. A linear head maps those 48 numbers to the five coffee classes.
Weight-only int8 and int4 copies are what the footprint ablation measures.

The convolution helpers stay in this module because the gradient check uses them.
On this stain set a stride-2 conv stack did not beat the pooled color grid, so
the shipped model is the grid. It is still a vision model: the phone runs it on
pixels, with no server round trip.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cropadv.constants import CLASSES

FEATURE_DIM = 48


def color_grid(images: np.ndarray) -> np.ndarray:
    """4×4 mean RGB, flattened channel-then-cell in C order. images are NCHW at 32×32."""
    batch = images.shape[0]
    blocks = images.reshape(batch, 3, 4, 8, 4, 8).mean(axis=(3, 5))
    # Shift and scale so small stain differences are order-1 for the linear head.
    return (blocks.reshape(batch, -1) - 0.12) / 0.05


@dataclass
class TinyLeafNet:
    w: np.ndarray  # (48, 5)
    b: np.ndarray  # (5,)

    def forward(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        features = color_grid(images)
        logits = features @ self.w + self.b
        return logits, features

    def predict_proba(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, features = self.forward(images)
        return softmax(logits), features


@dataclass
class ConvCache:
    x_shape: tuple[int, ...]
    w_shape: tuple[int, ...]
    stride: int
    pad: int
    cols: np.ndarray
    out_h: int
    out_w: int


def conv2d(
    images: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    stride: int = 2,
    pad: int = 1,
) -> tuple[np.ndarray, ConvCache]:
    """Zero-padded convolution. images are NCHW, weight is (F, C, K, K)."""
    batch, channels, height, width = images.shape
    filters, in_ch, kernel, kernel_w = weight.shape
    if in_ch != channels or kernel != kernel_w:
        raise ValueError("kernel does not match the input")
    out_h = (height + 2 * pad - kernel) // stride + 1
    out_w = (width + 2 * pad - kernel) // stride + 1
    padded = np.pad(images, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    s0, s1, s2, s3 = padded.strides
    windows = np.lib.stride_tricks.as_strided(
        padded,
        shape=(batch, out_h, out_w, channels, kernel, kernel),
        strides=(s0, stride * s2, stride * s3, s1, s2, s3),
        writeable=False,
    )
    cols = np.ascontiguousarray(windows).reshape(batch * out_h * out_w, -1)
    flat_w = weight.reshape(filters, -1)
    out = cols @ flat_w.T + bias
    out = out.reshape(batch, out_h, out_w, filters).transpose(0, 3, 1, 2)
    cache = ConvCache(images.shape, weight.shape, stride, pad, cols, out_h, out_w)
    return out, cache


def conv2d_backward(
    upstream: np.ndarray,
    weight: np.ndarray,
    cache: ConvCache,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    batch, channels, height, width = cache.x_shape
    filters, _, kernel, _ = cache.w_shape
    flat_up = upstream.transpose(0, 2, 3, 1).reshape(batch * cache.out_h * cache.out_w, filters)
    flat_w = weight.reshape(filters, -1)
    grad_w = (flat_up.T @ cache.cols).reshape(cache.w_shape)
    grad_b = flat_up.sum(axis=0)
    grad_cols = flat_up @ flat_w
    grad_x = _col2im(grad_cols, batch, channels, height, width, kernel, cache)
    return grad_x, grad_w, grad_b


def _col2im(
    grad_cols: np.ndarray,
    batch: int,
    channels: int,
    height: int,
    width: int,
    kernel: int,
    cache: ConvCache,
) -> np.ndarray:
    padded = np.zeros((batch, channels, height + 2 * cache.pad, width + 2 * cache.pad), dtype=np.float64)
    folded = grad_cols.reshape(batch, cache.out_h, cache.out_w, channels, kernel, kernel)
    for row in range(cache.out_h):
        for col in range(cache.out_w):
            y0 = row * cache.stride
            x0 = col * cache.stride
            padded[:, :, y0 : y0 + kernel, x0 : x0 + kernel] += folded[:, row, col]
    pad = cache.pad
    if pad:
        return padded[:, :, pad:-pad, pad:-pad]
    return padded


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def init_net(rng: np.random.Generator) -> TinyLeafNet:
    scale = np.sqrt(2.0 / FEATURE_DIM)
    return TinyLeafNet(
        w=rng.normal(0.0, scale, size=(FEATURE_DIM, len(CLASSES))),
        b=np.zeros(len(CLASSES), dtype=np.float64),
    )


def fit_net(
    images: np.ndarray,
    targets: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    l2: float = 1e-4,
) -> tuple[TinyLeafNet, list[float]]:
    rng = np.random.default_rng(seed)
    net = init_net(rng)
    losses: list[float] = []
    count = images.shape[0]
    for epoch in range(epochs):
        order = rng.permutation(count)
        step_lr = lr * (0.5 if epoch >= epochs * 2 // 3 else 1.0)
        total = 0.0
        seen = 0
        for start in range(0, count, batch_size):
            pick = order[start : start + batch_size]
            loss, grads = _batch_grads(net, images[pick], targets[pick], l2)
            _apply(net, grads, step_lr)
            total += loss * len(pick)
            seen += len(pick)
        losses.append(total / max(seen, 1))
    return net, losses


def _batch_grads(
    net: TinyLeafNet,
    images: np.ndarray,
    targets: np.ndarray,
    l2: float,
) -> tuple[float, dict[str, np.ndarray]]:
    features = color_grid(images)
    logits = features @ net.w + net.b
    probs = softmax(logits)
    picked = probs[np.arange(len(targets)), targets]
    loss = float(-np.log(picked + 1e-12).mean())
    loss += 0.5 * l2 * float(np.sum(net.w**2))
    upstream = probs.copy()
    upstream[np.arange(len(targets)), targets] -= 1.0
    upstream /= max(len(targets), 1)
    grads = {
        "w": features.T @ upstream + l2 * net.w,
        "b": upstream.sum(axis=0),
    }
    return loss, grads


def _apply(net: TinyLeafNet, grads: dict[str, np.ndarray], lr: float) -> None:
    scale = _global_scale(grads)
    for name, grad in grads.items():
        value = getattr(net, name)
        value -= lr * scale * grad


def _global_scale(grads: dict[str, np.ndarray], clip: float = 5.0) -> float:
    square = sum(float(np.sum(grad * grad)) for grad in grads.values())
    norm = square**0.5
    if norm > clip:
        return clip / (norm + 1e-12)
    return 1.0


def quantize_array(weight: np.ndarray, bits: int) -> tuple[np.ndarray, float]:
    qmax = 127 if bits == 8 else 7
    peak = float(np.max(np.abs(weight)))
    scale = peak / qmax if peak else 1.0
    codes = np.clip(np.round(weight / scale), -qmax, qmax).astype(np.int32)
    return codes, scale


def dequantize(codes: np.ndarray, scale: float) -> np.ndarray:
    return codes.astype(np.float64) * scale


def quantized_net(net: TinyLeafNet, bits: int) -> TinyLeafNet:
    """Weight-only fake quantization. The bias stays float."""
    codes, scale = quantize_array(net.w, bits)
    return TinyLeafNet(w=dequantize(codes, scale), b=net.b.copy())


def net_nbytes(net: TinyLeafNet, bits: int) -> int:
    """Serialized weight bytes. The bias is stored as float32."""
    weight_bytes = int(net.w.size) if bits == 8 else int(np.ceil(net.w.size / 2))
    return weight_bytes + 4 * int(net.b.size)


def class_names() -> list[str]:
    return list(CLASSES)
