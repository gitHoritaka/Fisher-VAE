import csv
import gzip
import os
import struct
import sys
from pathlib import Path
import argparse

ROOT = Path.cwd()
PYDEPS = ROOT / "work" / "pydeps"
if PYDEPS.exists():
    sys.path.insert(0, str(PYDEPS))

os.environ.setdefault("XDG_CACHE_HOME", str((ROOT / "work" / "cache").resolve()))
os.environ.setdefault("MPLCONFIGDIR", str((ROOT / "work" / "mplconfig").resolve()))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage import metrics, transform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


OUT = None
MNIST_DIR = ROOT / "data" / "mnist" / "raw"
TORCHVISION_MNIST_ROOT = ROOT / "data" / "torchvision"
VAE_CHECKPOINT_DIR = ROOT / "work" / "checkpoints"
DEVICE = torch.device("cpu")
SIZE = 28
INPUT_DIM = SIZE * SIZE
LATENT_DIM = 20
HIDDEN_DIM = 500
DETECTOR_BINS = 28
DETECTOR_IDX = np.arange(DETECTOR_BINS, dtype=int)


def choose_device(requested):
    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
        return torch.device("cuda")
    if requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS was requested, but torch.backends.mps.is_available() is false.")
        return torch.device("mps")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unknown device: {requested}")


def ensure_mnist_downloaded(data_dir=TORCHVISION_MNIST_ROOT):
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    try:
        from torchvision import datasets

        datasets.MNIST(root=str(root), train=True, download=True)
        datasets.MNIST(root=str(root), train=False, download=True)
        files = sorted((root / "MNIST").rglob("*"))
        return [p for p in files if p.is_file()]
    except Exception as exc:
        raise RuntimeError(f"failed to download MNIST with torchvision: {exc}") from exc


def open_maybe_gzip(path):
    return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")


def load_idx_images(path, limit=None):
    with open_maybe_gzip(path) as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"not an IDX image file: {path}")
        count = n if limit is None else min(n, limit)
        buf = f.read(count * rows * cols)
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(count, rows, cols)
    if rows != SIZE or cols != SIZE:
        raise ValueError(f"expected 28x28 MNIST images, got {rows}x{cols} from {path}")
    if arr.max() <= 1:
        return arr.astype(np.float32)
    return (arr > 0).astype(np.float32)


def find_mnist_files(root):
    root = Path(root)
    if not root.exists():
        return None, None
    train = sorted(root.rglob("train-images-idx3-ubyte*"))
    test = sorted(root.rglob("t10k-images-idx3-ubyte*"))
    if train and test:
        return train[0], test[0]
    return None, None


def torchvision_tensor_to_binary_array(data, limit):
    count = len(data) if limit is None else min(len(data), limit)
    x = data[:count]
    if tuple(x.shape[-2:]) != (SIZE, SIZE):
        raise ValueError(f"expected 28x28 MNIST images, got shape {tuple(x.shape)}")
    x = (x > 0).to(torch.float32)
    return np.asarray(x.cpu().tolist(), dtype=np.float32)


def load_mnist_with_torchvision(max_train, max_test, root=TORCHVISION_MNIST_ROOT, download=True):
    from torchvision import datasets

    root = Path(root)
    train_ds = datasets.MNIST(root=str(root), train=True, download=download)
    test_ds = datasets.MNIST(root=str(root), train=False, download=download)
    train = torchvision_tensor_to_binary_array(train_ds.data, max_train)
    test = torchvision_tensor_to_binary_array(test_ds.data, max_test)
    return train, test, f"torchvision.datasets.MNIST from {root / 'MNIST'}"


def synthetic_binary_digits(n_train=1000, n_test=8):
    font_candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    fonts = []
    for fp in font_candidates:
        try:
            fonts.append(ImageFont.truetype(fp, 24))
        except Exception:
            pass
    if not fonts:
        fonts = [ImageFont.load_default()]

    rng = np.random.default_rng(20260706)
    images = []
    for i in range(n_train + n_test):
        canvas = Image.new("L", (SIZE, SIZE), 0)
        draw = ImageDraw.Draw(canvas)
        digit = str(i % 10)
        font = fonts[int(rng.integers(0, len(fonts)))]
        bbox = draw.textbbox((0, 0), digit, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x0 = int(SIZE / 2 - tw / 2 + rng.normal(0, 1.6))
        y0 = int(SIZE / 2 - th / 2 + rng.normal(0, 1.6))
        draw.text((x0, y0), digit, fill=255, font=font)
        angle = float(rng.normal(0, 9))
        canvas = canvas.rotate(angle, resample=Image.Resampling.BILINEAR)
        arr = np.asarray(canvas).astype(np.float32)
        images.append((arr > 40).astype(np.float32))
    imgs = np.array(images, dtype=np.float32)
    return imgs[:n_train], imgs[n_train:], "synthetic 28x28 binary digits fallback (not MNIST)"


def load_mnist_dataset(max_train, max_test):
    try:
        return load_mnist_with_torchvision(max_train, max_test, download=True)
    except Exception as exc:
        print(f"torchvision MNIST download/load failed: {exc}", flush=True)

    roots = [
        str(TORCHVISION_MNIST_ROOT),
        str(MNIST_DIR),
        str(MNIST_DIR.parent),
        os.environ.get("MNIST_ROOT", ""),
        str(ROOT / "data"),
        str(ROOT / "work" / "data"),
        str(ROOT / "work" / "cache"),
        str(Path.home() / ".cache"),
        "/Users/horiguchitakahiro/Documents/Codex/2026-07-03/co/data/torchvision",
    ]
    for root in roots:
        if not root:
            continue
        train_file, test_file = find_mnist_files(root)
        if train_file and test_file:
            train = load_idx_images(train_file, limit=max_train)
            test = load_idx_images(test_file, limit=max_test)
            return train, test, f"MNIST IDX from {train_file.parent}"

    fallback_train = min(max_train, 1000)
    fallback_test = min(max_test, 8)
    return synthetic_binary_digits(fallback_train, fallback_test)


class PaperMNISTVAE(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, latent_dim=LATENT_DIM):
        super().__init__()
        self.enc1 = nn.Linear(input_dim, hidden_dim)
        self.enc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.dec1 = nn.Linear(latent_dim, hidden_dim)
        self.dec2 = nn.Linear(hidden_dim, hidden_dim)
        self.dec3 = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        h = F.relu(self.enc1(x))
        h = F.relu(self.enc2(h))
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        h = F.relu(self.dec1(z))
        h = F.relu(self.dec2(h))
        return torch.sigmoid(self.dec3(h))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


def train_vae(images, epochs, batch_size, lr):
    torch.manual_seed(42)
    if DEVICE.type == "cpu":
        torch.set_num_threads(4)
    flat = images.reshape(len(images), INPUT_DIM)
    x = torch.tensor(flat.tolist(), dtype=torch.float32)
    loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=True, pin_memory=DEVICE.type == "cuda")
    model = PaperMNISTVAE().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []

    model.train()
    for epoch in range(1, epochs + 1):
        total, total_bce, total_kl = 0.0, 0.0, 0.0
        for (batch,) in loader:
            batch = batch.to(DEVICE, non_blocking=DEVICE.type == "cuda")
            recon, mu, logvar = model(batch)
            bce = F.binary_cross_entropy(recon, batch, reduction="sum") / batch.shape[0]
            kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp()) / batch.shape[0]
            loss = bce + kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * batch.shape[0]
            total_bce += float(bce.item()) * batch.shape[0]
            total_kl += float(kl.item()) * batch.shape[0]
        row = (epoch, total / len(x), total_bce / len(x), total_kl / len(x))
        hist.append(row)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"epoch {epoch:03d}: loss={row[1]:.4f}, bce={row[2]:.4f}, kl={row[3]:.4f}", flush=True)

    model.eval()
    return model, np.array(hist, dtype=np.float64)


def source_key(source):
    source = source.lower()
    if "torchvision" in source:
        return "torchvision_mnist"
    if "mnist idx" in source:
        return "mnist_idx"
    return "synthetic_digits"


def default_vae_checkpoint_path(n_train, epochs, batch_size, lr, source):
    lr_key = f"{lr:g}".replace(".", "p").replace("-", "m")
    name = f"{source_key(source)}_fcvae_z{LATENT_DIM}_train{n_train}_epochs{epochs}_bs{batch_size}_lr{lr_key}.pt"
    return VAE_CHECKPOINT_DIR / name


def load_vae_checkpoint(path):
    checkpoint = torch.load(path, map_location=DEVICE)
    model = PaperMNISTVAE().to(DEVICE)
    state = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.eval()
    history = checkpoint.get("history", []) if isinstance(checkpoint, dict) else []
    hist = np.asarray(history, dtype=np.float64)
    metadata = checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
    print(f"loaded VAE checkpoint: {path}", flush=True)
    return model, hist, metadata


def save_vae_checkpoint(path, model, hist, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "history": hist.tolist() if hasattr(hist, "tolist") else hist,
            "metadata": metadata,
        },
        path,
    )
    print(f"saved VAE checkpoint: {path}", flush=True)


def load_or_train_vae(images, epochs, batch_size, lr, checkpoint_path=None, force_train=False, metadata=None):
    checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
    if checkpoint_path is not None and checkpoint_path.exists() and not force_train:
        model, hist, _ = load_vae_checkpoint(checkpoint_path)
        return model, hist
    model, hist = train_vae(images, epochs=epochs, batch_size=batch_size, lr=lr)
    if checkpoint_path is not None:
        save_vae_checkpoint(checkpoint_path, model, hist, metadata or {})
    return model, hist


def angle_matrices(angles):
    a = torch.as_tensor(angles, dtype=torch.float32, device=DEVICE) * (np.pi / 180.0)
    c, s = torch.cos(a), torch.sin(a)
    mats = torch.zeros((len(angles), 2, 3), dtype=torch.float32, device=DEVICE)
    mats[:, 0, 0] = c
    mats[:, 0, 1] = -s
    mats[:, 1, 0] = s
    mats[:, 1, 1] = c
    return mats


def radon_images_numpy(images, angles, chunk=16):
    out = np.empty((len(images), len(angles), DETECTOR_BINS), dtype=np.float32)
    idx = torch.as_tensor(DETECTOR_IDX.tolist(), dtype=torch.long, device=DEVICE)
    for i0 in range(0, len(images), chunk):
        i1 = min(i0 + chunk, len(images))
        imgs = torch.tensor(images[i0:i1, None].tolist(), dtype=torch.float32, device=DEVICE)
        for a0 in range(0, len(angles), 60):
            a1 = min(a0 + 60, len(angles))
            aa = angles[a0:a1]
            ni, na = i1 - i0, len(aa)
            batch = imgs.repeat_interleave(na, dim=0)
            mats = angle_matrices(aa).repeat(ni, 1, 1)
            grid = F.affine_grid(mats, size=(ni * na, 1, SIZE, SIZE), align_corners=False)
            rot = F.grid_sample(batch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            proj = (rot.sum(dim=2) / np.sqrt(SIZE)).squeeze(1).index_select(1, idx)
            out[i0:i1, a0:a1] = np.array(proj.reshape(ni, na, DETECTOR_BINS).cpu().tolist(), dtype=np.float32)
    return out


def evaluate(x_hat, x_true):
    rmse = float(np.sqrt(np.mean((x_hat - x_true) ** 2)))
    psnr = float(20.0 * np.log10(1.0 / max(rmse, 1e-12)))
    ssim = float(metrics.structural_similarity(x_true, x_hat, data_range=1.0))
    return rmse, psnr, ssim


class _MNISTCompat:
    pass


mnist = _MNISTCompat()
mnist.DEVICE = DEVICE
mnist.TORCHVISION_MNIST_ROOT = TORCHVISION_MNIST_ROOT
mnist.choose_device = choose_device
mnist.ensure_mnist_downloaded = ensure_mnist_downloaded
mnist.load_mnist_dataset = load_mnist_dataset
mnist.default_vae_checkpoint_path = default_vae_checkpoint_path
mnist.load_or_train_vae = load_or_train_vae
mnist.angle_matrices = angle_matrices
mnist.radon_images_numpy = radon_images_numpy
mnist.evaluate = evaluate


def decode_np(model, z):
    with torch.no_grad():
        zz = torch.tensor([z.astype(np.float32).tolist()], dtype=torch.float32, device=mnist.DEVICE)
        return np.array(model.decode(zz)[0].cpu().tolist(), dtype=np.float32)


def decoder_jacobian_fd_center(model, z_center, eps=1e-3):
    z0 = z_center.astype(np.float32).copy()
    cols = []
    for j in range(LATENT_DIM):
        zp = z0.copy()
        zm = z0.copy()
        zp[j] += eps
        zm[j] -= eps
        cols.append((decode_np(model, zp) - decode_np(model, zm)) / (2.0 * eps))
    return np.stack(cols, axis=1).astype(np.float32)


def build_line_candidate_pool(pool_size, seed):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 180.0, size=pool_size).astype(np.float32)
    detector = rng.integers(0, SIZE, size=pool_size, endpoint=False).astype(np.int64)
    return theta, detector


def radon_lines_torch(x_flat, angles_deg, detector_idx):
    m = len(angles_deg)
    img = x_flat.reshape(1, 1, SIZE, SIZE).expand(m, 1, SIZE, SIZE)
    grid = F.affine_grid(mnist.angle_matrices(angles_deg), size=(m, 1, SIZE, SIZE), align_corners=False)
    rot = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    proj = (rot.sum(dim=2) / np.sqrt(SIZE)).squeeze(1)
    idx = torch.as_tensor(detector_idx.tolist(), dtype=torch.long, device=mnist.DEVICE).reshape(-1, 1)
    return proj.gather(1, idx).reshape(-1)


def candidate_tangent_vectors(model, z_center, theta_pool, detector_pool):
    J = decoder_jacobian_fd_center(model, z_center)
    J_imgs = J.T.reshape(LATENT_DIM, SIZE, SIZE)
    rad_j = mnist.radon_images_numpy(J_imgs, theta_pool, chunk=LATENT_DIM)
    g = rad_j[:, np.arange(len(theta_pool)), detector_pool].T
    return g.astype(np.float64)


def update_inverse_rank_one(lam_inv, g):
    h = lam_inv @ g
    denom = 1.0 + float(g @ h)
    return lam_inv - np.outer(h, h) / max(denom, 1e-12)


def extend_active_or_fisher(method, model, selected, z_center, n_add, theta_pool, detector_pool, prior_precision):
    G = candidate_tangent_vectors(model, z_center, theta_pool, detector_pool)
    available = np.ones(len(theta_pool), dtype=bool)
    chosen = list(selected)
    for idx in chosen:
        available[int(idx)] = False

    lam_inv = (1.0 / prior_precision) * np.eye(LATENT_DIM, dtype=np.float64)
    if method == "fisher":
        for idx in chosen:
            lam_inv = update_inverse_rank_one(lam_inv, G[int(idx)])

    for _ in range(n_add):
        if method == "active":
            scores = np.sum(G * G, axis=1)
        elif method == "fisher":
            scores = np.einsum("ij,jk,ik->i", G, lam_inv, G)
        else:
            raise ValueError(method)
        scores[~available] = -np.inf
        best = int(np.argmax(scores))
        chosen.append(best)
        available[best] = False
        if method == "fisher":
            lam_inv = update_inverse_rank_one(lam_inv, G[best])
    return chosen


def optimize_z_lines(model, x_true, theta_pool, detector_pool, selected, init_z, steps, lr=0.05, reg=1e-3):
    idx = np.asarray(selected, dtype=int)
    angles = theta_pool[idx]
    detectors = detector_pool[idx]
    x_true_t = torch.tensor(x_true.reshape(-1).tolist(), dtype=torch.float32, device=mnist.DEVICE)
    with torch.no_grad():
        y = radon_lines_torch(x_true_t, angles, detectors)

    z = torch.tensor([init_z.astype(np.float32).tolist()], dtype=torch.float32, device=mnist.DEVICE, requires_grad=True)
    opt = torch.optim.Adam([z], lr=lr)
    final_loss = None
    for _ in range(steps):
        x = model.decode(z)[0]
        pred = radon_lines_torch(x, angles, detectors)
        loss = torch.mean((pred - y) ** 2) + reg * torch.sum(z**2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        final_loss = float(loss.item())

    with torch.no_grad():
        x_hat = np.array(model.decode(z)[0].cpu().tolist(), dtype=np.float32).reshape(SIZE, SIZE)
        z_next = np.array(z.detach().cpu().tolist()[0], dtype=np.float32)
    return np.clip(x_hat, 0.0, 1.0), z_next, final_loss


def line_segment(theta_deg, detector):
    half = (SIZE - 1) / 2.0
    theta = np.deg2rad(theta_deg)
    n = np.array([np.cos(theta), np.sin(theta)])
    t = np.array([-np.sin(theta), np.cos(theta)])
    s = float(detector) - half
    p = s * n
    us = np.linspace(-1.6 * SIZE, 1.6 * SIZE, 512)
    pts = p[None, :] + us[:, None] * t[None, :]
    keep = (np.abs(pts[:, 0]) <= half) & (np.abs(pts[:, 1]) <= half)
    if np.count_nonzero(keep) < 2:
        return None
    seg = pts[keep]
    x = seg[:, 0] + half
    y = half - seg[:, 1]
    return x, y


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_line_matrix(theta_pool, detector_pool):
    print("building explicit Radon line matrix for LASSO", flush=True)
    basis = np.eye(INPUT_DIM, dtype=np.float32).reshape(INPUT_DIM, SIZE, SIZE)
    rad = mnist.radon_images_numpy(basis, theta_pool, chunk=LATENT_DIM)
    a_pool = rad[:, np.arange(len(theta_pool)), detector_pool].T.astype(np.float32)
    return a_pool


def soft_threshold(x, tau):
    return np.sign(x) * np.maximum(np.abs(x) - tau, 0.0)


def lasso_reconstruct(a_sel, y, init_x, alpha, steps):
    m = max(1, a_sel.shape[0])
    x = np.zeros(a_sel.shape[1], dtype=np.float32) if init_x is None else init_x.astype(np.float32).copy()
    z = x.copy()
    t = 1.0
    lipschitz = (np.linalg.norm(a_sel, ord=2) ** 2) / m + 1e-6
    for _ in range(steps):
        grad = (a_sel.T @ (a_sel @ z - y)) / m
        x_next = np.clip(soft_threshold(z - grad / lipschitz, alpha / lipschitz), 0.0, 1.0).astype(np.float32)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x, t = x_next, t_next
    return x.reshape(SIZE, SIZE), x


def sparse_fbp_reconstruct(theta_sel, detector_sel, y_sel):
    sino = np.zeros((SIZE, len(theta_sel)), dtype=np.float32)
    sino[detector_sel, np.arange(len(theta_sel))] = y_sel.astype(np.float32)
    recon = transform.iradon(sino, theta=theta_sel, filter_name="ramp", circle=False, output_size=SIZE)
    return np.clip(recon.astype(np.float32), 0.0, 1.0)


def summarize(rows, m_grid):
    summary = []
    for method in ["Random VAE", "Fisher VAE", "LASSO"]:
        for m in m_grid:
            vals = [r for r in rows if r["method"] == method and int(r["m"]) == int(m)]
            summary.append(
                {
                    "method": method,
                    "m": int(m),
                    "rmse": float(np.mean([v["rmse"] for v in vals])),
                    "psnr": float(np.mean([v["psnr"] for v in vals])),
                    "ssim": float(np.mean([v["ssim"] for v in vals])),
                    "loss": float(np.mean([v["loss"] for v in vals])),
                }
            )
    return summary


def plot_metric(summary, m_grid, metric, ylabel, filename):
    colors = {
        "Random VAE": "#2f6fb2",
        "Fisher VAE": "#d94b3d",
        "LASSO": "#1b9e77",
    }
    fig, ax = plt.subplots(figsize=(8.6, 4.7), dpi=220)
    for method in ["Random VAE", "Fisher VAE", "LASSO"]:
        vals = [r[metric] for r in summary if r["method"] == method]
        ax.plot(m_grid, vals, lw=2.0, color=colors[method], label=method)
    ax.set_xlabel("Number of individual Radon lines")
    ax.set_ylabel(ylabel)
    ax.set_xlim(int(m_grid.min()), int(m_grid.max()))
    ax.set_xticks([1, 25, 50, 75, 100, 125, 150, 175, int(m_grid.max())])
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / filename)
    plt.close(fig)


def plot_vae_metric(summary, m_grid, metric, ylabel, filename):
    colors = {"Random VAE": "#2f6fb2", "Fisher VAE": "#d94b3d"}
    fig, ax = plt.subplots(figsize=(8.6, 4.7), dpi=220)
    for method in ["Random VAE", "Fisher VAE"]:
        vals = [r[metric] for r in summary if r["method"] == method]
        ax.plot(m_grid, vals, lw=2.2, color=colors[method], label=method)
    ax.set_xlabel("Number of individual Radon lines")
    ax.set_ylabel(ylabel)
    ax.set_xlim(int(m_grid.min()), int(m_grid.max()))
    ax.set_xticks([1, 25, 50, 75, 100, 125, 150, 175, int(m_grid.max())])
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / filename)
    plt.close(fig)


def plot_selected_lines(theta_pool, detector_pool, selections, filename):
    methods = ["Random VAE", "Fisher VAE"]
    colors = {"Random VAE": "#2f6fb2", "Fisher VAE": "#d94b3d"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6), dpi=220)
    for ax, method in zip(axes, methods):
        ax.set_title(method, fontsize=9)
        ax.set_xlim(0, SIZE)
        ax.set_ylim(SIZE, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for idx in selections[method]:
            seg = line_segment(theta_pool[int(idx)], detector_pool[int(idx)])
            if seg is None:
                continue
            ax.plot(seg[0], seg[1], color=colors[method], alpha=0.45, lw=0.75)
    fig.tight_layout()
    fig.savefig(OUT / filename)
    plt.close(fig)


def plot_examples(examples, filename):
    methods = ["True", "Random VAE", "Fisher VAE", "LASSO"]
    fig, axes = plt.subplots(len(examples), len(methods), figsize=(8.2, 1.85 * len(examples)), dpi=220)
    if len(examples) == 1:
        axes = np.array([axes])
    for r, ex in enumerate(examples):
        for c, method in enumerate(methods):
            ax = axes[r, c]
            ax.imshow(ex[method], cmap="gray", vmin=0, vmax=1)
            if r == 0:
                ax.set_title(method, fontsize=8)
            if c == 0:
                ax.set_ylabel(f"test {r}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / filename)
    plt.close(fig)


def plot_training(hist):
    if hist is None or len(hist) == 0:
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.4), dpi=180)
    ax.plot(hist[:, 0], hist[:, 1], color="#444444", label="ELBO")
    ax.plot(hist[:, 0], hist[:, 2], color="#2f6fb2", alpha=0.85, label="BCE")
    ax.plot(hist[:, 0], hist[:, 3], color="#d94b3d", alpha=0.85, label="KL")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "vae_training_loss.png")
    plt.close(fig)


def main():
    global OUT, DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-name", default="mnist_line_z20_m100_lasso_fbp")
    parser.add_argument("--pool-size", type=int, default=1000)
    parser.add_argument("--max-m", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train", type=int, default=1000)
    parser.add_argument("--max-test", type=int, default=8)
    parser.add_argument("--z-steps", type=int, default=10)
    parser.add_argument("--adapt-every", type=int, default=10)
    parser.add_argument("--prior-precision", type=float, default=1e-2)
    parser.add_argument("--lasso-alpha", type=float, default=2e-3)
    parser.add_argument("--lasso-steps", type=int, default=90)
    parser.add_argument("--seed", type=int, default=20260707)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--vae-path", default="")
    parser.add_argument("--retrain-vae", action="store_true")
    parser.add_argument("--download-mnist", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    if args.max_m > args.pool_size:
        raise ValueError("--max-m must be less than or equal to --pool-size")

    DEVICE = mnist.choose_device(args.device)
    mnist.DEVICE = DEVICE
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"device={DEVICE}", flush=True)

    OUT = ROOT / "outputs" / args.out_name
    OUT.mkdir(parents=True, exist_ok=True)

    if args.download_mnist or args.download_only:
        try:
            files = mnist.ensure_mnist_downloaded(mnist.TORCHVISION_MNIST_ROOT)
            print(f"MNIST files are available under {mnist.TORCHVISION_MNIST_ROOT / 'MNIST'}", flush=True)
            for path in files:
                print(f"  {path.relative_to(mnist.TORCHVISION_MNIST_ROOT)} ({path.stat().st_size} bytes)", flush=True)
        except Exception as exc:
            if args.download_only:
                raise
            print(f"MNIST download failed; trying local/cache fallback: {exc}", flush=True)
        if args.download_only:
            return

    train, test, source = mnist.load_mnist_dataset(args.max_train, args.max_test)
    print(f"source={source}", flush=True)
    print(f"train={len(train)}, test={len(test)}, size=28x28, z={LATENT_DIM}", flush=True)
    print("VAE: 784-500-500-20 recognition, 20-500-500-784 generator", flush=True)
    vae_path = Path(args.vae_path) if args.vae_path else mnist.default_vae_checkpoint_path(
        len(train), args.epochs, args.batch_size, args.lr, source
    )
    model, hist = mnist.load_or_train_vae(
        train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_path=vae_path,
        force_train=args.retrain_vae,
        metadata={
            "source": source,
            "train": len(train),
            "image_size": [SIZE, SIZE],
            "latent_dim": LATENT_DIM,
            "architecture": "784-500-500-20 encoder, 20-500-500-784 decoder",
        },
    )
    print(f"vae_checkpoint={vae_path}", flush=True)
    plot_training(hist)

    theta_pool, detector_pool = build_line_candidate_pool(args.pool_size, args.seed)
    a_pool = build_line_matrix(theta_pool, detector_pool)
    m_grid = np.arange(1, args.max_m + 1, dtype=int)
    write_csv(
        OUT / "candidate_lines.csv",
        [{"candidate": i, "theta": float(theta_pool[i]), "detector": int(detector_pool[i])} for i in range(args.pool_size)],
        ["candidate", "theta", "detector"],
    )

    rows = []
    selected_rows = []
    examples = []
    line_plot_selections = None
    for t_idx, x_true in enumerate(test):
        print(f"test image {t_idx}", flush=True)
        x_flat = x_true.reshape(-1).astype(np.float32)
        selected = {
            "Random VAE": np.random.default_rng(4200 + t_idx).permutation(args.pool_size).tolist(),
            "Fisher VAE": [],
        }
        zs = {method: np.zeros(LATENT_DIM, dtype=np.float32) for method in selected}
        x_lasso = None
        finals = {}

        for m in m_grid:
            if len(selected["Fisher VAE"]) < int(m):
                n_add = min(args.adapt_every, args.max_m - len(selected["Fisher VAE"]))
                print(f"  update Fisher VAE candidates at m={len(selected['Fisher VAE']) + 1}, test={t_idx}", flush=True)
                selected["Fisher VAE"] = extend_active_or_fisher(
                    "fisher",
                    model,
                    selected["Fisher VAE"],
                    zs["Fisher VAE"],
                    n_add,
                    theta_pool,
                    detector_pool,
                    args.prior_precision,
                )

            random_use = selected["Random VAE"][: int(m)]
            for method in ["Random VAE", "Fisher VAE"]:
                use = selected[method][: int(m)]
                x_hat, zs[method], loss = optimize_z_lines(
                    model,
                    x_true,
                    theta_pool,
                    detector_pool,
                    use,
                    zs[method],
                    args.z_steps,
                )
                rmse, psnr, ssim = mnist.evaluate(x_hat, x_true)
                rows.append(
                    {
                        "test": t_idx,
                        "method": method,
                        "m": int(m),
                        "rmse": rmse,
                        "psnr": psnr,
                        "ssim": ssim,
                        "loss": loss,
                    }
                )
                finals[method] = x_hat

            a_sel = a_pool[np.asarray(random_use, dtype=int)]
            y_sel = a_sel @ x_flat
            x_hat, x_lasso = lasso_reconstruct(a_sel, y_sel, x_lasso, args.lasso_alpha, args.lasso_steps)
            rmse, psnr, ssim = mnist.evaluate(x_hat, x_true)
            loss = float(np.mean((a_sel @ x_hat.reshape(-1) - y_sel) ** 2) + args.lasso_alpha * np.sum(np.abs(x_hat)))
            rows.append({"test": t_idx, "method": "LASSO", "m": int(m), "rmse": rmse, "psnr": psnr, "ssim": ssim, "loss": loss})
            finals["LASSO"] = x_hat

            if int(m) in (1, 5, 10, 20, 50, 100, 150, 200):
                print(f"  evaluated {int(m)} lines", flush=True)

        for method in ["Random VAE", "Fisher VAE"]:
            for rank, idx in enumerate(selected[method][: args.max_m], start=1):
                selected_rows.append(
                    {
                        "test": t_idx,
                        "method": method,
                        "rank": rank,
                        "candidate": int(idx),
                        "theta": float(theta_pool[int(idx)]),
                        "detector": int(detector_pool[int(idx)]),
                    }
                )
        if t_idx == 0:
            line_plot_selections = {method: selected[method][: args.max_m] for method in selected}
        examples.append({"True": x_true, **finals})

    summary = summarize(rows, m_grid)
    write_csv(OUT / "mnist_line_raw.csv", rows, ["test", "method", "m", "rmse", "psnr", "ssim", "loss"])
    write_csv(OUT / "mnist_line_summary.csv", summary, ["method", "m", "rmse", "psnr", "ssim", "loss"])
    write_csv(OUT / "selected_lines.csv", selected_rows, ["test", "method", "rank", "candidate", "theta", "detector"])
    plot_metric(summary, m_grid, "rmse", "RMSE", "mnist_line_rmse_all.png")
    plot_metric(summary, m_grid, "psnr", "PSNR (dB)", "mnist_line_psnr_all.png")
    plot_metric(summary, m_grid, "ssim", "SSIM", "mnist_line_ssim_all.png")
    plot_vae_metric(summary, m_grid, "rmse", "RMSE", "mnist_line_rmse.png")
    plot_vae_metric(summary, m_grid, "psnr", "PSNR (dB)", "mnist_line_psnr.png")
    plot_vae_metric(summary, m_grid, "ssim", "SSIM", "mnist_line_ssim.png")
    plot_metric(summary, m_grid, "loss", "Measurement loss", "mnist_line_loss_all.png")
    plot_examples(examples, f"mnist_line_examples_m{args.max_m}.png")
    if line_plot_selections is not None:
        plot_selected_lines(theta_pool, detector_pool, line_plot_selections, f"selected_lines_m{args.max_m}.png")

    by = {(r["method"], int(r["m"])): r for r in summary}
    delta_rows = []
    for m in m_grid:
        f = by[("Fisher VAE", int(m))]
        r = by[("Random VAE", int(m))]
        lasso = by[("LASSO", int(m))]
        delta_rows.append(
            {
                "m": int(m),
                "fisher_minus_random_psnr": f["psnr"] - r["psnr"],
                "fisher_minus_lasso_psnr": f["psnr"] - lasso["psnr"],
                "fisher_minus_random_ssim": f["ssim"] - r["ssim"],
                "fisher_minus_lasso_ssim": f["ssim"] - lasso["ssim"],
            }
        )
    write_csv(
        OUT / "mnist_line_deltas.csv",
        delta_rows,
        [
            "m",
            "fisher_minus_random_psnr",
            "fisher_minus_lasso_psnr",
            "fisher_minus_random_ssim",
            "fisher_minus_lasso_ssim",
        ],
    )

    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=220)
    ax.axhline(0, color="#222222", lw=1, alpha=0.55)
    ax.plot([d["m"] for d in delta_rows], [d["fisher_minus_random_psnr"] for d in delta_rows], color="#d94b3d", lw=2.2)
    ax.set_xlabel("Number of individual Radon lines")
    ax.set_ylabel("Fisher - Random PSNR (dB)")
    ax.set_xlim(1, args.max_m)
    ax.set_xticks([1, 25, 50, 75, 100, 125, 150, 175, args.max_m])
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "delta_fisher_random_psnr.png")
    plt.close(fig)

    with (OUT / "experiment_note.txt").open("w") as f:
        f.write("MNIST natural Radon line-candidate experiment with a LASSO baseline.\n")
        f.write("A candidate measurement is one individual line integral v=(theta, detector_position).\n")
        f.write("VAE architecture follows the MNIST description: 784-500-500-20 encoder and 20-500-500-784 generator.\n")
        f.write("Random VAE and baselines use the same random line order. Fisher VAE selects lines by g_v^T Lambda^{-1} g_v.\n")
        f.write(f"source={source}\n")
        f.write(f"latent_dim={LATENT_DIM}, pool_size={args.pool_size}, max_m={args.max_m}\n")
        f.write(f"train={len(train)}, test={len(test)}, epochs={args.epochs}, z_steps={args.z_steps}\n")
        f.write(f"vae_checkpoint={vae_path}\n")
        f.write(f"lasso_alpha={args.lasso_alpha}, lasso_steps={args.lasso_steps}\n")
        f.write(f"adapt_every={args.adapt_every}, prior_precision={args.prior_precision}, seed={args.seed}\n")

    print("Selected values", flush=True)
    for method in ["Random VAE", "Fisher VAE", "LASSO"]:
        print(method, flush=True)
        for m in [1, 5, 10, 20, 50, 100, 150, 200]:
            if (method, m) not in by:
                continue
            r = by[(method, m)]
            print(f"  m={m:3d}: RMSE={r['rmse']:.5f}, PSNR={r['psnr']:.2f}, SSIM={r['ssim']:.3f}, loss={r['loss']:.5f}", flush=True)


if __name__ == "__main__":
    main()
