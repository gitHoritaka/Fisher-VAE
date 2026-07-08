import argparse
import csv
import gzip
import os
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYDEPS = ROOT / "work" / "pydeps"
if PYDEPS.exists():
    sys.path.insert(0, str(PYDEPS))

os.environ.setdefault("XDG_CACHE_HOME", str((ROOT / "work" / "cache").resolve()))
os.environ.setdefault("MPLCONFIGDIR", str((ROOT / "work" / "mplconfig").resolve()))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage import metrics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


OUT = Path.cwd() / "OUTPUT"
OUT.mkdir(parents=True, exist_ok=True)
MNIST_DIR = ROOT / "data" / "mnist" / "raw"
TORCHVISION_MNIST_ROOT = ROOT / "data" / "torchvision"
VAE_CHECKPOINT_DIR = ROOT / "work" / "checkpoints"
MNIST_DIR = ROOT / "data" / "mnist" / "raw"
TORCHVISION_MNIST_ROOT = ROOT / "data" / "torchvision"
VAE_CHECKPOINT_DIR = ROOT / "work" / "checkpoints"

DEVICE = torch.device("cpu")
SIZE = 28
INPUT_DIM = SIZE * SIZE
LATENT_DIM = 20
HIDDEN_DIM = 500
DETECTOR_BINS = 28
ANGLE_POOL = np.arange(180, dtype=np.float32)
DETECTOR_IDX = np.arange(DETECTOR_BINS, dtype=int)
MNIST_FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]
MNIST_MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist",
    "https://storage.googleapis.com/cvdf-datasets/mnist",
    "http://yann.lecun.com/exdb/mnist",
]


def choose_device(requested):
    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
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


def download_file(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url, timeout=30) as response, tmp.open("wb") as f:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(destination)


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


def radon_torch_flat(x_flat, angles):
    m = len(angles)
    img = x_flat.reshape(1, 1, SIZE, SIZE).expand(m, 1, SIZE, SIZE)
    grid = F.affine_grid(angle_matrices(angles), size=(m, 1, SIZE, SIZE), align_corners=False)
    rot = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    proj = (rot.sum(dim=2) / np.sqrt(SIZE)).squeeze(1)
    idx = torch.as_tensor(DETECTOR_IDX.tolist(), dtype=torch.long, device=DEVICE)
    return proj.index_select(1, idx).reshape(-1)


def decode_np(model, z):
    with torch.no_grad():
        zz = torch.tensor([z.astype(np.float32).tolist()], dtype=torch.float32, device=DEVICE)
        return np.array(model.decode(zz)[0].cpu().tolist(), dtype=np.float32)


def decoder_jacobian(model, eps=1e-3):
    z0 = np.zeros(LATENT_DIM, dtype=np.float32)
    cols = []
    for j in range(LATENT_DIM):
        zp, zm = z0.copy(), z0.copy()
        zp[j] += eps
        zm[j] -= eps
        cols.append((decode_np(model, zp) - decode_np(model, zm)) / (2.0 * eps))
    return np.stack(cols, axis=1).astype(np.float32)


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


def fisher_angle_order(model, prior_precision=1e-2):
    J = decoder_jacobian(model)
    J_imgs = J.T.reshape(LATENT_DIM, SIZE, SIZE)
    rad_j = radon_images_numpy(J_imgs, ANGLE_POOL, chunk=LATENT_DIM)
    rad_j = np.transpose(rad_j, (1, 2, 0)).astype(np.float64)

    precision = prior_precision * np.eye(LATENT_DIM, dtype=np.float64)
    available = np.ones(len(ANGLE_POOL), dtype=bool)
    order = []
    gains = []
    for _ in range(len(ANGLE_POOL)):
        sign0, base = np.linalg.slogdet(precision)
        if sign0 <= 0:
            raise RuntimeError("precision matrix is not positive definite")

        best_idx, best_gain = None, -np.inf
        for idx in np.where(available)[0]:
            block = rad_j[idx]
            sign, logdet = np.linalg.slogdet(precision + block.T @ block)
            gain = 0.5 * (logdet - base) if sign > 0 else -np.inf
            if gain > best_gain:
                best_idx, best_gain = int(idx), float(gain)

        block = rad_j[best_idx]
        precision += block.T @ block
        available[best_idx] = False
        order.append(best_idx)
        gains.append(best_gain)
    return np.array(order, dtype=int), np.array(gains, dtype=np.float64)


def optimize_z(model, x_true, angles, init_z, steps):
    x_true_t = torch.tensor(x_true.reshape(-1).tolist(), dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        y = radon_torch_flat(x_true_t, angles)

    z = torch.tensor([init_z.astype(np.float32).tolist()], dtype=torch.float32, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([z], lr=0.05)
    for _ in range(steps):
        x = model.decode(z)[0]
        pred = radon_torch_flat(x, angles)
        residual = (pred - y).reshape(len(angles), DETECTOR_BINS)
        loss = torch.sum(residual**2) / DETECTOR_BINS + 1e-3 * torch.sum(z**2)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        x_hat = np.array(model.decode(z)[0].cpu().tolist(), dtype=np.float32).reshape(SIZE, SIZE)
        z_next = np.array(z.detach().cpu().tolist()[0], dtype=np.float32)
    return np.clip(x_hat, 0.0, 1.0), z_next


def evaluate(x_hat, x_true):
    rmse = float(np.sqrt(np.mean((x_hat - x_true) ** 2)))
    psnr = float(20.0 * np.log10(1.0 / max(rmse, 1e-12)))
    ssim = float(metrics.structural_similarity(x_true, x_hat, data_range=1.0))
    return rmse, psnr, ssim


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_training(hist):
    fig, ax = plt.subplots(figsize=(7.8, 4.3), dpi=220)
    ax.plot(hist[:, 0], hist[:, 1], label="ELBO loss", lw=1.9)
    ax.plot(hist[:, 0], hist[:, 2], label="BCE", lw=1.4)
    ax.plot(hist[:, 0], hist[:, 3], label="KL", lw=1.4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss per image")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    ax.set_title("MNIST paper-style fully connected VAE")
    fig.tight_layout()
    fig.savefig(OUT / "mnist_paper_fcvae_training_loss.png")
    plt.close(fig)


def plot_metric(summary, metric, ylabel, m_grid):
    colors = {"Random VAE": "#2f6fb2", "Fisher VAE": "#d94b3d"}
    fig, ax = plt.subplots(figsize=(8.4, 4.55), dpi=220)
    for method in ["Random VAE", "Fisher VAE"]:
        vals = [r[metric] for r in summary if r["method"] == method]
        ax.plot(m_grid, vals, lw=1.9, label=method, color=colors[method])
    ax.set_xlabel("Number of projection angles")
    ax.set_ylabel(ylabel)
    ax.set_xlim(int(m_grid[0]), int(m_grid[-1]))
    ax.set_xticks([1, 20, 40, 60, 90, 120, 150, 180])
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    ax.set_title("MNIST: Radon measurements with fixed VAE generator")
    fig.tight_layout()
    fig.savefig(OUT / f"mnist_paper_fcvae_{metric}.png")
    plt.close(fig)


def plot_examples(test, examples, m_max):
    methods = ["True", "Random VAE", "Fisher VAE"]
    fig, axes = plt.subplots(len(examples), len(methods), figsize=(5.7, 1.85 * len(examples)), dpi=220)
    if len(examples) == 1:
        axes = np.array([axes])
    for r, ex in enumerate(examples):
        for c, method in enumerate(methods):
            ax = axes[r, c]
            ax.imshow(ex[method], cmap="gray", vmin=0, vmax=1)
            if r == 0:
                ax.set_title(method, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"Reconstruction samples at m={m_max}", y=0.995, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"mnist_paper_fcvae_examples_m{m_max}.png")
    plt.close(fig)


def run_reconstruction(model, test, m_grid, opt_steps):
    fisher_order, fisher_gains = fisher_angle_order(model)
    rows = []
    examples = []

    for test_idx, x_true in enumerate(test):
        print(f"test image {test_idx}", flush=True)
        random_order = np.random.default_rng(1000 + test_idx).permutation(len(ANGLE_POOL))
        z_random = np.zeros(LATENT_DIM, dtype=np.float32)
        z_fisher = np.zeros(LATENT_DIM, dtype=np.float32)
        final_random = None
        final_fisher = None

        for m in m_grid:
            m = int(m)
            steps = opt_steps + (30 if m == int(m_grid[0]) else 0)
            random_angles = ANGLE_POOL[random_order[:m]]
            fisher_angles = ANGLE_POOL[fisher_order[:m]]

            x_hat, z_random = optimize_z(model, x_true, random_angles, z_random, steps)
            rmse, psnr, ssim = evaluate(x_hat, x_true)
            rows.append({"test": test_idx, "method": "Random VAE", "m": m, "rmse": rmse, "psnr": psnr, "ssim": ssim})
            final_random = x_hat

            x_hat, z_fisher = optimize_z(model, x_true, fisher_angles, z_fisher, steps)
            rmse, psnr, ssim = evaluate(x_hat, x_true)
            rows.append({"test": test_idx, "method": "Fisher VAE", "m": m, "rmse": rmse, "psnr": psnr, "ssim": ssim})
            final_fisher = x_hat

        examples.append({"True": x_true, "Random VAE": final_random, "Fisher VAE": final_fisher})

    summary = []
    for method in ["Random VAE", "Fisher VAE"]:
        for m in m_grid:
            vals = [r for r in rows if r["method"] == method and int(r["m"]) == int(m)]
            summary.append(
                {
                    "method": method,
                    "m": int(m),
                    "rmse": float(np.mean([v["rmse"] for v in vals])),
                    "psnr": float(np.mean([v["psnr"] for v in vals])),
                    "ssim": float(np.mean([v["ssim"] for v in vals])),
                }
            )

    write_csv(OUT / "mnist_paper_fcvae_raw.csv", rows, ["test", "method", "m", "rmse", "psnr", "ssim"])
    write_csv(OUT / "mnist_paper_fcvae_summary.csv", summary, ["method", "m", "rmse", "psnr", "ssim"])
    write_csv(
        OUT / "mnist_paper_fcvae_fisher_order.csv",
        [{"rank": i + 1, "angle": int(ANGLE_POOL[idx]), "gain": float(fisher_gains[i])} for i, idx in enumerate(fisher_order)],
        ["rank", "angle", "gain"],
    )

    plot_metric(summary, "rmse", "RMSE", m_grid)
    plot_metric(summary, "psnr", "PSNR (dB)", m_grid)
    plot_metric(summary, "ssim", "SSIM", m_grid)
    plot_examples(test, examples, int(m_grid[-1]))
    return summary


def main():
    global DEVICE
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train", type=int, default=60000)
    parser.add_argument("--max-test", type=int, default=8)
    parser.add_argument("--m-max", type=int, default=180)
    parser.add_argument("--opt-steps", type=int, default=6)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--download-mnist", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--vae-path", default="")
    parser.add_argument("--retrain-vae", action="store_true")
    args = parser.parse_args()

    DEVICE = choose_device(args.device)
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"device={DEVICE}", flush=True)

    if args.download_mnist or args.download_only:
        files = ensure_mnist_downloaded(TORCHVISION_MNIST_ROOT)
        print(f"MNIST files are available under {TORCHVISION_MNIST_ROOT / 'MNIST'}", flush=True)
        for path in files:
            print(f"  {path.relative_to(TORCHVISION_MNIST_ROOT)} ({path.stat().st_size} bytes)", flush=True)
        if args.download_only:
            return

    m_grid = np.arange(1, args.m_max + 1, dtype=int)
    train, test, source = load_mnist_dataset(args.max_train, args.max_test)
    print(f"dataset source: {source}", flush=True)
    print(f"train={len(train)}, test={len(test)}, image_size={SIZE}x{SIZE}, latent_dim={LATENT_DIM}", flush=True)
    print(f"VAE: {INPUT_DIM}-{HIDDEN_DIM}-{HIDDEN_DIM}-{LATENT_DIM} recognition, {LATENT_DIM}-{HIDDEN_DIM}-{HIDDEN_DIM}-{INPUT_DIM} generator", flush=True)
    print(f"Adam: batch_size={args.batch_size}, lr={args.lr}", flush=True)

    vae_path = Path(args.vae_path) if args.vae_path else default_vae_checkpoint_path(
        len(train), args.epochs, args.batch_size, args.lr, source
    )
    model, hist = load_or_train_vae(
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
            "architecture": f"{INPUT_DIM}-{HIDDEN_DIM}-{HIDDEN_DIM}-{LATENT_DIM} encoder, {LATENT_DIM}-{HIDDEN_DIM}-{HIDDEN_DIM}-{INPUT_DIM} decoder",
        },
    )
    print(f"vae_checkpoint={vae_path}", flush=True)
    plot_training(hist)
    summary = run_reconstruction(model, test, m_grid, opt_steps=args.opt_steps)

    with (OUT / "dataset_note.txt").open("w") as f:
        f.write(f"source={source}\n")
        f.write("paper_style_mnist_vae=true\n")
        f.write(f"image_size={SIZE}, input_dim={INPUT_DIM}, latent_dim={LATENT_DIM}, hidden_dim={HIDDEN_DIM}\n")
        f.write(f"recognition_network={INPUT_DIM}-{HIDDEN_DIM}-{HIDDEN_DIM}-{LATENT_DIM}\n")
        f.write(f"generator_network={LATENT_DIM}-{HIDDEN_DIM}-{HIDDEN_DIM}-{INPUT_DIM}\n")
        f.write(f"optimizer=Adam, batch_size={args.batch_size}, lr={args.lr}, epochs={args.epochs}\n")
        f.write(f"vae_checkpoint={vae_path}\n")
        f.write(f"device={DEVICE}\n")
        f.write(f"radon_detector_bins={DETECTOR_BINS}, m_grid=1..{args.m_max}\n")
        f.write("mnist_pixels=kept_if_already_binary_else_nonzero_binarized\n")

    print("Selected values", flush=True)
    for method in ["Random VAE", "Fisher VAE"]:
        by_m = {int(r["m"]): r for r in summary if r["method"] == method}
        print(method, flush=True)
        for m in [1, 5, 10, 20, 50, 100, 180]:
            if m in by_m:
                r = by_m[m]
                print(f"  m={m:3d}: RMSE={r['rmse']:.5f}, PSNR={r['psnr']:.2f}, SSIM={r['ssim']:.3f}", flush=True)


if __name__ == "__main__":
    main()

