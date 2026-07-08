import argparse
import csv
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str((ROOT / "work" / "mplconfig").resolve()))

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch


MNIST_BASE_PATH = ROOT / "work" / "experiment_mnist_paper_fcvae_radon.py"
spec = importlib.util.spec_from_file_location("mnist_base", MNIST_BASE_PATH)
mnist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mnist)

OUT = None
SIZE = 28
INPUT_DIM = SIZE * SIZE
LATENT_DIM = 20


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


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


def build_candidate_measurements(n, pool_size, seed, row_normalize=True):
    rng = np.random.default_rng(seed)
    a_pool = rng.normal(0.0, 1.0 / np.sqrt(n), size=(pool_size, n)).astype(np.float32)
    if row_normalize:
        norm = np.linalg.norm(a_pool, axis=1, keepdims=True)
        a_pool = a_pool / np.maximum(norm, 1e-8)
    return a_pool


def candidate_tangent_vectors(model, z_center, a_pool):
    J = decoder_jacobian_fd_center(model, z_center)
    return (a_pool @ J).astype(np.float64)


def update_inverse_rank_one(lam_inv, g):
    h = lam_inv @ g
    denom = 1.0 + float(g @ h)
    return lam_inv - np.outer(h, h) / max(denom, 1e-12)


def extend_fisher(model, a_pool, selected, z_center, n_add, prior_precision):
    G = candidate_tangent_vectors(model, z_center, a_pool)
    available = np.ones(a_pool.shape[0], dtype=bool)
    chosen = list(selected)
    for idx in chosen:
        available[int(idx)] = False

    lam_inv = (1.0 / prior_precision) * np.eye(LATENT_DIM, dtype=np.float64)
    for idx in chosen:
        lam_inv = update_inverse_rank_one(lam_inv, G[int(idx)])

    for _ in range(n_add):
        scores = np.einsum("ij,jk,ik->i", G, lam_inv, G)
        scores[~available] = -np.inf
        best = int(np.argmax(scores))
        chosen.append(best)
        available[best] = False
        lam_inv = update_inverse_rank_one(lam_inv, G[best])
    return chosen


def optimize_z_random_rows(model, x_true, a_pool, selected, init_z, steps, lr=0.05, reg=1e-3):
    idx = np.asarray(selected, dtype=int)
    a_sel_np = a_pool[idx]
    x_true_flat = x_true.reshape(-1).astype(np.float32)
    a_sel = torch.tensor(a_sel_np.tolist(), dtype=torch.float32, device=mnist.DEVICE)
    y = torch.tensor((a_sel_np @ x_true_flat).tolist(), dtype=torch.float32, device=mnist.DEVICE)

    z = torch.tensor([init_z.astype(np.float32).tolist()], dtype=torch.float32, device=mnist.DEVICE, requires_grad=True)
    opt = torch.optim.Adam([z], lr=lr)
    final_loss = None
    for _ in range(steps):
        x = model.decode(z)[0]
        pred = a_sel @ x
        loss = torch.mean((pred - y) ** 2) + reg * torch.sum(z**2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        final_loss = float(loss.item())

    with torch.no_grad():
        x_hat = np.array(model.decode(z)[0].cpu().tolist(), dtype=np.float32).reshape(SIZE, SIZE)
        z_next = np.array(z.detach().cpu().tolist()[0], dtype=np.float32)
    return np.clip(x_hat, 0.0, 1.0), z_next, final_loss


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


def mean_std_summary(rows, m_grid):
    summary = []
    for metric in ["rmse", "psnr", "ssim", "loss"]:
        for method in ["Random VAE", "Fisher VAE", "LASSO"]:
            for m in m_grid:
                vals = [float(r[metric]) for r in rows if r["method"] == method and int(r["m"]) == int(m)]
                arr = np.asarray(vals, dtype=np.float64)
                var = float(arr.var(ddof=1)) if len(arr) > 1 else 0.0
                summary.append(
                    {
                        "metric": metric,
                        "method": method,
                        "m": int(m),
                        "mean": float(arr.mean()),
                        "variance": var,
                        "std": float(np.sqrt(var)),
                        "n": int(len(arr)),
                    }
                )
    return summary


def plot_metric(summary, m_grid, metric, ylabel, filename):
    colors = {"Random VAE": "#2f6fb2", "Fisher VAE": "#d94b3d", "LASSO": "#1b9e77"}
    fig, ax = plt.subplots(figsize=(8.6, 4.7), dpi=220)
    for method in ["Random VAE", "Fisher VAE", "LASSO"]:
        vals = [r[metric] for r in summary if r["method"] == method]
        ax.plot(m_grid, vals, lw=2.0, color=colors[method], label=method)
    ax.set_xlabel("Number of random Gaussian measurements")
    ax.set_ylabel(ylabel)
    ax.set_xlim(int(m_grid.min()), int(m_grid.max()))
    ax.set_xticks([1, 10, 20, 50, 100, 150, int(m_grid.max())])
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / filename)
    plt.close(fig)


def plot_mean_std(ms_rows, m_grid, metric, ylabel, filename):
    colors = {"Random VAE": "#2f6fb2", "Fisher VAE": "#d94b3d", "LASSO": "#1b9e77"}
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=220)
    for method in ["Random VAE", "Fisher VAE", "LASSO"]:
        vals = [r for r in ms_rows if r["method"] == method and r["metric"] == metric]
        xs = np.asarray([r["m"] for r in vals], dtype=int)
        mean = np.asarray([r["mean"] for r in vals], dtype=np.float64)
        std = np.asarray([r["std"] for r in vals], dtype=np.float64)
        lower = mean - std
        upper = mean + std
        if metric == "ssim":
            lower = np.clip(lower, 0.0, 1.0)
            upper = np.clip(upper, 0.0, 1.0)
        elif metric in ("rmse", "loss"):
            lower = np.clip(lower, 0.0, None)
        ax.plot(xs, mean, lw=2.15, color=colors[method], label=method)
        ax.fill_between(xs, lower, upper, color=colors[method], alpha=0.14, linewidth=0)
    ax.set_xlabel("Number of random Gaussian measurements")
    ax.set_ylabel(ylabel)
    ax.set_xlim(int(m_grid.min()), int(m_grid.max()))
    ax.set_xticks([1, 10, 20, 50, 100, 150, int(m_grid.max())])
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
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


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-name", default="mnist_random_matrix_fisher_z20_m200")
    parser.add_argument("--pool-size", type=int, default=1000)
    parser.add_argument("--max-m", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train", type=int, default=10000)
    parser.add_argument("--max-test", type=int, default=10)
    parser.add_argument("--z-steps", type=int, default=12)
    parser.add_argument("--adapt-every", type=int, default=10)
    parser.add_argument("--prior-precision", type=float, default=1e-2)
    parser.add_argument("--lasso-alpha", type=float, default=2e-3)
    parser.add_argument("--lasso-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260707)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--vae-path", default="")
    parser.add_argument("--retrain-vae", action="store_true")
    parser.add_argument("--no-row-normalize", action="store_true")
    args = parser.parse_args()
    if args.max_m > args.pool_size:
        raise ValueError("--max-m must be less than or equal to --pool-size")

    mnist.DEVICE = mnist.choose_device(args.device)
    if mnist.DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"device={mnist.DEVICE}", flush=True)

    OUT = ROOT / "outputs" / args.out_name
    OUT.mkdir(parents=True, exist_ok=True)

    train, test, source = mnist.load_mnist_dataset(args.max_train, args.max_test)
    print(f"source={source}", flush=True)
    print(f"train={len(train)}, test={len(test)}, size=28x28, z={LATENT_DIM}", flush=True)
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

    a_pool = build_candidate_measurements(INPUT_DIM, args.pool_size, args.seed, row_normalize=not args.no_row_normalize)
    m_grid = np.arange(1, args.max_m + 1, dtype=int)
    write_csv(
        OUT / "candidate_random_rows.csv",
        [
            {
                "candidate": i,
                "row_norm": float(np.linalg.norm(a_pool[i])),
                "row_mean": float(np.mean(a_pool[i])),
                "row_std": float(np.std(a_pool[i])),
            }
            for i in range(args.pool_size)
        ],
        ["candidate", "row_norm", "row_mean", "row_std"],
    )

    rows = []
    selected_rows = []
    examples = []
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
                print(f"  update Fisher VAE rows at m={len(selected['Fisher VAE']) + 1}, test={t_idx}", flush=True)
                selected["Fisher VAE"] = extend_fisher(
                    model,
                    a_pool,
                    selected["Fisher VAE"],
                    zs["Fisher VAE"],
                    n_add,
                    args.prior_precision,
                )

            random_use = selected["Random VAE"][: int(m)]
            for method in ["Random VAE", "Fisher VAE"]:
                use = selected[method][: int(m)]
                x_hat, zs[method], loss = optimize_z_random_rows(
                    model,
                    x_true,
                    a_pool,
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
                print(f"  evaluated {int(m)} random rows", flush=True)

        for method in ["Random VAE", "Fisher VAE"]:
            for rank, idx in enumerate(selected[method][: args.max_m], start=1):
                selected_rows.append({"test": t_idx, "method": method, "rank": rank, "candidate": int(idx)})
        examples.append({"True": x_true, **finals})

    summary = summarize(rows, m_grid)
    ms_summary = mean_std_summary(rows, m_grid)
    write_csv(OUT / "random_matrix_raw.csv", rows, ["test", "method", "m", "rmse", "psnr", "ssim", "loss"])
    write_csv(OUT / "random_matrix_summary.csv", summary, ["method", "m", "rmse", "psnr", "ssim", "loss"])
    write_csv(OUT / "random_matrix_mean_variance_std.csv", ms_summary, ["metric", "method", "m", "mean", "variance", "std", "n"])
    write_csv(OUT / "selected_rows.csv", selected_rows, ["test", "method", "rank", "candidate"])

    plot_metric(summary, m_grid, "rmse", "RMSE", "random_matrix_rmse.png")
    plot_metric(summary, m_grid, "psnr", "PSNR (dB)", "random_matrix_psnr.png")
    plot_metric(summary, m_grid, "ssim", "SSIM", "random_matrix_ssim.png")
    plot_metric(summary, m_grid, "loss", "Measurement loss", "random_matrix_loss.png")
    plot_mean_std(ms_summary, m_grid, "rmse", "RMSE", "random_matrix_rmse_mean_std.png")
    plot_mean_std(ms_summary, m_grid, "psnr", "PSNR (dB)", "random_matrix_psnr_mean_std.png")
    plot_mean_std(ms_summary, m_grid, "ssim", "SSIM", "random_matrix_ssim_mean_std.png")
    plot_examples(examples, f"random_matrix_examples_m{args.max_m}.png")

    with (OUT / "experiment_note.txt").open("w") as f:
        f.write("MNIST random Gaussian measurement-row experiment.\n")
        f.write("A candidate v corresponds to one random row a_v in R^784. Row entries are Gaussian and rows are normalized by default.\n")
        f.write("Random VAE chooses random rows. Fisher VAE chooses rows by g_v^T Lambda^{-1} g_v with g_v=a_v^T J_G(z_hat).\n")
        f.write("LASSO uses the same random row order as Random VAE.\n")
        f.write(f"source={source}\n")
        f.write(f"vae_checkpoint={vae_path}\n")
        f.write(f"latent_dim={LATENT_DIM}, pool_size={args.pool_size}, max_m={args.max_m}, row_normalize={not args.no_row_normalize}\n")
        f.write(f"train={len(train)}, test={len(test)}, epochs={args.epochs}, z_steps={args.z_steps}\n")
        f.write(f"lasso_alpha={args.lasso_alpha}, lasso_steps={args.lasso_steps}\n")
        f.write(f"adapt_every={args.adapt_every}, prior_precision={args.prior_precision}, seed={args.seed}\n")

    by = {(r["method"], int(r["m"])): r for r in summary}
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

