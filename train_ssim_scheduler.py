import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from scipy.io import loadmat
import numpy as np
import matplotlib.pyplot as plt
import time

try:
    from ConvBlock import UNet
except ImportError:
    print("missing ConvBlock.py / UNet")
    exit()

RUN_CUSTOM = "PAI500_SS4"
RESULTS_DIR = f"results_{RUN_CUSTOM}"


class PAIDataset(Dataset):
    def __init__(self, data_dir):
        self.file_list = glob.glob(os.path.join(data_dir, "*.mat"))
        self.file_list.sort()
        if len(self.file_list) == 0:
            raise FileNotFoundError(f"no .mat in {data_dir}")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        mat_data = loadmat(self.file_list[idx])
        x = mat_data["phantom_input"].astype(np.float32)
        y = mat_data["das_img"].astype(np.float32)
        x = np.expand_dims(x, axis=0)
        y = np.expand_dims(y, axis=0)
        return torch.from_numpy(x), torch.from_numpy(y)


def plot_results(inputs, targets, outputs, epoch, save_path, title_suffix=None):
    d = os.path.dirname(save_path)
    if d and not os.path.exists(d):
        os.makedirs(d)

    inputs = inputs[0, 0].cpu().numpy()
    targets = targets[0, 0].cpu().numpy()
    outputs = outputs[0, 0].detach().cpu().numpy()

    pred_title = f"Prediction (epoch {epoch + 1}"
    if title_suffix:
        pred_title += f", {title_suffix}"
    pred_title += ")"

    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(inputs, cmap="gray")
    plt.title("Phantom input (μₐ)")
    plt.colorbar()

    plt.subplot(1, 3, 2)
    plt.imshow(targets, cmap="hot")
    plt.title("Target: simulated image")
    plt.colorbar()

    plt.subplot(1, 3, 3)
    plt.imshow(outputs, cmap="hot")
    plt.title(pred_title)
    plt.colorbar()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"pred figure: {save_path}")


def plot_loss_curves(
    train_losses,
    val_losses,
    save_path,
    train_ssim=None,
    val_ssim=None,
    lr_hist=None,
):
    if not train_losses or not val_losses:
        return
    d = os.path.dirname(save_path)
    if d and not os.path.exists(d):
        os.makedirs(d)

    epochs = np.arange(1, len(train_losses) + 1)
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ln1 = ax1.plot(epochs, train_losses, label="Train loss", color="#1f77b4", linewidth=1.5)
    ln2 = ax1.plot(epochs, val_losses, label="Val loss", color="#ff7f0e", linewidth=1.5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)

    lns = ln1 + ln2
    have_ssim = False

    if (
        train_ssim is not None
        and val_ssim is not None
        and len(train_ssim) == len(train_losses)
        and len(val_ssim) == len(train_losses)
    ):
        ax_ssim = ax1.twinx()
        ln3 = ax_ssim.plot(
            epochs, train_ssim, label="Train SSIM", color="#2ca02c",
            linewidth=1.5, linestyle="--",
        )
        ln4 = ax_ssim.plot(
            epochs, val_ssim, label="Val SSIM", color="#d62728",
            linewidth=1.5, linestyle="--",
        )
        ax_ssim.set_ylabel("SSIM")
        ax_ssim.set_ylim(0.0, 1.0)
        lns += ln3 + ln4
        have_ssim = True

    show_lr = lr_hist is not None and len(lr_hist) == len(train_losses)
    if show_lr:
        ax_lr = ax1.twinx()
        if have_ssim:
            ax_lr.spines["right"].set_position(("outward", 72))
        ln_lr = ax_lr.plot(
            epochs,
            lr_hist,
            label="LR",
            color="#9467bd",
            linewidth=1.8,
            linestyle="-",
        )
        ax_lr.set_ylabel("LR")
        lr_arr = np.asarray(lr_hist, dtype=float)
        if np.nanmin(lr_arr) > 0:
            ax_lr.set_yscale("log")
        lns += ln_lr

    labs = [ln.get_label() for ln in lns]
    ax1.legend(lns, labs, loc="center right", fontsize=8)
    parts = ["Loss"]
    if have_ssim:
        parts.append("SSIM")
    if show_lr:
        parts.append("LR")
    ax1.set_title(" · ".join(parts) + " — ReduceLROnPlateau (val SSIM)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"loss curves: {save_path}")


def _ssim_gaussian_window(window_size: int, channel: int, device, dtype):
    sigma = 1.5
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g1d = torch.exp(-(coords**2) / (2 * sigma**2))
    g1d = g1d / g1d.sum()
    window_2d = (g1d[:, None] @ g1d[None, :]).unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channel, 1, window_size, window_size).contiguous()


def _ssim_value(img1, img2, window, window_size: int, channel: int, size_average: bool = True):
    c1 = 0.01**2
    c2 = 0.03**2
    pad = window_size // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=channel)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channel)
    mu1_sq, mu2_sq = mu1 * mu1, mu2 * mu2
    mu12 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=channel) - mu12
    ssim_map = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    )
    if size_average:
        return ssim_map.mean()
    return ssim_map.flatten(1).mean(1)


class SSIMLoss(nn.Module):
    def __init__(self, window_size: int = 11, channel: int = 1, size_average: bool = True):
        super().__init__()
        self.window_size = window_size
        self.channel = channel
        self.size_average = size_average
        self.register_buffer(
            "window",
            _ssim_gaussian_window(window_size, channel, torch.device("cpu"), torch.float32),
        )

    def forward(self, img1, img2):
        (_, ch, _, _) = img1.shape
        if ch != self.channel:
            w = _ssim_gaussian_window(self.window_size, ch, img1.device, img1.dtype)
        else:
            w = self.window.to(dtype=img1.dtype, device=img1.device)
        return 1.0 - _ssim_value(img1, img2, w, self.window_size, ch, self.size_average)


def _accumulate_mean_ssim(ssim_module, outputs, targets, weight_sum, ssim_weighted_sum, bsz):
    with torch.no_grad():
        one_minus_ssim = ssim_module(outputs, targets).item()
        mean_ssim_batch = 1.0 - one_minus_ssim
        ssim_weighted_sum += mean_ssim_batch * bsz
        weight_sum += bsz
    return weight_sum, ssim_weighted_sum


def main():
    data_path = "./PAI_DataZZZ/"
    batch_size = 4
    lr = 5e-4
    epochs = 500
    num_record = 100
    ssim_window = 24
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    dataset = PAIDataset(data_path)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    model = UNet(n_channels=1, n_classes=1).to(device)
    _ssim = SSIMLoss(window_size=ssim_window, channel=1).to(device)
    _huber = nn.HuberLoss(delta=1.0, reduction="mean")
    criterion = lambda p, t: _huber(p, t) + 0.5 * _ssim(p, t)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.8, patience=20
    )

    print("train start, plateau on val SSIM")
    time_start = time.time()
    train_losses, val_losses = [], []
    train_ssim_hist, val_ssim_hist = [], []
    lr_hist = []
    best_val_ssim = float("-inf")
    best_epoch = -1

    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0
        tr_w, tr_ssim_acc = 0, 0.0
        for i, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            bsz = inputs.size(0)
            tr_w, tr_ssim_acc = _accumulate_mean_ssim(
                _ssim, outputs, targets, tr_w, tr_ssim_acc, bsz
            )

        model.eval()
        val_loss = 0.0
        va_w, va_ssim_acc = 0, 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                v_loss = criterion(outputs, targets)
                val_loss += v_loss.item()
                bsz = inputs.size(0)
                va_w, va_ssim_acc = _accumulate_mean_ssim(
                    _ssim, outputs, targets, va_w, va_ssim_acc, bsz
                )

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        avg_train_ssim = tr_ssim_acc / max(tr_w, 1)
        avg_val_ssim = va_ssim_acc / max(va_w, 1)
        train_losses.append(avg_train)
        val_losses.append(avg_val)
        train_ssim_hist.append(avg_train_ssim)
        val_ssim_hist.append(avg_val_ssim)

        scheduler.step(avg_val_ssim)

        cur_lr = optimizer.param_groups[0]["lr"]
        lr_hist.append(cur_lr)
        run_suffix = f"lr{cur_lr:.1e}_{RUN_CUSTOM}"
        epoch_time = time.time() - epoch_start
        print(
            f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train:.6f} | Val Loss: {avg_val:.6f} | "
            f"Train SSIM: {avg_train_ssim:.6f} | Val SSIM: {avg_val_ssim:.6f} | LR: {cur_lr:.2e} | "
            f"time: {epoch_time:.2f}s"
        )

        if avg_val_ssim > best_val_ssim:
            best_val_ssim = avg_val_ssim
            best_epoch = epoch
            best_ckpt = os.path.join(RESULTS_DIR, "best_unet.pth")
            torch.save(model.state_dict(), best_ckpt)
            print(f"best val SSIM {avg_val_ssim:.6f}")

        if (epoch + 1) % num_record == 0:
            plot_results(
                inputs,
                targets,
                outputs,
                epoch,
                save_path=os.path.join(
                    RESULTS_DIR,
                    f"pred_ep{epoch + 1:04d}_{run_suffix}.png",
                ),
            )
            plot_loss_curves(
                train_losses,
                val_losses,
                save_path=os.path.join(
                    RESULTS_DIR,
                    f"loss_curves_ep{epoch + 1:04d}_{run_suffix}.png",
                ),
                train_ssim=train_ssim_hist,
                val_ssim=val_ssim_hist,
                lr_hist=lr_hist,
            )
            diag_ckpt = os.path.join(
                RESULTS_DIR,
                f"unet_ep{epoch + 1:04d}_{run_suffix}.pth",
            )
            torch.save(model.state_dict(), diag_ckpt)
            print(f"checkpoint with plots: {diag_ckpt}")

    plot_loss_curves(
        train_losses,
        val_losses,
        save_path=os.path.join(RESULTS_DIR, f"loss_curves_{run_suffix}.png"),
        train_ssim=train_ssim_hist,
        val_ssim=val_ssim_hist,
        lr_hist=lr_hist,
    )
    diag_ckpt_final = os.path.join(
        RESULTS_DIR, f"unet_plot_final_{run_suffix}.pth"
    )
    torch.save(model.state_dict(), diag_ckpt_final)
    print(f"final plot ckpt: {diag_ckpt_final}")

    last_ckpt = os.path.join(RESULTS_DIR, f"last_unet_{run_suffix}.pth")
    torch.save(model.state_dict(), last_ckpt)
    print(f"last: {last_ckpt}")
    if best_epoch >= 0:
        print(
            f"best val SSIM epoch {best_epoch + 1}, val_ssim={best_val_ssim:.6f} "
            f"{os.path.join(RESULTS_DIR, 'best_unet.pth')}"
        )

    time_end = time.time()
    print(f"wall {time_end - time_start:.2f}s")
    print(f"per epoch {(time_end - time_start) / epochs:.2f}s")


if __name__ == "__main__":
    main()
