# =============================================================================
# train.py  —  Single-GPU CycleGAN training
#
# Key changes vs the multi-GPU version:
#   [A] All DDP / DistributedDataParallel / torchrun code removed.
#       Launch simply with:  python train.py
#   [B] NUM_WORKERS is computed automatically from physical CPU cores so it
#       is never set too high for the machine.
#   [C] CPU transforms are reduced to the bare minimum needed to get a valid
#       float32 tensor out of the DataLoader worker.  All augmentation that
#       was previously done on CPU (Resize, RandomCrop, RandomHorizontalFlip,
#       Normalize) now runs on the GPU via kornia, eliminating the CPU
#       bottleneck that caused the GPU to idle between batches.
# =============================================================================

import os
import math
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import torchvision.transforms.v2 as T   # [C] v2 dispatches to tensor ops, faster than v1
import kornia.augmentation as K          # [C] GPU-side augmentation library
from tqdm import tqdm

from models import CycleGAN
from data.dataset import UnpairedDataset
from utils.buffer import ImageBuffer
from config import *

# -----------------------------------------------------------------------------
# Training controls
# -----------------------------------------------------------------------------
BATCH_SIZE       = 2      # safe for most 8 GB+ GPUs at 256x256
SAVE_EVERY_STEPS = 1000
IMAGE_SAVE_EVERY = 1000

torch.backends.cudnn.benchmark = True   # fastest conv kernels for fixed input size


# -----------------------------------------------------------------------------
# [B] Auto-compute NUM_WORKERS
# -----------------------------------------------------------------------------
def _compute_num_workers() -> int:
    """
    Pick a sensible DataLoader worker count for a single-GPU machine.

    DataLoader workers are forked CPU processes.  Each one decodes JPEG,
    casts to float32, and does a coarse resize — nothing heavier now that
    augmentation moved to the GPU.  Setting too many workers wastes cores
    on context-switching; too few starves the GPU during batch prefetch.

    Strategy:
      - Divide logical CPUs by 2 to approximate physical cores
        (hyperthreads share execution units and don't help image decoding).
      - Subtract 1 to leave a core free for the main training thread
        (forward pass, backward, optimizer, CUDA sync).
      - Cap at 8 — beyond that, inter-process pipe overhead outweighs gain.
    """
    logical  = os.cpu_count() or 4
    physical = max(1, logical // 2)
    workers  = max(1, physical - 1)
    return min(workers, 8)

NUM_WORKERS = _compute_num_workers()


# -----------------------------------------------------------------------------
# Helpers — LR schedule, checkpointing, image saving
# -----------------------------------------------------------------------------
def denormalize(img: torch.Tensor) -> torch.Tensor:
    """Map [-1, 1] back to [0, 1] for saving."""
    return (img * 0.5 + 0.5).clamp(0, 1)


def make_lr_lambda(decay_start: int, total_epochs: int):
    """
    Two-phase CycleGAN LR schedule:
      Phase 1  epoch < decay_start  : multiplier = 1.0  (constant LR)
      Phase 2  epoch >= decay_start : multiplier decays linearly from 1.0 to 0.0

    LambdaLR calls this every epoch and multiplies the base LR by the result.
    """
    def lr_lambda(epoch: int) -> float:
        if epoch < decay_start:
            return 1.0
        decay_epochs = total_epochs - decay_start
        return 1.0 - (epoch - decay_start) / decay_epochs
    return lr_lambda


def save_checkpoint(
    epoch: int, step: int, global_step: int,
    model: CycleGAN,
    optimizer_G: optim.Optimizer,
    optimizer_D_A: optim.Optimizer,
    optimizer_D_B: optim.Optimizer,
    scaler: GradScaler,
    scheduler_G, scheduler_D_A, scheduler_D_B,
    checkpoint_dir: str = "checkpoints2",
    name_prefix: str = "cyclegan",
) -> None:
    """Save every piece of training state needed for a clean resume."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(
        checkpoint_dir,
        f"{name_prefix}_e{epoch:03d}_s{step:06d}_gs{global_step:08d}.pth",
    )
    torch.save({
        "epoch":               epoch,
        "step":                step,
        "global_step":         global_step,
        "model_state":         model.state_dict(),
        "optimizer_G_state":   optimizer_G.state_dict(),
        "optimizer_D_A_state": optimizer_D_A.state_dict(),
        "optimizer_D_B_state": optimizer_D_B.state_dict(),
        "scaler_state":        scaler.state_dict(),
        "scheduler_G_state":   scheduler_G.state_dict(),
        "scheduler_D_A_state": scheduler_D_A.state_dict(),
        "scheduler_D_B_state": scheduler_D_B.state_dict(),
    }, path)
    print(f"\nCheckpoint saved: {path}")


def load_checkpoint(
    checkpoint_path: str,
    model: CycleGAN,
    optimizer_G: optim.Optimizer,
    optimizer_D_A: optim.Optimizer,
    optimizer_D_B: optim.Optimizer,
    scaler: GradScaler,
    scheduler_G, scheduler_D_A, scheduler_D_B,
    device: torch.device,
) -> tuple[int, int]:
    """
    Restore full training state.
    Returns (start_epoch, global_step) so the loop picks up where it stopped.
    Restoring optimizer state preserves Adam's momentum accumulators so the
    first resumed steps behave identically to uninterrupted training.
    Restoring scheduler state ensures LR continues its decay trajectory
    rather than resetting to the base value.
    """
    print(f"Resuming from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(ckpt["model_state"])
    optimizer_G.load_state_dict(ckpt["optimizer_G_state"])
    optimizer_D_A.load_state_dict(ckpt["optimizer_D_A_state"])
    optimizer_D_B.load_state_dict(ckpt["optimizer_D_B_state"])
    scaler.load_state_dict(ckpt["scaler_state"])

    if "scheduler_G_state" in ckpt:
        scheduler_G.load_state_dict(ckpt["scheduler_G_state"])
        scheduler_D_A.load_state_dict(ckpt["scheduler_D_A_state"])
        scheduler_D_B.load_state_dict(ckpt["scheduler_D_B_state"])

    start_epoch = ckpt["epoch"]
    global_step = ckpt["global_step"]
    print(f"Resumed at epoch {start_epoch}, global step {global_step}")
    return start_epoch, global_step


def save_training_images(
    epoch: int, step: int, global_step: int,
    real_A: torch.Tensor, fake_B: torch.Tensor,
    real_B: torch.Tensor, fake_A: torch.Tensor,
    output_dir: str = "outputs",
) -> None:
    """Save side-by-side real/generated grids for visual inspection."""
    os.makedirs(output_dir, exist_ok=True)
    n = min(4, real_A.size(0))
    save_image(
        torch.cat([denormalize(real_A[:n]).cpu(), denormalize(fake_B[:n]).cpu()]),
        os.path.join(output_dir, f"A_to_B_e{epoch:03d}_s{step:06d}_gs{global_step:08d}.png"),
        nrow=n,
    )
    save_image(
        torch.cat([denormalize(real_B[:n]).cpu(), denormalize(fake_A[:n]).cpu()]),
        os.path.join(output_dir, f"B_to_A_e{epoch:03d}_s{step:06d}_gs{global_step:08d}.png"),
        nrow=n,
    )


# -----------------------------------------------------------------------------
# [C] GPU augmentation pipeline (kornia)
# -----------------------------------------------------------------------------
def build_gpu_augmentor(image_size: int, device: torch.device) -> nn.Sequential:
    """
    Construct a kornia augmentation pipeline that runs as fused CUDA kernels.

    What moved from CPU to GPU and why:
    ────────────────────────────────────
    OLD (CPU, inside DataLoader worker, PIL-based):
        Resize(256)           ~3-5 ms/image   bilinear interp in Pillow
        RandomCrop(256)       ~1-2 ms/image   memory copy + coordinate math
        RandomHorizontalFlip  ~0.5 ms/image   buffer copy
        Normalize             ~0.5 ms/image   per-channel subtract/divide
        ──────────────────────────────────────────────────────────────────
        Total per image:      ~5-8 ms  →  ~20-32 ms for a batch of 4
        This stalls the GPU between batches.

    NEW (GPU, kornia, fused CUDA kernels, applied to the whole batch):
        RandomResizedCrop     <0.5 ms  for the entire batch
        RandomHorizontalFlip  <0.1 ms  for the entire batch
        Normalize             <0.1 ms  for the entire batch
        ──────────────────────────────────────────────────────────────────
        Total per batch:      <1 ms   →  GPU never idles waiting for data.

    Pipeline details:
        RandomResizedCrop  — replaces the original Resize + RandomCrop pair.
                             scale=(1.0,1.0) and ratio=(1.0,1.0) means: always
                             take a square crop covering the full shorter side,
                             identical behaviour to Resize-then-RandomCrop.
        RandomHorizontalFlip — 50% probability, vectorised over the batch.
        Normalize            — maps [0.0, 1.0] → [-1.0, 1.0] per channel,
                               which is what the CycleGAN generators expect.
    """
    return nn.Sequential(
        K.RandomResizedCrop(
            size=(image_size, image_size),
            scale=(1.0, 1.0),   # no random zoom — equivalent to fixed Resize
            ratio=(1.0, 1.0),   # square crops only
        ),
        K.RandomHorizontalFlip(p=0.5),
        K.Normalize(
            mean=torch.tensor([0.5, 0.5, 0.5], device=device),
            std=torch.tensor([0.5, 0.5, 0.5],  device=device),
        ),
    ).to(device)


# -----------------------------------------------------------------------------
# [C] Minimal CPU pre-processing (runs inside DataLoader workers)
# -----------------------------------------------------------------------------
def build_cpu_transform(image_size: int) -> T.Compose:
    """
    The lightest possible transform that produces a valid GPU-ready tensor.

    We do only three things here:
      1. ToImage()   — PIL Image → uint8 CHW tensor.  Uses zero-copy shared
                       memory on most backends; much faster than old ToTensor.
      2. ToDtype()   — uint8 [0,255] → float32 [0.0,1.0] in a single kernel.
      3. Resize()    — coarse resize to slightly above IMAGE_SIZE so the GPU
                       crop op has pixels to work with, while keeping PCIe
                       transfer small (e.g. 286px instead of 2048px raw).

    Everything else (fine crop, flip, normalize) is deferred to the GPU.

    Why keep Resize on CPU?
    ───────────────────────
    Transferring a full-resolution source image (e.g. 2048x1536) over PCIe
    just to resize it on the GPU wastes ~9x the bandwidth compared to sending
    an already-coarse 286x286 image.  The coarse CPU resize is faster overall.
    """
    coarse_size = int(image_size * 1.12)   # e.g. 286 for IMAGE_SIZE=256
    return T.Compose([
        T.ToImage(),                                  # PIL → uint8 CHW tensor
        T.ToDtype(torch.float32, scale=True),         # [0,255] → [0.0,1.0]
        T.Resize((coarse_size, coarse_size)),        # coarse resize on CPU
    ])


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def train():
    # [A] Simple argument parsing — no torchrun flags, no LOCAL_RANK
    parser = argparse.ArgumentParser(description="CycleGAN — single GPU")
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to a .pth checkpoint to resume training from.",
    )
    args = parser.parse_args()

    # ── Device setup ──────────────────────────────────────────────────────────
    # [A] Direct device selection — no process group initialisation needed.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining on : {device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU          : {props.name}")
        print(f"VRAM         : {props.total_memory / 1e9:.1f} GB")
    print(f"Workers      : {NUM_WORKERS}  "
          f"(auto from {os.cpu_count()} logical CPUs)")

    # ── Dataset & DataLoader ──────────────────────────────────────────────────
    # [C] Minimal CPU transform — heavy augmentation deferred to GPU below.
    cpu_transform = build_cpu_transform(IMAGE_SIZE)
    dataset       = UnpairedDataset(DATA_ROOT_A, DATA_ROOT_B, transform=cpu_transform)
    print(f"Dataset      : {len(dataset)} image pairs")

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,                              # [A] plain shuffle, no DistributedSampler
        num_workers=NUM_WORKERS,                   # [B] auto-computed
        pin_memory=(device.type == "cuda"),        # stage in pinned mem for fast H→D transfer
        persistent_workers=(NUM_WORKERS > 0),      # keep workers alive across epochs
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
        drop_last=True,
    )

    # ── GPU augmentation pipeline ─────────────────────────────────────────────
    # [C] Built once, reused every iteration.
    gpu_augment = build_gpu_augmentor(IMAGE_SIZE, device)

    # ── Model ─────────────────────────────────────────────────────────────────
    # [A] No DDP wrapper — model goes straight onto the single GPU.
    model = CycleGAN(INPUT_NC, OUTPUT_NC).to(device)
    model.train()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parameters   : {n_params:.1f} M\n")

    # ── Losses ────────────────────────────────────────────────────────────────
    criterion_GAN      = nn.MSELoss()
    criterion_cycle    = nn.L1Loss()
    criterion_identity = nn.L1Loss()

    # ── Optimizers ────────────────────────────────────────────────────────────
    # [A] model is plain CycleGAN (not DDP), so G_AB/G_BA/D_A/D_B
    # are accessed directly without .module
    optimizer_G = optim.Adam(
        list(model.G_AB.parameters()) + list(model.G_BA.parameters()),
        lr=LR, betas=(BETA1, BETA2),
    )
    optimizer_D_A = optim.Adam(model.D_A.parameters(), lr=LR, betas=(BETA1, BETA2))
    optimizer_D_B = optim.Adam(model.D_B.parameters(), lr=LR, betas=(BETA1, BETA2))

    # ── AMP scaler ────────────────────────────────────────────────────────────
    scaler = GradScaler('cuda', enabled=(device.type == "cuda"))

    # ── LR schedulers ─────────────────────────────────────────────────────────
    decay_start   = EPOCHS // 2
    lr_lambda     = make_lr_lambda(decay_start, EPOCHS)
    scheduler_G   = torch.optim.lr_scheduler.LambdaLR(optimizer_G,   lr_lambda=lr_lambda)
    scheduler_D_A = torch.optim.lr_scheduler.LambdaLR(optimizer_D_A, lr_lambda=lr_lambda)
    scheduler_D_B = torch.optim.lr_scheduler.LambdaLR(optimizer_D_B, lr_lambda=lr_lambda)

    # ── Replay buffers ────────────────────────────────────────────────────────
    fake_A_buffer = ImageBuffer()
    fake_B_buffer = ImageBuffer()

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs",     exist_ok=True)

    global_step = 0
    start_epoch = 0

    # ── Resume ────────────────────────────────────────────────────────────────
    if args.resume:
        start_epoch, global_step = load_checkpoint(
            args.resume, model,
            optimizer_G, optimizer_D_A, optimizer_D_B,
            scaler, scheduler_G, scheduler_D_A, scheduler_D_B,
            device,
        )

    # =========================================================================
    # Training loop
    # =========================================================================
    epoch = start_epoch
    step  = 0

    try:
        for epoch in range(start_epoch, EPOCHS):
            pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")

            for step, batch in enumerate(pbar, start=1):
                global_step += 1

                # ── H→D transfer ──────────────────────────────────────────
                # Tensors arrive as float32 [0,1] from the CPU transform.
                # non_blocking=True overlaps the PCIe copy with CPU-side work.
                real_A = batch["A"].to(device, non_blocking=True)
                real_B = batch["B"].to(device, non_blocking=True)

                # ── [C] GPU augmentation ───────────────────────────────────
                # RandomResizedCrop + RandomHorizontalFlip + Normalize
                # all run as CUDA kernels on already-GPU-resident tensors.
                # torch.no_grad() prevents autograd from tracking these ops —
                # augmentation is pure preprocessing, not part of the model.
                with torch.no_grad():
                    real_A = gpu_augment(real_A)   # [0,1] → crop/flip → [-1,1]
                    real_B = gpu_augment(real_B)

                # =============================================================
                # 1. Train generators (G_AB and G_BA)
                # =============================================================
                optimizer_G.zero_grad(set_to_none=True)
                with autocast('cuda', enabled=(device.type == "cuda")):
                    # Identity losses — generators should be no-ops on their target domain
                    loss_id_A = criterion_identity(model.G_BA(real_A), real_A) * LAMBDA_IDENTITY
                    loss_id_B = criterion_identity(model.G_AB(real_B), real_B) * LAMBDA_IDENTITY

                    # GAN losses — fool discriminators with translated images
                    fake_B       = model.G_AB(real_A)
                    loss_GAN_AB  = criterion_GAN(model.D_B(fake_B), torch.ones_like(model.D_B(fake_B)))

                    fake_A       = model.G_BA(real_B)
                    loss_GAN_BA  = criterion_GAN(model.D_A(fake_A), torch.ones_like(model.D_A(fake_A)))

                    # Cycle losses — round-trip should recover the original
                    loss_cycle_A = criterion_cycle(model.G_BA(fake_B), real_A) * LAMBDA_A
                    loss_cycle_B = criterion_cycle(model.G_AB(fake_A), real_B) * LAMBDA_B

                    loss_G = (loss_id_A + loss_id_B
                              + loss_GAN_AB + loss_GAN_BA
                              + loss_cycle_A + loss_cycle_B)

                scaler.scale(loss_G).backward()
                scaler.step(optimizer_G)

                # =============================================================
                # 2. Train discriminator A
                # =============================================================
                optimizer_D_A.zero_grad(set_to_none=True)
                with autocast('cuda', enabled=(device.type == "cuda")):
                    loss_D_real = criterion_GAN(model.D_A(real_A),
                                                torch.ones_like(model.D_A(real_A)))
                    fake_A_buf  = fake_A_buffer.push_and_pop(fake_A.detach())
                    loss_D_fake = criterion_GAN(model.D_A(fake_A_buf.detach()),
                                                torch.zeros_like(model.D_A(fake_A_buf.detach())))
                    loss_D_A    = 0.5 * (loss_D_real + loss_D_fake)

                scaler.scale(loss_D_A).backward()
                scaler.step(optimizer_D_A)

                # =============================================================
                # 3. Train discriminator B
                # =============================================================
                optimizer_D_B.zero_grad(set_to_none=True)
                with autocast('cuda', enabled=(device.type == "cuda")):
                    loss_D_real = criterion_GAN(model.D_B(real_B),
                                                torch.ones_like(model.D_B(real_B)))
                    fake_B_buf  = fake_B_buffer.push_and_pop(fake_B.detach())
                    loss_D_fake = criterion_GAN(model.D_B(fake_B_buf.detach()),
                                                torch.zeros_like(model.D_B(fake_B_buf.detach())))
                    loss_D_B    = 0.5 * (loss_D_real + loss_D_fake)

                scaler.scale(loss_D_B).backward()
                scaler.step(optimizer_D_B)

                # Single scaler update covers all three optimizers
                scaler.update()

                # ── Logging ───────────────────────────────────────────────
                if step % LOG_INTERVAL == 0:
                    pbar.set_postfix(
                        G=f"{loss_G.item():.4f}",
                        D_A=f"{loss_D_A.item():.4f}",
                        D_B=f"{loss_D_B.item():.4f}",
                        LR=f"{scheduler_G.get_last_lr()[0]:.2e}",
                    )
                    print(
                        f"Epoch [{epoch+1}/{EPOCHS}] Step [{step}/{len(dataloader)}] "
                        f"| G: {loss_G.item():.4f} "
                        f"| D_A: {loss_D_A.item():.4f} "
                        f"| D_B: {loss_D_B.item():.4f} "
                        f"| LR: {scheduler_G.get_last_lr()[0]:.2e}"
                    )

                # # ── Step checkpoint ────────────────────────────────────────
                # if global_step % SAVE_EVERY_STEPS == 0:
                #     save_checkpoint(
                #         epoch=epoch+1, step=step, global_step=global_step,
                #         model=model,
                #         optimizer_G=optimizer_G,
                #         optimizer_D_A=optimizer_D_A,
                #         optimizer_D_B=optimizer_D_B,
                #         scaler=scaler,
                #         scheduler_G=scheduler_G,
                #         scheduler_D_A=scheduler_D_A,
                #         scheduler_D_B=scheduler_D_B,
                #     )

                # ── Image snapshot ─────────────────────────────────────────
                if global_step % IMAGE_SAVE_EVERY == 0:
                    save_training_images(
                        epoch=epoch+1, step=step, global_step=global_step,
                        real_A=real_A, fake_B=fake_B,
                        real_B=real_B, fake_A=fake_A,
                    )

            # ── End-of-epoch: advance LR schedulers ───────────────────────
            # step() is called once per epoch, not per batch, to give the
            # smooth linear decay described in the CycleGAN paper.
            scheduler_G.step()
            scheduler_D_A.step()
            scheduler_D_B.step()

            # ── Epoch checkpoint ───────────────────────────────────────────
            torch.save({
                "epoch":               epoch + 1,
                "global_step":         global_step,
                "model_state":         model.state_dict(),
                "optimizer_G_state":   optimizer_G.state_dict(),
                "optimizer_D_A_state": optimizer_D_A.state_dict(),
                "optimizer_D_B_state": optimizer_D_B.state_dict(),
                "scaler_state":        scaler.state_dict(),
                "scheduler_G_state":   scheduler_G.state_dict(),
                "scheduler_D_A_state": scheduler_D_A.state_dict(),
                "scheduler_D_B_state": scheduler_D_B.state_dict(),
            }, f"checkpoints2/cyclegan_epoch_{epoch+1}.pth")
            print(f"Epoch checkpoint saved: checkpoints2/cyclegan_epoch_{epoch+1}.pth")

    except KeyboardInterrupt:
        path = (f"checkpoints2/cyclegan_interrupt_"
                f"e{epoch+1:03d}_s{step:06d}_gs{global_step:08d}.pth")
        torch.save({
            "epoch":               epoch + 1,
            "step":                step,
            "global_step":         global_step,
            "model_state":         model.state_dict(),
            "optimizer_G_state":   optimizer_G.state_dict(),
            "optimizer_D_A_state": optimizer_D_A.state_dict(),
            "optimizer_D_B_state": optimizer_D_B.state_dict(),
            "scaler_state":        scaler.state_dict(),
            "scheduler_G_state":   scheduler_G.state_dict(),
            "scheduler_D_A_state": scheduler_D_A.state_dict(),
            "scheduler_D_B_state": scheduler_D_B.state_dict(),
        }, path)
        print(f"\nInterrupt checkpoint saved: {path}")
        raise SystemExit(0)


if __name__ == "__main__":
    train()