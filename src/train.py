"""Refinement training, then autoregressive next-frame training."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.model import NextFramePredictor


class FrameDataset(Dataset):
    def __init__(self, phantoms, landweber):
        self.phantoms = torch.from_numpy(np.asarray(phantoms, dtype=np.float32))
        self.landweber = torch.from_numpy(np.asarray(landweber, dtype=np.float32))

    def __len__(self):
        return self.phantoms.shape[0]

    def __getitem__(self, index):
        return {
            "phantom": self.phantoms[index].unsqueeze(1),
            "rec": self.landweber[index].unsqueeze(1),
        }


def _refinement_lr(epoch, total, warmup, max_lr, min_lr):
    if epoch < warmup:
        return max_lr * (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def _prediction_lr(epoch, total, warmup, max_lr, min_lr):
    if epoch < warmup:
        return max_lr
    progress = (epoch - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def _groundtruth_ratio(epoch):
    # Paper schedule compressed by about 5: full ground truth, linear decay, then 0.2.
    if epoch < 2:
        return 1.0
    if epoch < 8:
        return 1.0 - (epoch - 2) / 7.5
    return 0.2


def _rollout_cap(epoch):
    if epoch < 6:
        return 1
    if epoch < 14:
        return 2
    return None


def _teacher_forcing(epoch):
    tf_end = 17
    if epoch < tf_end:
        return max(0.0, 0.9 * (1.0 - epoch / tf_end))
    return 0.0


def _solver_context_prob(epoch):
    """Chance that the predictor is conditioned on a reconstruction, not the refiner.

    Rollout and L1-TCR feed Landweber and FISTA images. A predictor trained only on
    the refinement network's output can fit that loss and still emit a blank prior.
    """
    return min(0.5, epoch / 10.0)


def _set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def _new_model(device, backbone):
    return NextFramePredictor(backbone=backbone).to(device)


def _with_aux(model, loss):
    aux = getattr(model, "aux_loss", None)
    if isinstance(aux, torch.Tensor) and aux.requires_grad:
        return loss + 0.01 * aux
    return loss


def _run_refinement_epoch(model, loader, optimizer, device, gt_ratio):
    model.train()
    criterion = torch.nn.MSELoss()
    total = 0.0
    for batch in loader:
        gt = batch["phantom"].to(device)
        rec = batch["rec"].to(device)
        if torch.rand(()).item() < gt_ratio:
            context = gt[:, :2]
        else:
            context = rec[:, :2]
        optimizer.zero_grad(set_to_none=True)
        out = model(context)
        loss = 0.5 * (criterion(out[:, 0], gt[:, 0]) + criterion(out[:, 1], gt[:, 1]))
        loss = _with_aux(model, loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.detach())
    return total / max(len(loader), 1)


def _run_prediction_epoch(model_pred, model_refine, loader, optimizer, device, epoch, n_frames):
    model_pred.train()
    model_refine.eval()
    criterion = torch.nn.MSELoss()
    cap = _rollout_cap(epoch)
    remaining = n_frames - 3
    probability = min(1.0, epoch / 6.0)
    teacher = _teacher_forcing(epoch)
    solver_prob = _solver_context_prob(epoch)
    total = 0.0
    for batch in loader:
        gt = batch["phantom"].to(device)
        rec = batch["rec"].to(device)
        use_gt = torch.rand(()).item() < 0.2
        source = gt if use_gt else rec
        if torch.rand(()).item() < solver_prob:
            context = source[:, :2]
        else:
            with torch.no_grad():
                context = model_refine(source[:, :2])[:, :2]
        extra = min(remaining, cap) if cap is not None else remaining
        if torch.rand(()).item() >= probability:
            extra = 0
        divisor = extra + 1
        batch_loss = 0.0
        target = 2
        for step in range(extra + 1):
            optimizer.zero_grad(set_to_none=True)
            pred = model_pred(context)[:, -1]
            loss = criterion(pred, gt[:, target])
            loss = _with_aux(model_pred, loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_pred.parameters(), 1.0)
            optimizer.step()
            batch_loss += float(loss.detach()) / divisor
            if torch.rand(()).item() < teacher:
                nxt = gt[:, target]
            else:
                nxt = pred.detach()
            context = torch.cat((context, nxt.unsqueeze(1)), dim=1)
            target += 1
            if step == extra:
                break
        total += batch_loss
    return total / max(len(loader), 1), probability, teacher, solver_prob


@torch.no_grad()
def _landweber_rollout_report(model, loader, device, n_frames):
    """MSE of a rollout that starts from Landweber, on one training batch."""
    model.eval()
    batch = next(iter(loader))
    gt = batch["phantom"].to(device)
    context = batch["rec"].to(device)[:, :2]
    predicted = []
    for _ in range(n_frames - 2):
        nxt = model(context)[:, -1]
        predicted.append(nxt)
        context = torch.cat((context, nxt.unsqueeze(1)), dim=1)
    frames = torch.stack(predicted, dim=1)
    mse = float(torch.nn.functional.mse_loss(frames, gt[:, 2:]))
    return mse, float(frames.mean()), float(gt[:, 2:].mean())


def train_models(phantoms, landweber, device, epochs=20, batch_size=4, seed=42, backbone="transformer"):
    """Train the refinement network, then a separate prediction network."""
    loader = DataLoader(
        FrameDataset(phantoms, landweber),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    n_frames = phantoms.shape[1]
    torch.manual_seed(seed)
    print(f"backbone={backbone}", flush=True)
    model_refine = _new_model(device, backbone)
    optimizer = torch.optim.AdamW(model_refine.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=1e-2)
    refine_loss = []
    for epoch in range(epochs):
        lr = _refinement_lr(epoch, epochs, warmup=2, max_lr=1e-4, min_lr=1e-6)
        _set_lr(optimizer, lr)
        loss = _run_refinement_epoch(model_refine, loader, optimizer, device, _groundtruth_ratio(epoch))
        refine_loss.append(loss)
        print(
            f"[refine {epoch + 1}/{epochs}] loss={loss:.6f} gt_ratio={_groundtruth_ratio(epoch):.2f} lr={lr:.2e}",
            flush=True,
        )
        if not np.isfinite(loss):
            raise RuntimeError("Refinement loss is not finite.")

    for parameter in model_refine.parameters():
        parameter.requires_grad_(False)
    model_refine.eval()

    model_pred = _new_model(device, backbone)
    optimizer = torch.optim.AdamW(model_pred.parameters(), lr=3e-5, betas=(0.9, 0.95), weight_decay=1e-2)
    pred_loss = []
    for epoch in range(epochs):
        lr = _prediction_lr(epoch, epochs, warmup=8, max_lr=3e-5, min_lr=1e-6)
        _set_lr(optimizer, lr)
        loss, probability, teacher, solver_prob = _run_prediction_epoch(
            model_pred, model_refine, loader, optimizer, device, epoch, n_frames
        )
        pred_loss.append(loss)
        print(
            f"[predict {epoch + 1}/{epochs}] loss={loss:.6f} rollout_prob={probability:.2f} "
            f"tf={teacher:.2f} solver_ctx={solver_prob:.2f} lr={lr:.2e}",
            flush=True,
        )
        if not np.isfinite(loss):
            raise RuntimeError("Prediction loss is not finite.")
    rollout_mse, rollout_mean, target_mean = _landweber_rollout_report(
        model_pred, loader, device, n_frames
    )
    print(
        f"[landweber rollout] mse={rollout_mse:.4f} pred_mean={rollout_mean:.4f} "
        f"gt_mean={target_mean:.4f}",
        flush=True,
    )
    if rollout_mean < 0.25 * target_mean:
        print(
            "[landweber rollout] predictions are much darker than the phantoms. "
            "The prior is at risk of being ignored by FISTA.",
            flush=True,
        )
    return model_refine, model_pred, {"refine": refine_loss, "predict": pred_loss}
