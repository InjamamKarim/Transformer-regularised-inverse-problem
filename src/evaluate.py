"""Autoregressive rollout, validation of the two L1 parameters, and test metrics."""

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.radon import equispaced_angles, interleaved_angles
from src.reconstruct import fista, landweber, weak_quadratic


def _as_torch(array, device):
    return torch.from_numpy(np.asarray(array, dtype=np.float32)).to(device)


def _relative_l2(reco, target):
    residual = torch.linalg.vector_norm((reco - target).flatten(1), dim=1)
    scale = torch.linalg.vector_norm(target.flatten(1), dim=1).clamp_min(1e-8)
    return float((residual / scale).mean())


@torch.no_grad()
def rollout_prediction(model, first_two, n_frames):
    """Roll the prediction network out from two frames. Those two frames stay the inputs."""
    model.eval()
    context = first_two.unsqueeze(2)
    frames = [first_two[:, 0], first_two[:, 1]]
    for _ in range(n_frames - 2):
        nxt = model(context)[:, -1]
        frames.append(nxt[:, 0])
        context = torch.cat((context, nxt.unsqueeze(1)), dim=1)
    return torch.stack(frames, dim=1)


@torch.no_grad()
def reconstruct_l1_tcr(
    model_refine,
    model_pred,
    bank,
    landweber_frames,
    sino_init,
    sino_dyn,
    alpha_init,
    alpha_dyn,
    n_angles_init,
    n_angles_dyn,
    fista_iters,
):
    """Algorithm 3: refine the first two frames, then predict and solve one frame at a time."""
    model_refine.eval()
    model_pred.eval()
    n_frames = sino_dyn.shape[1] + 2
    refined = model_refine(landweber_frames.unsqueeze(2))
    op_init = bank.get(equispaced_angles(n_angles_init))
    recs = []
    priors = []
    for time in range(2):
        prior = refined[:, time, 0]
        priors.append(prior)
        recs.append(fista(op_init, sino_init[:, time], prior, alpha_init, fista_iters))
    n_dynamic = n_frames - 2
    for time in range(2, n_frames):
        context = torch.stack(recs, dim=1).unsqueeze(2)
        prior = model_pred(context)[:, -1, 0]
        priors.append(prior)
        op = bank.get(interleaved_angles(time, n_angles_dyn, n_dynamic))
        recs.append(fista(op, sino_dyn[:, time - 2], prior, alpha_dyn, fista_iters))
    return torch.stack(recs, dim=1), torch.stack(priors, dim=1)


def _solve_frame(mode, op, measurement, prior, alpha, fista_iters, phi, gamma, phi_norm_sq):
    if mode == "weak":
        return weak_quadratic(
            op, measurement, prior, phi, gamma, fista_iters, phi_norm_sq=phi_norm_sq
        )
    if mode == "hybrid":
        return fista(
            op,
            measurement,
            prior,
            alpha,
            fista_iters,
            phi=phi,
            gamma=gamma,
            phi_norm_sq=phi_norm_sq,
        )
    return fista(op, measurement, prior, alpha, fista_iters)


@torch.no_grad()
def reconstruct_weak_tcr(
    model_refine,
    model_pred,
    bank,
    landweber_frames,
    sino_init,
    sino_dyn,
    alpha_init,
    alpha_dyn,
    n_angles_init,
    n_angles_dyn,
    fista_iters,
    mode="l1",
    phi=None,
    gamma_init=0.0,
    gamma_dyn=0.0,
    phi_norm_sq=None,
):
    """Algorithm 3 with an optional weak causal penalty in the per-frame solve."""
    model_refine.eval()
    model_pred.eval()
    n_frames = sino_dyn.shape[1] + 2
    refined = model_refine(landweber_frames.unsqueeze(2))
    op_init = bank.get(equispaced_angles(n_angles_init))
    recs = []
    priors = []
    for time in range(2):
        prior = refined[:, time, 0]
        priors.append(prior)
        recs.append(
            _solve_frame(
                mode,
                op_init,
                sino_init[:, time],
                prior,
                alpha_init,
                fista_iters,
                phi,
                gamma_init,
                phi_norm_sq,
            )
        )
    n_dynamic = n_frames - 2
    for time in range(2, n_frames):
        context = torch.stack(recs, dim=1).unsqueeze(2)
        prior = model_pred(context)[:, -1, 0]
        priors.append(prior)
        op = bank.get(interleaved_angles(time, n_angles_dyn, n_dynamic))
        recs.append(
            _solve_frame(
                mode,
                op,
                sino_dyn[:, time - 2],
                prior,
                alpha_dyn,
                fista_iters,
                phi,
                gamma_dyn,
                phi_norm_sq,
            )
        )
    return torch.stack(recs, dim=1), torch.stack(priors, dim=1)


def sparse_landweber(bank, sino_init, sino_dyn, n_angles_init, n_angles_dyn, iters):
    """Landweber at every time, using the angles that were actually measured."""
    op_init = bank.get(equispaced_angles(n_angles_init))
    init = []
    for time in range(2):
        init.append(landweber(op_init, sino_init[:, time], iters))
    dynamic = []
    n_dynamic = sino_dyn.shape[1]
    for time in range(n_dynamic):
        op = bank.get(interleaved_angles(time + 2, n_angles_dyn, n_dynamic))
        dynamic.append(landweber(op, sino_dyn[:, time], iters))
    frames = init + dynamic
    return torch.stack(frames, dim=1)


def select_alphas(model_refine, model_pred, bank, data, n_angles_init, n_angles_dyn, fista_iters, grid):
    """Pick one parameter for the first two frames and one for the rest, on the validation split."""
    gt = _as_torch(data["phantoms"], bank.device)
    landweber_frames = _as_torch(data["landweber"], bank.device)
    sino_init = _as_torch(data["sino_init"], bank.device)
    sino_dyn = _as_torch(data["sino_dyn"], bank.device)
    best_init = None
    best_init_error = float("inf")
    print("Validation, initial frames:", flush=True)
    for alpha in grid:
        reco, _ = reconstruct_l1_tcr(
            model_refine,
            model_pred,
            bank,
            landweber_frames,
            sino_init,
            sino_dyn,
            alpha,
            alpha,
            n_angles_init,
            n_angles_dyn,
            fista_iters,
        )
        error = _relative_l2(reco[:, :2], gt[:, :2])
        print(f"  alpha_init={alpha:.4f} relative_l2={error:.4f}", flush=True)
        if error < best_init_error:
            best_init = float(alpha)
            best_init_error = error

    best_dyn = None
    best_dyn_error = float("inf")
    print("Validation, later frames:", flush=True)
    for alpha in grid:
        reco, _ = reconstruct_l1_tcr(
            model_refine,
            model_pred,
            bank,
            landweber_frames,
            sino_init,
            sino_dyn,
            best_init,
            alpha,
            n_angles_init,
            n_angles_dyn,
            fista_iters,
        )
        error = _relative_l2(reco, gt)
        print(f"  alpha_dyn={alpha:.4f} relative_l2={error:.4f}", flush=True)
        if error < best_dyn_error:
            best_dyn = float(alpha)
            best_dyn_error = error
    return best_init, best_dyn, best_init_error, best_dyn_error


def _pair_scores(gt, reco):
    per_psnr = []
    per_ssim = []
    last_psnr = []
    last_ssim = []
    gt_np = gt.detach().cpu().numpy()
    reco_np = reco.detach().cpu().numpy()
    for sample in range(gt_np.shape[0]):
        psnr_frames = []
        ssim_frames = []
        for time in range(gt_np.shape[1]):
            truth = gt_np[sample, time]
            estimate = reco_np[sample, time]
            psnr_frames.append(peak_signal_noise_ratio(truth, estimate, data_range=1.0))
            ssim_frames.append(structural_similarity(truth, estimate, data_range=1.0))
        per_psnr.append(float(np.mean(psnr_frames)))
        per_ssim.append(float(np.mean(ssim_frames)))
        last_psnr.append(psnr_frames[-1])
        last_ssim.append(ssim_frames[-1])
    return {
        "psnr_all": (float(np.mean(per_psnr)), float(np.std(per_psnr))),
        "ssim_all": (float(np.mean(per_ssim)), float(np.std(per_ssim))),
        "psnr_last": (float(np.mean(last_psnr)), float(np.std(last_psnr))),
        "ssim_last": (float(np.mean(last_ssim)), float(np.std(last_ssim))),
    }


def evaluate_split(
    model_refine,
    model_pred,
    bank,
    data,
    alpha_init,
    alpha_dyn,
    n_angles_init,
    n_angles_dyn,
    fista_iters,
    landweber_iters,
):
    gt = _as_torch(data["phantoms"], bank.device)
    landweber_frames = _as_torch(data["landweber"], bank.device)
    sino_init = _as_torch(data["sino_init"], bank.device)
    sino_dyn = _as_torch(data["sino_dyn"], bank.device)
    n_frames = gt.shape[1]
    n_dynamic = n_frames - 2
    rollout = rollout_prediction(model_pred, landweber_frames, n_frames)
    tcr, priors = reconstruct_l1_tcr(
        model_refine,
        model_pred,
        bank,
        landweber_frames,
        sino_init,
        sino_dyn,
        alpha_init,
        alpha_dyn,
        n_angles_init,
        n_angles_dyn,
        fista_iters,
    )
    classical = sparse_landweber(bank, sino_init, sino_dyn, n_angles_init, n_angles_dyn, landweber_iters)
    sparse_angles = [
        (time, interleaved_angles(time, n_angles_dyn, n_dynamic)) for time in range(2, n_frames)
    ]
    sparse_sino = sino_dyn
    # Residuals are indexed by absolute time in ``frames`` and by dynamic time in the sinogram.
    def residual(frames):
        values = []
        for local, (time, angles) in enumerate(sparse_angles):
            op = bank.get(angles)
            diff = op.forward(frames[:, time]) - sparse_sino[:, local]
            values.append(torch.linalg.vector_norm(diff.flatten(1), dim=1))
        return float(torch.cat(values).mean())

    return {
        "rollout": _pair_scores(gt, rollout),
        "tcr": _pair_scores(gt, tcr),
        "landweber": _pair_scores(gt, classical),
        "residual_rollout": residual(rollout),
        "residual_prior": residual(priors),
        "residual_tcr": residual(tcr),
        "images": {
            "gt": gt.detach().cpu().numpy(),
            "tcr": tcr.detach().cpu().numpy(),
            "prior": priors.detach().cpu().numpy(),
            "rollout": rollout.detach().cpu().numpy(),
        },
    }


def save_figure(images, path, n_show=6):
    import sys
    import matplotlib

    # A notebook that already selected a backend should keep it. The script has not
    # imported pyplot yet, so it can render without a display.
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_show = min(n_show, images["gt"].shape[0])
    rows = (
        ("Ground truth", images["gt"]),
        ("L1-TCR", images["tcr"]),
        ("TCR prior", images["prior"]),
        ("Pure rollout", images["rollout"]),
    )
    fig, axes = plt.subplots(len(rows), n_show, figsize=(1.7 * n_show, 7.2), squeeze=False)
    for row, (label, volume) in enumerate(rows):
        for col in range(n_show):
            ax = axes[row, col]
            ax.imshow(volume[col, -1], cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"test {col}")
            if col == 0:
                ax.set_ylabel(label)
    fig.suptitle("Last frame: ground truth, L1-TCR, solver prior, pure rollout")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def format_metrics(alpha_init, alpha_dyn, init_error, dyn_error, results, history):
    def line(name, scores):
        psnr_all, psnr_all_std = scores["psnr_all"]
        ssim_all, ssim_all_std = scores["ssim_all"]
        psnr_last, psnr_last_std = scores["psnr_last"]
        ssim_last, ssim_last_std = scores["ssim_last"]
        return (
            f"{name}\n"
            f"  all frames  PSNR {psnr_all:.2f} ± {psnr_all_std:.2f}   "
            f"SSIM {ssim_all:.4f} ± {ssim_all_std:.4f}\n"
            f"  last frame  PSNR {psnr_last:.2f} ± {psnr_last_std:.2f}   "
            f"SSIM {ssim_last:.4f} ± {ssim_last_std:.4f}\n"
        )

    tcr_last_psnr = results["tcr"]["psnr_last"][0]
    roll_last_psnr = results["rollout"]["psnr_last"][0]
    tcr_last_ssim = results["tcr"]["ssim_last"][0]
    roll_last_ssim = results["rollout"]["ssim_last"][0]
    holds = tcr_last_psnr > roll_last_psnr and tcr_last_ssim > roll_last_ssim
    residual_lower = results["residual_tcr"] < results["residual_prior"]
    text = (
        "Small-scale L1 transformer causality regularization\n"
        f"alpha_init={alpha_init:.6f} (val relative L2 on frames 0-1: {init_error:.4f})\n"
        f"alpha_dyn={alpha_dyn:.6f} (val relative L2 on the full sequence: {dyn_error:.4f})\n"
        f"final refine loss={history['refine'][-1]:.6f}\n"
        f"final predict loss={history['predict'][-1]:.6f}\n\n"
        + line("Landweber", results["landweber"])
        + line("Pure rollout", results["rollout"])
        + line("L1-TCR", results["tcr"])
        + "\nMean data residual on the 3-angle frames\n"
        f"  pure rollout {results['residual_rollout']:.4f}\n"
        f"  TCR prior    {results['residual_prior']:.4f}\n"
        f"  L1-TCR       {results['residual_tcr']:.4f}\n\n"
        f"Last-frame L1-TCR beats pure rollout on PSNR and SSIM: {'yes' if holds else 'no'}\n"
        f"L1-TCR residual is below the prior residual: {'yes' if residual_lower else 'no'}\n"
    )
    return text, holds
