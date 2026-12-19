#!/usr/bin/env python3
"""Qualitative forecast and routing visualization (Figure 5).

Produces a 1x4 panel figure:
  (a) Prediction comparison #1 (Baseline vs. +DPR)
  (b) Prediction comparison #2 (Baseline vs. +DPR)
  (c) Input signal and rolling local volatility with dominant-mode shading
  (d) Token-level routing probabilities over the K learned response modes

Example:
    python scripts/visualize_routing.py \
        --checkpoint checkpoints/PatchTSTForForecasting/ExchangeRate_100_96_96/<hash>/PatchTSTForForecasting_best_val_MAE.pt \
        --dataset ExchangeRate --input_len 96 --output_len 96 --k 8 --output figures
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import OrderedDict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

DATASET_CONFIG = {
    "Sunspots": {"input_len": 36, "output_len": 12, "num_features": 1},
    "Illness": {"input_len": 24, "output_len": 24, "num_features": 7},
    "ExchangeRate": {"input_len": 96, "output_len": 96, "num_features": 8},
}


def patch_to_timestep_range(patch_idx: int, patch_len: int = 16, stride: int = 8, input_len: int = 96):
    start = patch_idx * stride
    end = min(start + patch_len, input_len)
    return start, end


def aggregate_routing_to_timestep(routing, input_len: int, patch_len: int = 16, stride: int = 8, method: str = "weighted"):
    import numpy as np

    b, n, p, k = routing.shape
    timestep_routing = np.zeros((b, n, input_len, k))
    for feat_idx in range(n):
        for patch_idx in range(p):
            start, end = patch_to_timestep_range(patch_idx, patch_len, stride, input_len)
            if method == "weighted":
                timestep_routing[:, feat_idx, start:end, :] += routing[:, feat_idx, patch_idx : patch_idx + 1, :] * (end - start)
            else:
                timestep_routing[:, feat_idx, start:end, :] += routing[:, feat_idx, patch_idx, :]
    if method == "weighted":
        total_weight = np.zeros((b, n, input_len, 1))
        for patch_idx in range(p):
            start, end = patch_to_timestep_range(patch_idx, patch_len, stride, input_len)
            total_weight[:, :, start:end, :] += end - start
        timestep_routing = timestep_routing / (total_weight + 1e-6)
    return timestep_routing


def visualize_combined(
    raw_input,
    input_seq,
    output_gt,
    raw_pred,
    dpr_pred,
    routing_probs,
    save_path: str,
    figsize=(18, 3.0),
    enhance_contrast: bool = True,
    output_len: int = 96,
    input_len_val: int = 96,
    sample2_input=None,
    sample2_gt=None,
    sample2_raw=None,
    sample2_dpr=None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    import pandas as pd
    import seaborn as sns

    l = raw_input.shape[0]
    k = routing_probs.shape[0]
    time_steps = np.arange(l)
    dominant_pattern = np.argmax(routing_probs, axis=0)

    sns.set_theme(
        style="whitegrid",
        font_scale=1.0,
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 11,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.dpi": 300,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.linewidth": 1.2,
        },
    )

    _, axes = plt.subplots(
        1, 4, figsize=figsize, width_ratios=[1.0, 1.0, 1.0, 1.25], gridspec_kw={"wspace": 0.18}
    )

    dom_palette = [
        "#FAD2CD", "#CDEAF3", "#BDE4DE", "#E2E6F2",
        "#FCECE5", "#CED6E5", "#E3F4F1", "#FCE4C5",
    ]
    changes = np.where(np.diff(dominant_pattern) != 0)[0] + 1
    boundaries = [0] + list(changes) + [l - 1]

    def draw_regime_background(ax):
        for i in range(len(boundaries) - 1):
            start_idx, end_idx = boundaries[i], boundaries[i + 1]
            regime = dominant_pattern[start_idx]
            ax.axvspan(start_idx, end_idx, facecolor=dom_palette[regime % len(dom_palette)], alpha=0.35, zorder=1, edgecolor="none")
            if start_idx > 0:
                ax.axvline(start_idx, color="#9CA3AF", linewidth=1.2, alpha=0.8, linestyle=(0, (3, 3)), zorder=2)

    t_in = np.arange(input_len_val)
    t_out = np.arange(input_len_val, input_len_val + output_len)

    def style_ax(ax, title, xlim):
        ax.set_xlim(*xlim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(direction="in", length=4, width=1.0, colors="#374151")
        ax.set_title(title, pad=12)
        ax.set_xlabel("Time Steps")

    def pred_panel(ax, inp, gt, base, ours, title):
        ax.plot(t_in, inp, color="#7F8C8D", linewidth=1.5, alpha=0.5, label="Input", zorder=3)
        ax.plot(t_out, gt, color="#27AE60", linewidth=2.0, label="GT", zorder=4)
        if base is not None:
            ax.plot(t_out, base, color="#D62728", linewidth=2.0, ls="--", label="Baseline", zorder=5)
        ax.plot(t_out, ours, color="#1F77B4", linewidth=2.0, ls="-", label="DPR", zorder=6)
        ax.axvline(x=input_len_val - 1, color="#34495E", linestyle=":", lw=1.2, zorder=3)
        style_ax(ax, title, (0, input_len_val + output_len))
        ax.legend(loc="upper left", ncol=1, framealpha=0.9, edgecolor="gray", fontsize=10)

    pred_panel(axes[0], input_seq, output_gt, raw_pred, dpr_pred, "(a) Prediction Comparison #1")
    pred_panel(
        axes[1],
        sample2_input if sample2_input is not None else input_seq,
        sample2_gt if sample2_gt is not None else output_gt,
        sample2_raw if sample2_raw is not None else raw_pred,
        sample2_dpr if sample2_dpr is not None else dpr_pred,
        "(b) Prediction Comparison #2",
    )

    ax = axes[2]
    draw_regime_background(ax)
    rolling_std = pd.Series(raw_input).rolling(window=16, min_periods=1, center=True).std().bfill().values
    vol_color = "#DC2626"
    ax.fill_between(time_steps, rolling_std, 0, color=vol_color, alpha=0.08, zorder=2)
    ax.plot(time_steps, rolling_std, color=vol_color, linewidth=1.5, alpha=0.35, zorder=3)
    ax.plot(time_steps, raw_input, color="#111827", linewidth=1.8, zorder=4)
    y_min, y_max = raw_input.min(), raw_input.max()
    ax.set_ylim(y_min - (y_max - y_min) * 0.05, y_max + (y_max - y_min) * 0.05)
    ax.set_xticks(np.arange(0, l, max(1, l // 4)))
    style_ax(ax, "(c) Signal & Volatility", (0, l - 1))
    ax.set_ylabel("Normalized Value")
    ax.legend(
        handles=[
            Line2D([0], [0], color="#111827", lw=1.8, label="Signal"),
            Line2D([0], [0], color=vol_color, lw=1.5, alpha=0.35, label="Volatility"),
        ],
        loc="upper left", ncol=1, framealpha=0.9, edgecolor="gray", fontsize=10,
    )

    ax = axes[3]
    cmap_heat = mcolors.LinearSegmentedColormap.from_list(
        "CustomDeepBlue", ["#FAFAFA", "#D2E0F0", "#7DA7D9", "#245B9D", "#0A254D"]
    )
    if enhance_contrast:
        rp_min = float(np.percentile(routing_probs, 2))
        rp_max = float(np.percentile(routing_probs, 98))
        if rp_max - rp_min < 1e-6:
            rp_min, rp_max = float(np.min(routing_probs)), float(np.max(routing_probs))
        if rp_max - rp_min < 1e-6:
            rp_min, rp_max = 0.0, 1.0
        show_routing = np.clip(routing_probs, rp_min, rp_max)
    else:
        rp_min, rp_max = 0.0, 1.0
        show_routing = routing_probs

    im = ax.imshow(show_routing, aspect="auto", cmap=cmap_heat, vmin=rp_min, vmax=rp_max)
    ax.set_xlabel("Time Steps")
    ax.set_xticks(np.arange(0, l, max(1, l // 4)))
    ax.set_yticks(np.arange(0, k, max(1, k // 4)))
    ax.set_ylabel("Latent Basis ID")
    ax.set_title("(d) Routing Probabilities", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="in", length=4, width=1.0, colors="#374151")

    cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.04, aspect=20)
    cbar.outline.set_linewidth(0.8)
    cbar.outline.set_edgecolor("#9CA3AF")
    cbar.set_label(r"$\pi_k$" + (" (Stretched)" if enhance_contrast else ""), fontsize=11, labelpad=6)

    plt.savefig(f"{save_path}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close()
    print(f"Saved: {save_path}.pdf")


def select_best_sample(routing_timestep, num_features: int = 1):
    import numpy as np

    b, n, _, _ = routing_timestep.shape
    best_score, best_idx, best_feat = -1.0, 0, 0
    for batch_idx in range(b):
        for feat_idx in range(min(n, num_features)):
            rp = routing_timestep[batch_idx, feat_idx]
            dom_pat = np.argmax(rp, axis=-1)
            score = float(np.sum(np.diff(dom_pat) != 0)) * 2.0 + float(np.mean(np.max(rp, axis=-1)))
            if score > best_score:
                best_score, best_idx, best_feat = score, batch_idx, feat_idx
    return best_idx, best_feat


class RoutingCaptor:
    def __init__(self, model):
        self.model = model
        self.routing_probs = []
        self._orig_forwards = {}

    def _patch_dpr_forward(self, dpr_module):
        orig_forward = dpr_module.forward

        def patched(x, return_aux=False):
            result, aux = orig_forward(x, return_aux=True)
            if isinstance(aux, dict) and "routing_probs" in aux:
                self.routing_probs.append(aux["routing_probs"].detach().cpu())
            return (result, aux) if return_aux else result

        self._orig_forwards[id(dpr_module)] = orig_forward
        dpr_module.forward = patched

    def __enter__(self):
        from basicts.modules.dpr import TemporalContextualGating

        for _, module in self.model.named_modules():
            if isinstance(module, TemporalContextualGating):
                self._patch_dpr_forward(module)
        return self

    def __exit__(self, *args):
        from basicts.modules.dpr import TemporalContextualGating

        for _, module in self.model.named_modules():
            if isinstance(module, TemporalContextualGating) and id(module) in self._orig_forwards:
                module.forward = self._orig_forwards[id(module)]
        self._orig_forwards.clear()


def dpr_bypass_context(model):
    class _BypassCtx:
        def __init__(self):
            self.orig_forwards = {}

        def __enter__(self):
            from basicts.modules.dpr import TemporalContextualGating

            for _, module in model.named_modules():
                if isinstance(module, TemporalContextualGating):
                    self.orig_forwards[id(module)] = module.forward
                    module.forward = lambda x, return_aux=False: (x, {}) if return_aux else x
            return self

        def __exit__(self, *args):
            from basicts.modules.dpr import TemporalContextualGating

            for _, module in model.named_modules():
                if isinstance(module, TemporalContextualGating) and id(module) in self.orig_forwards:
                    module.forward = self.orig_forwards[id(module)]

    return _BypassCtx()


def load_model_for_inference(checkpoint_path: str, input_len: int, output_len: int, num_features: int, k: int, device):
    import torch
    from basicts.configs import DPRConfig
    from basicts.models.PatchTST import PatchTSTConfig, PatchTSTForForecasting

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(ckpt, dict) and key in ckpt:
            state_dict = ckpt[key]
            break
    else:
        state_dict = ckpt

    cfg = PatchTSTConfig(
        input_len=input_len, output_len=output_len, num_features=num_features,
        patch_len=16, patch_stride=8, hidden_size=256,
        dpr=DPRConfig(enabled=True, num_patterns=k, orth_lambda=1e-4, use_multiscale=False, identity_init=True),
    )
    model = PatchTSTForForecasting(cfg)
    model.load_state_dict(OrderedDict(state_dict.items()), strict=False)
    return model.to(device).eval()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained PatchTST+DPR checkpoint.")
    parser.add_argument("--before_npy", type=str, default=None, help="Optional Raw run dir containing test_results/*.npy.")
    parser.add_argument("--after_npy", type=str, default=None, help="Optional +DPR run dir containing test_results/*.npy.")
    parser.add_argument("--indices", type=int, nargs="+", default=None, help="Sample indices for panels (a) and (b).")
    parser.add_argument("--dataset", type=str, default="ExchangeRate", choices=list(DATASET_CONFIG))
    parser.add_argument("--output", type=str, default="figures", help="Output directory.")
    parser.add_argument("--k", type=int, default=8, help="Number of DPR patterns K.")
    parser.add_argument("--input_len", type=int, default=None)
    parser.add_argument("--output_len", type=int, default=None)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--fig_w", type=float, default=18.0)
    parser.add_argument("--fig_h", type=float, default=3.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from basicts.data import BasicTSForecastingDataset
    from basicts.utils.constants import BasicTSMode

    dataset_cfg = DATASET_CONFIG[args.dataset]
    input_len = args.input_len or dataset_cfg["input_len"]
    output_len = args.output_len or dataset_cfg["output_len"]
    num_features = dataset_cfg["num_features"]
    os.makedirs(args.output, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = BasicTSForecastingDataset(
        dataset_name=args.dataset, input_len=input_len, output_len=output_len, mode=BasicTSMode.TEST
    )
    dataloader = DataLoader(dataset=dataset, batch_size=args.samples, num_workers=0, shuffle=False)

    dpr_model = load_model_for_inference(args.checkpoint, input_len, output_len, num_features, args.k, device)
    all_ts, all_preds, all_tgts = [], [], []
    with RoutingCaptor(dpr_model) as captor:
        for batch in dataloader:
            inputs = batch["inputs"].to(device)
            targets = batch.get("targets", batch.get("target"))
            with torch.no_grad():
                output = dpr_model(inputs)
            pred = output["prediction"].cpu().numpy() if isinstance(output, dict) else output.cpu().numpy()
            all_preds.append(pred)
            all_ts.append(inputs.cpu().numpy())
            if targets is not None:
                all_tgts.append(targets.cpu().numpy())
        routing_flat = torch.cat(captor.routing_probs, dim=0).numpy() if captor.routing_probs else None

    if routing_flat is None:
        raise RuntimeError("No routing probabilities were captured; check that DPR is enabled.")

    ts_batch = np.concatenate(all_ts, axis=0)
    dpr_preds = np.concatenate(all_preds, axis=0)
    tgts_batch = np.concatenate(all_tgts, axis=0) if all_tgts else None

    b_total, _, n_vars = ts_batch.shape
    n_patches = routing_flat.shape[1]
    n_actual = routing_flat.shape[0] // (b_total * n_patches)
    if n_actual * b_total * n_patches != routing_flat.shape[0]:
        n_actual = n_vars
    routing_timestep = aggregate_routing_to_timestep(
        routing_flat.reshape(b_total, n_actual, n_patches, args.k), input_len, patch_len=16, stride=8
    )

    best_b, best_f = select_best_sample(routing_timestep, num_features=1)
    raw_sel = ts_batch[best_b, :, best_f]
    routing_vis = routing_timestep[best_b, best_f].T

    if args.before_npy and args.after_npy:
        def _load_preds_npy(npy_dir: str):
            d = Path(npy_dir) / "test_results"

            def _load(name: str):
                p = d / f"{name}.npy"
                length = input_len if name == "inputs" else output_len
                data = np.load(p)
                return data.reshape(-1, length, num_features) if data.ndim == 2 else data

            return _load("inputs"), _load("prediction"), _load("targets")

        inp_npy, raw_preds, _ = _load_preds_npy(args.before_npy)
        _, dpr_preds_npy, tgt_npy = _load_preds_npy(args.after_npy)
        best_f = 0
        mae_b = np.mean(np.abs(raw_preds[:, :, best_f] - tgt_npy[:, :, best_f]), axis=1)
        mae_a = np.mean(np.abs(dpr_preds_npy[:, :, best_f] - tgt_npy[:, :, best_f]), axis=1)
        sel_indices = args.indices or np.argsort((mae_b - mae_a) / (mae_b + 1e-9))[-2:].tolist()
        b1, b2 = int(sel_indices[0]), int(sel_indices[-1])
        input_seq_sel, input_seq2 = inp_npy[b1, :, best_f], inp_npy[b2, :, best_f]
        output_gt_sel, output_gt2 = tgt_npy[b1, :, best_f], tgt_npy[b2, :, best_f]
        raw_pred_sel, raw_pred2 = raw_preds[b1, :, best_f], raw_preds[b2, :, best_f]
        dpr_pred_sel, dpr_pred2 = dpr_preds_npy[b1, :, best_f], dpr_preds_npy[b2, :, best_f]
    else:
        all_raw_preds = []
        with dpr_bypass_context(dpr_model):
            for batch in dataloader:
                with torch.no_grad():
                    out = dpr_model(batch["inputs"].to(device))
                all_raw_preds.append((out["prediction"] if isinstance(out, dict) else out).cpu().numpy())
        raw_preds = np.concatenate(all_raw_preds, axis=0)
        remaining = np.setdiff1d(np.arange(routing_timestep.shape[0]), [best_b])
        best_b2 = int(remaining[0]) if len(remaining) > 0 else best_b
        input_seq_sel, input_seq2 = ts_batch[best_b, :, best_f], ts_batch[best_b2, :, best_f]
        output_gt_sel = tgts_batch[best_b, :, best_f] if tgts_batch is not None else np.zeros(output_len)
        output_gt2 = tgts_batch[best_b2, :, best_f] if tgts_batch is not None else np.zeros(output_len)
        raw_pred_sel, raw_pred2 = raw_preds[best_b, :, best_f], raw_preds[best_b2, :, best_f]
        dpr_pred_sel, dpr_pred2 = dpr_preds[best_b, :, best_f], dpr_preds[best_b2, :, best_f]

    raw_min, raw_max = raw_sel.min(), raw_sel.max()
    raw_norm = (raw_sel - raw_min) / (raw_max - raw_min) if raw_max - raw_min > 1e-6 else raw_sel

    prefix = {"Sunspots": "sunspots", "Illness": "ili", "ExchangeRate": "exchange"}.get(args.dataset, args.dataset.lower())
    visualize_combined(
        raw_norm, input_seq_sel, output_gt_sel, raw_pred_sel, dpr_pred_sel, routing_vis,
        os.path.join(args.output, f"{prefix}_dpr_routing"),
        figsize=(args.fig_w, args.fig_h),
        output_len=output_len, input_len_val=input_len,
        sample2_input=input_seq2, sample2_gt=output_gt2, sample2_raw=raw_pred2, sample2_dpr=dpr_pred2,
    )


if __name__ == "__main__":
    main()
