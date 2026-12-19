#!/usr/bin/env python3
"""RQ1: Cross-backbone plug-and-play DPR transfer (Raw vs. +DPR).

Evaluates DPR as a late-stage plug-in adapter across the 7 core forecasting
backbones (Table 1): Informer, Crossformer, PatchTST, TimesNet, TimeMixer,
TimeFilter, and WPMixer, plus iTransformer as a standalone baseline reference.

Examples:
    # Paper default DPR setting (K=8, orth_lambda=1e-4) on one model and dataset
    python experiments/run_plugin.py --models PatchTST --datasets ETTh1 --horizons 96

    # Full 7x11 core matrix with default DPR hyperparameters
    python experiments/run_plugin.py

    # Hyperparameter grid search over (K, orth_lambda, conv_kernels)
    python experiments/run_plugin.py --mode grid --models PatchTST Crossformer --datasets Illness
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys
import time
from multiprocessing import Process, Queue
from pathlib import Path
from typing import Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments._common import (  # noqa: E402
    ALL_BACKBONES,
    ALL_DATASETS,
    CORE_DATASETS,
    CORE_PLUGIN_BACKBONES,
    PATCH_BACKBONES,
    STANDALONE_BASELINES,
    build_backbone_config,
    checkpoint_model_dir,
    ensure_src_on_path,
    format_float_tag,
    get_dataset_horizons,
    parse_kernel_tuple,
    resolve_gpus,
)

# Default search grid for --mode grid
DPR_NUM_PATTERNS_GRID = [4, 8, 16]
DPR_ORTH_LAMBDA_GRID = [1e-4, 1e-3, 0.0]
DPR_CONV_KERNELS_GRID = [(1,), (3,), (7,), (3, 7)]

CHECKPOINT_BASE = REPO_ROOT / "checkpoints"


def _default_kernels_for(model_name: str) -> Tuple[int, ...]:
    return (1,) if model_name in PATCH_BACKBONES else (3, 7)


def _check_results_exist(
    ckpt_base: Path,
    model_name: str,
    dataset_name: str,
    input_len: int,
    output_len: int,
    enable_dpr: bool,
    seed: int = 42,
    dpr_num_patterns: Optional[int] = None,
    dpr_orth_lambda: Optional[float] = None,
    dpr_conv_kernels: Optional[Tuple[int, ...]] = None,
) -> bool:
    ensure_src_on_path()
    from basicts.configs import DPRConfig

    base_dir = ckpt_base / checkpoint_model_dir(model_name) / f"{dataset_name}_100_{input_len}_{output_len}"
    if not base_dir.is_dir():
        return False

    for subdir in base_dir.iterdir():
        if not subdir.is_dir():
            continue
        metrics_file = subdir / "test_metrics.json"
        cfg_file = subdir / "cfg.json"
        if not metrics_file.is_file() or not cfg_file.is_file():
            continue
        try:
            metrics = json.loads(metrics_file.read_text()).get("overall", {})
            if not all(math.isfinite(float(metrics[k])) for k in ("MSE", "MAE")):
                continue
            cfg = json.loads(cfg_file.read_text())
            if int(cfg.get("seed", -1)) != seed:
                continue
            dpr_params = cfg.get("model_config", {}).get("dpr", {}).get("params", {})
            is_enabled = str(dpr_params.get("enabled", "")).lower() == "true"
            if enable_dpr != is_enabled:
                continue
            if enable_dpr and dpr_num_patterns is not None:
                cfg_k = int(dpr_params.get("num_patterns", DPRConfig.num_patterns))
                cfg_orth = float(dpr_params.get("orth_lambda", DPRConfig.orth_lambda))
                cfg_kernels = dpr_params.get("conv_kernels", None)
                if cfg_kernels is not None:
                    if isinstance(cfg_kernels, str):
                        cfg_kernels = ast.literal_eval(cfg_kernels)
                    cfg_kernels = tuple(int(k) for k in cfg_kernels)
                if (
                    cfg_k != dpr_num_patterns
                    or abs(cfg_orth - float(dpr_orth_lambda)) > 1e-12
                    or cfg_kernels != dpr_conv_kernels
                ):
                    continue
            return True
        except Exception:
            continue
    return False


def run_experiment(
    model_name: str,
    dataset_name: str,
    num_features: int,
    input_len: int,
    output_len: int,
    gpu_id: str,
    *,
    enable_dpr: bool = True,
    dpr_num_patterns: int = 8,
    dpr_orth_lambda: float = 1e-4,
    dpr_conv_kernels: Optional[Sequence[int]] = None,
    seed: int = 42,
    batch_size: int = 64,
    num_epochs: int = 100,
    num_workers: int = 4,
    ckpt_base: Optional[Path] = None,
) -> None:
    """Train and evaluate a single (model, dataset, horizon) configuration."""
    ensure_src_on_path()
    from basicts import BasicTSLauncher
    from basicts.configs import BasicTSForecastingConfig, DPRConfig
    from basicts.runners.callback import AddAuxiliaryLoss, EarlyStopping

    model_class, model_config, use_timestamps = build_backbone_config(
        model_name, input_len, output_len, num_features, dataset_name
    )

    callbacks = [EarlyStopping(patience=10)]
    if enable_dpr and hasattr(model_config, "dpr"):
        kernels = (
            tuple(int(k) for k in dpr_conv_kernels)
            if dpr_conv_kernels is not None
            else _default_kernels_for(model_name)
        )
        dpr_cfg = DPRConfig(
            enabled=True,
            num_patterns=int(dpr_num_patterns),
            orth_lambda=float(dpr_orth_lambda),
            use_multiscale=len(kernels) > 1 or kernels != (1,),
            conv_kernels=kernels,
            identity_init=True,
        )
        model_config.dpr = dpr_cfg
        if dpr_cfg.orth_lambda > 0:
            callbacks.append(AddAuxiliaryLoss(losses=["dpr_orth"]))
    elif hasattr(model_config, "dpr"):
        model_config.dpr = DPRConfig(enabled=False)

    cfg_kwargs = dict(
        model=model_class,
        model_config=model_config,
        dataset_name=dataset_name,
        input_len=input_len,
        output_len=output_len,
        use_timestamps=use_timestamps,
        use_clean_targets=False,
        gpus=gpu_id,
        num_epochs=num_epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        seed=seed,
        train_data_num_workers=num_workers,
        val_data_num_workers=num_workers,
        test_data_num_workers=num_workers,
        train_data_pin_memory=True,
        val_data_pin_memory=True,
        test_data_pin_memory=True,
    )
    if ckpt_base is not None:
        cfg_kwargs["ckpt_save_dir"] = str(ckpt_base)

    BasicTSLauncher.launch_training(BasicTSForecastingConfig(**cfg_kwargs))


def _worker(
    gpu_queue: Queue,
    ckpt_base: Path,
    model_name: str,
    dataset_name: str,
    num_features: int,
    input_len: int,
    output_len: int,
    enable_dpr: bool,
    dpr_num_patterns: Optional[int],
    dpr_orth_lambda: Optional[float],
    dpr_conv_kernels: Optional[Tuple[int, ...]],
    seed: int,
    batch_size: int,
    num_epochs: int,
    num_workers: int,
) -> None:
    if enable_dpr:
        k_tag = "k" + "-".join(str(k) for k in (dpr_conv_kernels or ()))
        tag = f"DPR[{k_tag}] K={dpr_num_patterns} orth={format_float_tag(float(dpr_orth_lambda or 0.0))}"
    else:
        tag = "RAW"
    task_id = f"{model_name} | {dataset_name} | {input_len}->{output_len} | s{seed} | {tag}"

    if _check_results_exist(
        ckpt_base,
        model_name,
        dataset_name,
        input_len,
        output_len,
        enable_dpr,
        seed=seed,
        dpr_num_patterns=dpr_num_patterns,
        dpr_orth_lambda=dpr_orth_lambda,
        dpr_conv_kernels=dpr_conv_kernels,
    ):
        print(f"[Skip] {task_id} - results already exist", flush=True)
        return

    gpu_id = None
    try:
        gpu_id = gpu_queue.get()
        print(f"[Start] {task_id} on GPU {gpu_id}", flush=True)
        run_experiment(
            model_name=model_name,
            dataset_name=dataset_name,
            num_features=num_features,
            input_len=input_len,
            output_len=output_len,
            gpu_id=str(gpu_id),
            enable_dpr=enable_dpr,
            dpr_num_patterns=dpr_num_patterns or 8,
            dpr_orth_lambda=0.0 if dpr_orth_lambda is None else dpr_orth_lambda,
            dpr_conv_kernels=dpr_conv_kernels,
            seed=seed,
            batch_size=batch_size,
            num_epochs=num_epochs,
            num_workers=num_workers,
            ckpt_base=None if ckpt_base == CHECKPOINT_BASE else ckpt_base,
        )
    except Exception as exc:
        print(f"[Error] {task_id} failed: {exc}", flush=True)
        import traceback

        traceback.print_exc()
    finally:
        if gpu_id is not None:
            gpu_queue.put(gpu_id)
            print(f"[Done] {task_id} released GPU {gpu_id}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--models",
        nargs="+",
        choices=ALL_BACKBONES,
        default=CORE_PLUGIN_BACKBONES,
        help="Backbones to evaluate (default: 7 core plug-in backbones).",
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(ALL_DATASETS),
        default=[name for name, _ in CORE_DATASETS],
        help="Datasets to evaluate (default: 11 core benchmarks).",
    )
    ap.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of forecast horizons (defaults to each dataset's standard 4 horizons).",
    )
    ap.add_argument(
        "--mode",
        choices=["default", "grid"],
        default="default",
        help="'default': paper default DPR config (K=8, orth=1e-4); 'grid': hyperparameter sweep.",
    )
    ap.add_argument("--k-values", type=int, nargs="+", default=None, help="Override K values for grid mode.")
    ap.add_argument(
        "--orth-values", type=float, nargs="+", default=None, help="Override orth_lambda values for grid mode."
    )
    ap.add_argument(
        "--kernels",
        nargs="+",
        default=None,
        help="Override kernel specs for grid mode (e.g., 1 3 7 3,7).",
    )
    ap.add_argument("--skip-raw", action="store_true", help="Skip unadapted Raw baseline runs.")
    ap.add_argument("--skip-dpr", action="store_true", help="Skip +DPR runs.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--gpus", type=int, nargs="+", default=None, help="GPU indices (default: all visible).")
    ap.add_argument("--jobs-per-gpu", type=int, default=4)
    ap.add_argument("--ckpt-dir", type=Path, default=CHECKPOINT_BASE)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(REPO_ROOT)
    gpus = resolve_gpus(args.gpus)

    gpu_queue: Queue = Queue()
    for _ in range(args.jobs_per_gpu):
        for gid in gpus:
            gpu_queue.put(gid)

    k_grid = args.k_values or DPR_NUM_PATTERNS_GRID
    orth_grid = args.orth_values if args.orth_values is not None else DPR_ORTH_LAMBDA_GRID
    kernel_grid = [parse_kernel_tuple(k) for k in args.kernels] if args.kernels else DPR_CONV_KERNELS_GRID

    processes = []
    total_raw = 0
    total_dpr = 0

    for model_name in args.models:
        supports_dpr = model_name not in STANDALONE_BASELINES
        for dataset_name in args.datasets:
            num_features = ALL_DATASETS[dataset_name]
            ds_cfg = get_dataset_horizons(dataset_name)
            output_lens = args.horizons or ds_cfg["output_lens"]

            for input_len in ds_cfg["input_lens"]:
                for output_len in output_lens:
                    if not args.skip_raw:
                        p = Process(
                            target=_worker,
                            args=(
                                gpu_queue,
                                args.ckpt_dir,
                                model_name,
                                dataset_name,
                                num_features,
                                input_len,
                                output_len,
                                False,
                                None,
                                None,
                                None,
                                args.seed,
                                args.batch_size,
                                args.epochs,
                                args.num_workers,
                            ),
                        )
                        p.start()
                        processes.append(p)
                        time.sleep(0.05)
                        total_raw += 1

                    if args.skip_dpr or not supports_dpr:
                        continue

                    if args.mode == "default":
                        combos = [(8, 1e-4, _default_kernels_for(model_name))]
                    else:
                        kernels_list = [(1,)] if model_name in PATCH_BACKBONES else kernel_grid
                        combos = [
                            (k, orth, kern)
                            for k in k_grid
                            for orth in orth_grid
                            for kern in kernels_list
                        ]

                    for k, orth, kern in combos:
                        p = Process(
                            target=_worker,
                            args=(
                                gpu_queue,
                                args.ckpt_dir,
                                model_name,
                                dataset_name,
                                num_features,
                                input_len,
                                output_len,
                                True,
                                k,
                                orth,
                                kern,
                                args.seed,
                                args.batch_size,
                                args.epochs,
                                args.num_workers,
                            ),
                        )
                        p.start()
                        processes.append(p)
                        time.sleep(0.05)
                        total_dpr += 1

    print(
        f"Scheduled {len(processes)} jobs ({total_raw} RAW + {total_dpr} +DPR) "
        f"on GPUs {gpus} (up to {len(gpus) * args.jobs_per_gpu} concurrent).",
        flush=True,
    )
    for p in processes:
        p.join()
    print("All plug-in experiments finished.", flush=True)


if __name__ == "__main__":
    main()
