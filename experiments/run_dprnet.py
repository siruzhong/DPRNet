#!/usr/bin/env python3
"""RQ3: Standalone minimalist forecaster DPRNet (Table 3 & Appendix Table 12).

Trains DPRNet using the paper's default configuration (Appendix Table 9:
d=256, patch 16/8, 2-layer MLP with 2x expansion, K=8, orth_lambda=1e-4,
identity_init=True, batch_size=32, lr=1e-3).

By default runs the eight benchmarks reported in Table 3 (COVID19, Illness,
Weather, VIX, NABCPU, ExchangeRate, ETTh1, ETTm1). Pass ``--datasets`` to run
any subset of the 11 core benchmarks, or ``--mode grid`` for a hyperparameter sweep.

Examples:
    # Paper default DPRNet on ETTh1 (horizon 96)
    python experiments/run_dprnet.py --datasets ETTh1 --horizons 96

    # All 8 standalone benchmarks in Table 3 with paper defaults
    python experiments/run_dprnet.py

    # Hyperparameter sweep
    python experiments/run_dprnet.py --mode grid --datasets Illness
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Process, Queue
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments._common import (  # noqa: E402
    ALL_DATASETS,
    ensure_src_on_path,
    format_float_tag,
    get_dataset_horizons,
    resolve_gpus,
)

CHECKPOINT_BASE = REPO_ROOT / "checkpoints"

# Eight benchmarks reported in the standalone DPRNet main table (Table 3).
TABLE3_DATASETS: List[str] = [
    "COVID19",
    "Illness",
    "Weather",
    "VIX",
    "NABCPU",
    "ExchangeRate",
    "ETTh1",
    "ETTm1",
]


def _check_results_exist(
    ckpt_base: Path,
    dataset_name: str,
    input_len: int,
    output_len: int,
    seed: int,
    num_patterns: int,
    orth_lambda: float,
    hidden_size: int,
    patch_len: int,
    mlp_expansion: float,
    num_mlp_layers: int,
    use_multiscale: bool,
    identity_init: bool,
) -> bool:
    base_dir = ckpt_base / "DPRNetForForecasting" / f"{dataset_name}_100_{input_len}_{output_len}"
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
            cfg = json.loads(cfg_file.read_text())
            if int(cfg.get("seed", -1)) != seed:
                continue
            mp = cfg.get("model_config", {})
            if (
                int(mp.get("num_patterns", 8)) == num_patterns
                and abs(float(mp.get("orth_lambda", 1e-4)) - orth_lambda) < 1e-12
                and int(mp.get("hidden_size", 256)) == hidden_size
                and int(mp.get("patch_len", 16)) == patch_len
                and abs(float(mp.get("mlp_expansion", 2.0)) - mlp_expansion) < 1e-9
                and int(mp.get("num_mlp_layers", 2)) == num_mlp_layers
                and bool(mp.get("use_multiscale", True)) == use_multiscale
                and bool(mp.get("identity_init", True)) == identity_init
            ):
                return True
        except Exception:
            continue
    return False


def run_experiment(
    dataset_name: str,
    num_features: int,
    input_len: int,
    output_len: int,
    gpu_id: str,
    *,
    num_patterns: int = 8,
    orth_lambda: float = 1e-4,
    hidden_size: int = 256,
    patch_len: int = 16,
    patch_stride: Optional[int] = None,
    mlp_expansion: float = 2.0,
    num_mlp_layers: int = 2,
    use_multiscale: bool = True,
    identity_init: bool = True,
    batch_size: int = 32,
    lr: float = 1e-3,
    loss: str = "MAE",
    num_epochs: int = 100,
    seed: int = 42,
    num_workers: int = 4,
    ckpt_base: Optional[Path] = None,
) -> None:
    ensure_src_on_path()
    from basicts import BasicTSLauncher
    from basicts.configs import BasicTSForecastingConfig
    from basicts.models.DPRNet import DPRNetConfig, DPRNetForForecasting
    from basicts.runners.callback import AddAuxiliaryLoss, EarlyStopping

    cfg = DPRNetConfig(
        input_len=input_len,
        output_len=output_len,
        num_features=num_features,
        patch_len=patch_len,
        patch_stride=patch_stride if patch_stride is not None else max(1, patch_len // 2),
        hidden_size=hidden_size,
        num_mlp_layers=num_mlp_layers,
        mlp_expansion=mlp_expansion,
        mlp_dropout=0.1,
        num_patterns=num_patterns,
        use_multiscale=use_multiscale,
        identity_init=identity_init,
        orth_lambda=orth_lambda,
        head_dropout=0.0,
        use_revin=True,
    )

    callbacks = [EarlyStopping(patience=10)]
    if orth_lambda > 0:
        callbacks.append(AddAuxiliaryLoss(losses=["dpr_orth"]))

    basic_kwargs = dict(
        model=DPRNetForForecasting,
        model_config=cfg,
        dataset_name=dataset_name,
        input_len=input_len,
        output_len=output_len,
        use_timestamps=False,
        use_clean_targets=False,
        gpus=gpu_id,
        num_epochs=num_epochs,
        batch_size=batch_size,
        lr=lr,
        loss=loss,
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
        basic_kwargs["ckpt_save_dir"] = str(ckpt_base)

    BasicTSLauncher.launch_training(BasicTSForecastingConfig(**basic_kwargs))


def _worker(gpu_queue: Queue, ckpt_base: Path, job: Dict) -> None:
    task_id = (
        f"DPRNet | {job['dataset']} | {job['input_len']}->{job['output_len']} | "
        f"s{job['seed']} K={job['num_patterns']} orth={format_float_tag(job['orth_lambda'])} "
        f"d={job['hidden_size']} patch={job['patch_len']} mlp={job['mlp_expansion']}x{job['num_mlp_layers']} "
        f"ms={job['use_multiscale']} ident={job['identity_init']}"
    )
    if _check_results_exist(
        ckpt_base,
        job["dataset"],
        job["input_len"],
        job["output_len"],
        job["seed"],
        job["num_patterns"],
        job["orth_lambda"],
        job["hidden_size"],
        job["patch_len"],
        job["mlp_expansion"],
        job["num_mlp_layers"],
        job["use_multiscale"],
        job["identity_init"],
    ):
        print(f"[Skip] {task_id} - results already exist", flush=True)
        return

    gpu_id = None
    try:
        gpu_id = gpu_queue.get()
        print(f"[Start] {task_id} on GPU {gpu_id}", flush=True)
        run_experiment(
            dataset_name=job["dataset"],
            num_features=job["num_features"],
            input_len=job["input_len"],
            output_len=job["output_len"],
            gpu_id=str(gpu_id),
            num_patterns=job["num_patterns"],
            orth_lambda=job["orth_lambda"],
            hidden_size=job["hidden_size"],
            patch_len=job["patch_len"],
            patch_stride=job["patch_stride"],
            mlp_expansion=job["mlp_expansion"],
            num_mlp_layers=job["num_mlp_layers"],
            use_multiscale=job["use_multiscale"],
            identity_init=job["identity_init"],
            batch_size=job["batch_size"],
            lr=job["lr"],
            loss=job["loss"],
            num_epochs=job["epochs"],
            seed=job["seed"],
            num_workers=job["num_workers"],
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
        "--mode",
        choices=["default", "grid"],
        default="default",
        help="'default': Table 9 paper defaults; 'grid': hyperparameter sweep.",
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(ALL_DATASETS),
        default=TABLE3_DATASETS,
        help="Datasets to evaluate (default: 8 benchmarks in Table 3).",
    )
    ap.add_argument("--horizons", type=int, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--gpus", type=int, nargs="+", default=None)
    ap.add_argument("--jobs-per-gpu", type=int, default=4)
    ap.add_argument("--ckpt-dir", type=Path, default=CHECKPOINT_BASE)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(REPO_ROOT)
    gpus = resolve_gpus(args.gpus)

    jobs: List[Dict] = []
    for ds in args.datasets:
        nf = ALL_DATASETS[ds]
        ds_cfg = get_dataset_horizons(ds)
        output_lens = args.horizons or ds_cfg["output_lens"]
        for il in ds_cfg["input_lens"]:
            for ol in output_lens:
                for seed in args.seeds:
                    if args.mode == "default":
                        jobs.append(
                            dict(
                                dataset=ds,
                                num_features=nf,
                                input_len=il,
                                output_len=ol,
                                seed=seed,
                                num_patterns=8,
                                orth_lambda=1e-4,
                                hidden_size=256,
                                patch_len=16,
                                patch_stride=8,
                                mlp_expansion=2.0,
                                num_mlp_layers=2,
                                use_multiscale=True,
                                identity_init=True,
                                batch_size=args.batch_size,
                                lr=args.lr,
                                loss="MAE",
                                epochs=args.epochs,
                                num_workers=args.num_workers,
                            )
                        )
                    else:
                        for k in (4, 8):
                            for hidden in (64, 128, 256):
                                for exp in (1.0, 2.0, 4.0):
                                    for layers in (2, 3):
                                        for ms in (True, False):
                                            jobs.append(
                                                dict(
                                                    dataset=ds,
                                                    num_features=nf,
                                                    input_len=il,
                                                    output_len=ol,
                                                    seed=seed,
                                                    num_patterns=k,
                                                    orth_lambda=1e-4,
                                                    hidden_size=hidden,
                                                    patch_len=16,
                                                    patch_stride=8,
                                                    mlp_expansion=exp,
                                                    num_mlp_layers=layers,
                                                    use_multiscale=ms,
                                                    identity_init=True,
                                                    batch_size=args.batch_size,
                                                    lr=args.lr,
                                                    loss="MAE",
                                                    epochs=args.epochs,
                                                    num_workers=args.num_workers,
                                                )
                                            )

    gpu_queue: Queue = Queue()
    for _ in range(args.jobs_per_gpu):
        for gid in gpus:
            gpu_queue.put(gid)

    print(
        f"Scheduling {len(jobs)} DPRNet jobs (mode={args.mode}) "
        f"on GPUs {gpus} (up to {len(gpus) * args.jobs_per_gpu} concurrent).",
        flush=True,
    )
    processes = []
    for job in jobs:
        p = Process(target=_worker, args=(gpu_queue, args.ckpt_dir, job))
        p.start()
        processes.append(p)
        time.sleep(0.05)

    for p in processes:
        p.join()
    print("All DPRNet experiments finished.", flush=True)


if __name__ == "__main__":
    main()
