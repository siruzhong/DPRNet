#!/usr/bin/env python3
"""RQ4b: DPR component ablation study (Table 6).

Evaluates the individual mechanisms of DPR:
  - ``full_dpr``      : full DPR (multi-scale conv, orth_lambda=1e-4, identity_init=True, soft routing)
  - ``wo_multiscale`` : pointwise perception only (use_multiscale=False, k=1)
  - ``wo_orth``       : no orthogonal regularization (orth_lambda=0.0)
  - ``wo_identity``   : random gain init (identity_init=False, gamma ~ N(0, 0.01))
  - ``discrete_top2`` : hard top-2 routing (discrete_topk=2)

Examples:
    python experiments/run_ablation.py --models Crossformer --datasets ETTh1 Illness ExchangeRate
    python experiments/run_ablation.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Process, Queue
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments._common import (  # noqa: E402
    build_backbone_config,
    ensure_src_on_path,
    resolve_gpus,
)

ABLATION_CKPT_DIR = REPO_ROOT / "checkpoints" / "ablation"

ABLATION_MODELS = ["Crossformer", "PatchTST", "TimeMixer", "Informer"]
ABLATION_TASKS = [
    ("ETTh1", 7, 96, 96),
    ("Illness", 7, 24, 24),
    ("ExchangeRate", 8, 96, 96),
]

ABLATION_VARIANTS: Dict[str, Dict[str, Any]] = {
    "full_dpr": {"use_multiscale": True, "identity_init": True, "discrete_topk": 1, "orth_lambda": 1e-4},
    "wo_multiscale": {"use_multiscale": False, "identity_init": True, "discrete_topk": 1, "orth_lambda": 1e-4},
    "wo_orth": {"use_multiscale": True, "identity_init": True, "discrete_topk": 1, "orth_lambda": 0.0},
    "wo_identity": {"use_multiscale": True, "identity_init": False, "discrete_topk": 1, "orth_lambda": 1e-4},
    "discrete_top2": {"use_multiscale": True, "identity_init": True, "discrete_topk": 2, "orth_lambda": 1e-4},
}


def run_experiment(
    model_name: str,
    dataset_name: str,
    num_features: int,
    input_len: int,
    output_len: int,
    gpu_id: str,
    dpr_overrides: Dict[str, Any],
    ckpt_dir: Path,
    seed: int = 42,
    batch_size: int = 64,
    num_epochs: int = 100,
    num_workers: int = 4,
) -> None:
    ensure_src_on_path()
    from basicts import BasicTSLauncher
    from basicts.configs import BasicTSForecastingConfig, DPRConfig
    from basicts.runners.callback import AddAuxiliaryLoss, EarlyStopping

    model_overrides = None
    if model_name == "Crossformer":
        model_overrides = {"patch_len": 8 if input_len == 24 else 16}
    elif model_name == "Informer":
        model_overrides = {"label_len": input_len}

    model_class, model_config, use_timestamps = build_backbone_config(
        model_name, input_len, output_len, num_features, dataset_name, overrides=model_overrides
    )

    orth_lambda = float(dpr_overrides.get("orth_lambda", 1e-4))
    dpr_cfg = DPRConfig(
        enabled=True,
        num_patterns=8,
        orth_lambda=orth_lambda,
        use_multiscale=bool(dpr_overrides.get("use_multiscale", True)),
        identity_init=bool(dpr_overrides.get("identity_init", True)),
        discrete_topk=int(dpr_overrides.get("discrete_topk", 1)),
    )
    model_config.dpr = dpr_cfg

    callbacks = [EarlyStopping(patience=10)]
    if orth_lambda > 0:
        callbacks.append(AddAuxiliaryLoss(losses=["dpr_orth"]))

    cfg = BasicTSForecastingConfig(
        model=model_class,
        model_config=model_config,
        dataset_name=dataset_name,
        input_len=input_len,
        output_len=output_len,
        use_timestamps=use_timestamps,
        use_clean_targets=False,
        gpus=gpu_id,
        ckpt_save_dir=str(ckpt_dir),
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
    BasicTSLauncher.launch_training(cfg)


def _worker(
    gpu_queue: Queue,
    model_name: str,
    dataset_name: str,
    num_features: int,
    input_len: int,
    output_len: int,
    tag: str,
    dpr_overrides: Dict[str, Any],
    ckpt_dir: Path,
    seed: int,
    batch_size: int,
    num_epochs: int,
    num_workers: int,
) -> None:
    gpu_id = None
    task_id = f"{tag} | {model_name} | {dataset_name} | {input_len}->{output_len}"
    try:
        gpu_id = gpu_queue.get()
        print(f"[Start] {task_id} on GPU {gpu_id}", flush=True)
        run_experiment(
            model_name,
            dataset_name,
            num_features,
            input_len,
            output_len,
            str(gpu_id),
            dpr_overrides,
            ckpt_dir=ckpt_dir,
            seed=seed,
            batch_size=batch_size,
            num_epochs=num_epochs,
            num_workers=num_workers,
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
    ap.add_argument("--models", nargs="+", choices=ABLATION_MODELS, default=["Crossformer"])
    ap.add_argument("--datasets", nargs="+", choices=[t[0] for t in ABLATION_TASKS], default=[t[0] for t in ABLATION_TASKS])
    ap.add_argument("--variants", nargs="+", choices=list(ABLATION_VARIANTS), default=list(ABLATION_VARIANTS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--gpus", type=int, nargs="+", default=None)
    ap.add_argument("--jobs-per-gpu", type=int, default=4)
    ap.add_argument("--ckpt-dir", type=Path, default=ABLATION_CKPT_DIR)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(REPO_ROOT)
    gpus = resolve_gpus(args.gpus)

    gpu_queue: Queue = Queue()
    for _ in range(args.jobs_per_gpu):
        for gid in gpus:
            gpu_queue.put(gid)

    tasks = [t for t in ABLATION_TASKS if t[0] in args.datasets]
    processes: List[Process] = []
    for model_name in args.models:
        for ds_name, nf, il, ol in tasks:
            for vname in args.variants:
                p = Process(
                    target=_worker,
                    args=(
                        gpu_queue,
                        model_name,
                        ds_name,
                        nf,
                        il,
                        ol,
                        vname,
                        dict(ABLATION_VARIANTS[vname]),
                        args.ckpt_dir,
                        args.seed,
                        args.batch_size,
                        args.epochs,
                        args.num_workers,
                    ),
                )
                p.start()
                processes.append(p)
                time.sleep(0.05)

    print(
        f"Scheduled {len(processes)} ablation jobs on GPUs {gpus}. "
        f"Checkpoints: {args.ckpt_dir}",
        flush=True,
    )
    for p in processes:
        p.join()
    print("All ablation experiments finished.", flush=True)


if __name__ == "__main__":
    main()
