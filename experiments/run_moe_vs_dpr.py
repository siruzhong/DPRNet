#!/usr/bin/env python3
"""RQ4c: Controlled routing comparison — DPRNet vs. w/o DPR vs. Sparse MoE (Table 7).

Compares soft basis recalibration (DPRNet) against removing DPR (w/o DPR) and
replacing DPR with 8-expert sparse Top-k MoE routing (k in {1, 2, 4}) inside the
same patch-MLP architecture.

Examples:
    python experiments/run_moe_vs_dpr.py
    python experiments/run_moe_vs_dpr.py --datasets Illness ETTh1 --variants dpr no_dpr moe_top1
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Process, Queue
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments._common import ensure_src_on_path, resolve_gpus  # noqa: E402

CKPT_SAVE_DIR = REPO_ROOT / "checkpoints" / "moe_vs_dpr"

DATASET_CONFIGS: Dict[str, Dict] = {
    "Illness": {"num_features": 7, "input_len": 24, "output_lens": [24]},
    "ETTh1": {"num_features": 7, "input_len": 96, "output_lens": [96]},
    "ExchangeRate": {"num_features": 8, "input_len": 96, "output_lens": [96]},
}

ALL_VARIANTS = ["no_dpr", "dpr", "moe_top1", "moe_top2", "moe_top4"]


def run_experiment(
    variant: str,
    dataset_name: str,
    num_features: int,
    input_len: int,
    output_len: int,
    gpu_id: str,
    ckpt_dir: Path,
    seed: int = 42,
    batch_size: int = 64,
    num_epochs: int = 100,
    num_workers: int = 4,
) -> None:
    ensure_src_on_path()
    from basicts import BasicTSLauncher
    from basicts.configs import BasicTSForecastingConfig
    from basicts.models.DPRNet import DPRNetConfig, DPRNetForForecasting
    from basicts.models.MoEDPRNet import MoEDPRNetConfig, MoEDPRNetForForecasting
    from basicts.runners.callback import AddAuxiliaryLoss, EarlyStopping

    common = dict(
        input_len=input_len,
        output_len=output_len,
        num_features=num_features,
        patch_len=16,
        patch_stride=8,
        hidden_size=256,
        num_mlp_layers=2,
        mlp_expansion=2.0,
        mlp_dropout=0.1,
        head_dropout=0.0,
        use_revin=True,
    )

    callbacks = [EarlyStopping(patience=10)]
    if variant == "dpr":
        cfg = DPRNetConfig(
            **common,
            use_dpr=True,
            num_patterns=8,
            use_multiscale=True,
            identity_init=True,
            orth_lambda=1e-4,
        )
        model_class = DPRNetForForecasting
        callbacks.append(AddAuxiliaryLoss(losses=["dpr_orth"]))
    elif variant == "no_dpr":
        cfg = DPRNetConfig(
            **common,
            use_dpr=False,
            num_patterns=8,
            use_multiscale=True,
            identity_init=True,
            orth_lambda=0.0,
        )
        model_class = DPRNetForForecasting
    elif variant.startswith("moe_top"):
        top_k = int(variant.replace("moe_top", ""))
        cfg = MoEDPRNetConfig(
            **common,
            num_experts=8,
            top_k=top_k,
            noisy_gating=True,
            moe_loss_coef=0.01,
        )
        model_class = MoEDPRNetForForecasting
        callbacks.append(AddAuxiliaryLoss(losses=["moe_loss"]))
    else:
        raise ValueError(f"Unknown variant: {variant}")

    basic_cfg = BasicTSForecastingConfig(
        model=model_class,
        model_config=cfg,
        dataset_name=dataset_name,
        input_len=input_len,
        output_len=output_len,
        use_timestamps=False,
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
    BasicTSLauncher.launch_training(basic_cfg)


def _worker(
    gpu_queue: Queue,
    variant: str,
    dataset_name: str,
    num_features: int,
    input_len: int,
    output_len: int,
    ckpt_dir: Path,
    seed: int,
    batch_size: int,
    num_epochs: int,
    num_workers: int,
) -> None:
    gpu_id = None
    task_id = f"{variant} | {dataset_name} | {input_len}->{output_len}"
    try:
        gpu_id = gpu_queue.get()
        print(f"[Start] {task_id} on GPU {gpu_id}", flush=True)
        run_experiment(
            variant,
            dataset_name,
            num_features,
            input_len,
            output_len,
            str(gpu_id),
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
    ap.add_argument("--datasets", nargs="+", choices=list(DATASET_CONFIGS), default=["Illness", "ETTh1"])
    ap.add_argument("--variants", nargs="+", choices=ALL_VARIANTS, default=ALL_VARIANTS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--gpus", type=int, nargs="+", default=None)
    ap.add_argument("--jobs-per-gpu", type=int, default=2)
    ap.add_argument("--ckpt-dir", type=Path, default=CKPT_SAVE_DIR)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(REPO_ROOT)
    gpus = resolve_gpus(args.gpus)

    gpu_queue: Queue = Queue()
    for _ in range(args.jobs_per_gpu):
        for gid in gpus:
            gpu_queue.put(gid)

    processes: List[Process] = []
    for ds_name in args.datasets:
        ds_cfg = DATASET_CONFIGS[ds_name]
        for output_len in ds_cfg["output_lens"]:
            for variant in args.variants:
                p = Process(
                    target=_worker,
                    args=(
                        gpu_queue,
                        variant,
                        ds_name,
                        ds_cfg["num_features"],
                        ds_cfg["input_len"],
                        output_len,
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
        f"Scheduled {len(processes)} MoE-vs-DPR jobs on GPUs {gpus}. "
        f"Checkpoints: {args.ckpt_dir}",
        flush=True,
    )
    for p in processes:
        p.join()
    print("All MoE vs. DPR experiments finished.", flush=True)


if __name__ == "__main__":
    main()
