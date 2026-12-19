#!/usr/bin/env python3
"""RQ4a: Static capacity scaling vs. DPR (Figure 4 & Appendix Table 14).

Compares uniform static scaling (2x width, 2x depth, 2x both) and a
parameter-matched static baseline against +DPR on PatchTST, TimesNet, and
TimeFilter across ETTh1 (96->96), Illness (24->24), and ExchangeRate (96->96).

Outputs are saved under ``checkpoints/scaling``.

Examples:
    python experiments/run_scaling.py
    python experiments/run_scaling.py --models PatchTST --variants w2_d1 param_match
"""

from __future__ import annotations

import argparse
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
    build_backbone_config,
    ensure_src_on_path,
    resolve_gpus,
)

SCALING_CKPT_DIR = REPO_ROOT / "checkpoints" / "scaling"

SCALING_MODELS = ["PatchTST", "TimesNet", "TimeFilter"]
SCALING_TASKS = [
    ("ETTh1", 7, 96, 96),
    ("Illness", 7, 24, 24),
    ("ExchangeRate", 8, 96, 96),
]

SCALING_VARIANTS: Dict[str, Dict[str, int]] = {
    "w2_d1": {"hidden_size": 512, "intermediate_size": 2048, "num_layers": 1},
    "w1_d2": {"hidden_size": 256, "intermediate_size": 1024, "num_layers": 2},
    "w2_d2": {"hidden_size": 512, "intermediate_size": 2048, "num_layers": 2},
    "param_match": {"hidden_size": 0, "intermediate_size": 0, "num_layers": 1},
}


def get_scaling_model_config(
    model_name: str,
    input_len: int,
    output_len: int,
    num_features: int,
    dataset_name: str,
    overrides: Optional[Dict[str, int]] = None,
):
    """Map generic width/depth overrides to each backbone's field names."""
    o = dict(overrides or {})
    if model_name == "WPMixer" and o:
        h, ff = o["hidden_size"], o["intermediate_size"]
        exp = max(2, min(20, ff // max(h, 1)))
        o = {"d_model": h, "tfactor": exp, "dfactor": exp}
    elif model_name == "TimeFilter" and o:
        o = {
            "d_model": o["hidden_size"],
            "d_ff": o["intermediate_size"],
            "e_layers": o["num_layers"],
        }
    return build_backbone_config(
        model_name, input_len, output_len, num_features, dataset_name, overrides=o
    )


def _count_params(
    model_name: str,
    dataset_name: str,
    num_features: int,
    input_len: int,
    output_len: int,
    overrides: Optional[Dict[str, int]],
    use_dpr: bool,
) -> int:
    ensure_src_on_path()
    from basicts.configs import DPRConfig

    mclass, cfg, _ = get_scaling_model_config(
        model_name, input_len, output_len, num_features, dataset_name, overrides=overrides
    )
    if hasattr(cfg, "dpr"):
        cfg.dpr = DPRConfig(enabled=use_dpr)
    model = mclass(cfg).cpu()
    n = sum(p.numel() for p in model.parameters())
    del model
    return n


def find_param_matched_overrides(
    model_name: str,
    dataset_name: str,
    num_features: int,
    input_len: int,
    output_len: int,
) -> Optional[Dict[str, int]]:
    """Grid-search hidden width so the unadapted backbone matches Base+DPR parameter count."""
    target = _count_params(
        model_name, dataset_name, num_features, input_len, output_len, None, use_dpr=True
    )
    candidates = [
        32, 48, 64, 96, 128, 160, 192, 224, 256, 288, 320,
        384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024,
    ]
    best_diff = float("inf")
    best_overrides = None
    best_params = 0

    for h in candidates:
        overrides = {"hidden_size": h, "intermediate_size": max(64, h * 4), "num_layers": 1}
        try:
            params = _count_params(
                model_name, dataset_name, num_features, input_len, output_len, overrides, use_dpr=False
            )
        except Exception:
            continue
        diff = abs(params - target)
        if diff < best_diff:
            best_diff = diff
            best_params = params
            best_overrides = dict(overrides)

    if best_overrides is None or best_diff > target * 0.5:
        return None
    print(
        f"  [param_match] {model_name}/{dataset_name}: "
        f"target={target / 1e6:.3f}M -> matched={best_params / 1e6:.3f}M "
        f"(hidden={best_overrides['hidden_size']})",
        flush=True,
    )
    return best_overrides


def run_experiment(
    model_name: str,
    dataset_name: str,
    num_features: int,
    input_len: int,
    output_len: int,
    gpu_id: str,
    model_overrides: Optional[Dict[str, int]],
    ckpt_dir: Path,
    seed: int = 42,
    batch_size: int = 64,
    num_epochs: int = 100,
    num_workers: int = 4,
) -> None:
    ensure_src_on_path()
    from basicts import BasicTSLauncher
    from basicts.configs import BasicTSForecastingConfig, DPRConfig
    from basicts.runners.callback import EarlyStopping

    model_class, model_config, use_timestamps = get_scaling_model_config(
        model_name, input_len, output_len, num_features, dataset_name, overrides=model_overrides
    )
    if hasattr(model_config, "dpr"):
        model_config.dpr = DPRConfig(enabled=False)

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
        callbacks=[EarlyStopping(patience=10)],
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
    overrides: Dict[str, int],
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
            overrides,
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
    ap.add_argument("--models", nargs="+", choices=SCALING_MODELS + ["TimeMixer", "WPMixer"], default=SCALING_MODELS)
    ap.add_argument("--datasets", nargs="+", choices=[t[0] for t in SCALING_TASKS], default=[t[0] for t in SCALING_TASKS])
    ap.add_argument("--variants", nargs="+", choices=list(SCALING_VARIANTS), default=list(SCALING_VARIANTS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--gpus", type=int, nargs="+", default=None)
    ap.add_argument("--jobs-per-gpu", type=int, default=2)
    ap.add_argument("--ckpt-dir", type=Path, default=SCALING_CKPT_DIR)
    return ap.parse_args()


def main() -> None:
    import multiprocessing as mp

    args = parse_args()
    os.chdir(REPO_ROOT)
    gpus = resolve_gpus(args.gpus)
    mp.set_start_method("spawn", force=True)

    gpu_queue: Queue = Queue()
    for _ in range(args.jobs_per_gpu):
        for gid in gpus:
            gpu_queue.put(gid)

    tasks = [t for t in SCALING_TASKS if t[0] in args.datasets]
    processes: List[Process] = []
    for model_name in args.models:
        for ds_name, nf, il, ol in tasks:
            for vname in args.variants:
                if vname == "param_match":
                    overrides = find_param_matched_overrides(model_name, ds_name, nf, il, ol)
                    if overrides is None:
                        print(f"[Skip] param_match unavailable for {model_name}/{ds_name}", flush=True)
                        continue
                else:
                    overrides = dict(SCALING_VARIANTS[vname])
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
                        overrides,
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
        f"Scheduled {len(processes)} scaling experiments on GPUs {gpus}. "
        f"Checkpoints: {args.ckpt_dir}",
        flush=True,
    )
    for p in processes:
        p.join()
    print("All scaling experiments finished.", flush=True)


if __name__ == "__main__":
    main()
