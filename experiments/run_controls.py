#!/usr/bin/env python3
"""RQ2: Parameter-matched conditional-modulation controls and routing controls.

Supports two experiment suites from Section 4.2:

1. ``--suite matched`` (Table 2 — Matched conditional-modulation controls):
   Compares ``none``, ``global_se``, ``local_se``, ``local_film``,
   ``gated_residual``, and ``dpr`` inserted at the same late-stage location
   on PatchTST, Crossformer, and WPMixer across Illness, COVID19, VIX, ETTh1.

2. ``--suite routing`` (Table 4 — Three-seed routing controls):
   Compares ``none``, ``static_routing``, ``gated_ffn``, and ``dpr`` on PatchTST
   across Illness (24->24), COVID19 (36->7), and ETTh1 (96->96) using validation-MSE
   learning-rate selection (lr in {2e-4, 5e-4, 1e-3}) and paired host initialization
   over seeds 2023, 2024, and 2025.

Examples:
    python experiments/run_controls.py --suite matched --models PatchTST --datasets Illness
    python experiments/run_controls.py --suite routing --gpus 0 1 2 3
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import queue
import random
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments._common import (  # noqa: E402
    PATCH_BACKBONES,
    build_backbone_config,
    ensure_src_on_path,
    resolve_gpus,
)

MATCHED_MODELS = ["PatchTST", "Crossformer", "WPMixer"]
MATCHED_ADAPTERS = ["none", "global_se", "local_se", "local_film", "gated_residual", "dpr"]
MATCHED_TASKS: List[Tuple[str, int, int, int]] = [
    ("Illness", 7, 24, 24),
    ("COVID19", 8, 36, 7),
    ("VIX", 1, 96, 96),
    ("ETTh1", 7, 96, 96),
]

ROUTING_ADAPTERS = ["none", "static_routing", "gated_ffn", "dpr"]
ROUTING_TASKS: List[Tuple[str, int, int, int]] = [
    ("Illness", 7, 24, 24),
    ("COVID19", 8, 36, 7),
    ("ETTh1", 7, 96, 96),
]
ROUTING_LRS = [2e-4, 5e-4, 1e-3]
ROUTING_SEEDS = [2023, 2024, 2025]


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _seed_all(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _run_matched_worker(
    model_name: str,
    adapter: str,
    dataset_name: str,
    num_features: int,
    input_len: int,
    output_len: int,
    seed: int,
    batch_size: int,
    num_epochs: int,
    num_workers: int,
    out_dir: Path,
) -> None:
    ensure_src_on_path()
    from basicts import BasicTSLauncher
    from basicts.configs import BasicTSForecastingConfig, DPRConfig
    from basicts.runners.callback import AddAuxiliaryLoss, EarlyStopping

    model_cls, model_cfg, use_timestamps = build_backbone_config(
        model_name, input_len, output_len, num_features, dataset_name
    )

    callbacks = [EarlyStopping(patience=10)]
    if adapter == "none":
        model_cfg.dpr = DPRConfig(enabled=False)
    else:
        is_patch = model_name in PATCH_BACKBONES
        kernels = (1,) if is_patch else (3, 7)
        use_basis = adapter in ("dpr", "static_routing")
        model_cfg.dpr = DPRConfig(
            enabled=True,
            adapter_type=adapter,
            num_patterns=8,
            orth_lambda=1e-4 if use_basis else 0.0,
            use_multiscale=not is_patch,
            conv_kernels=kernels,
            identity_init=True,
        )
        if use_basis:
            callbacks.append(AddAuxiliaryLoss(losses=["dpr_orth"]))

    save_dir = out_dir / f"{model_name}_{adapter}_{dataset_name}_L{input_len}_H{output_len}_s{seed}"
    cfg = BasicTSForecastingConfig(
        model=model_cls,
        model_config=model_cfg,
        dataset_name=dataset_name,
        input_len=input_len,
        output_len=output_len,
        use_timestamps=use_timestamps,
        use_clean_targets=False,
        gpus="0",
        ckpt_save_dir=str(save_dir),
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


def _run_routing_worker(
    adapter: str,
    dataset_name: str,
    num_features: int,
    input_len: int,
    output_len: int,
    lr: float,
    seed: int,
    phase: str,
    batch_size: int,
    num_epochs: int,
    out_dir: Path,
) -> None:
    """Single validation-selected routing control run with paired PatchTST initialization."""
    ensure_src_on_path()
    import torch
    from easytorch.device import set_device_type
    from basicts.configs import BasicTSForecastingConfig, DPRConfig
    from basicts.models.PatchTST import PatchTSTConfig, PatchTSTForForecasting
    from basicts.runners import BasicTSRunner
    from basicts.runners.callback import AddAuxiliaryLoss, BasicTSCallback, EarlyStopping

    set_device_type("gpu")
    job_dir = out_dir / f"PatchTST_{adapter}_{dataset_name}_L{input_len}_H{output_len}_lr{lr:g}_s{seed}"
    job_dir.mkdir(parents=True, exist_ok=True)
    result_path = job_dir / "result.json"

    existing = json.loads(result_path.read_text()) if result_path.is_file() else None
    if existing is not None and (phase == "search" or "test" in existing):
        return

    class PairedEpochs(BasicTSCallback):
        def on_epoch_start(self, runner, epoch, **kwargs):
            _seed_all(seed * 1000 + epoch)
            gen = torch.Generator().manual_seed(seed * 1000 + epoch)
            runner.train_data_loader.generator = gen
            runner.train_data_loader.sampler.generator = gen

    class IsolatedRunner(BasicTSRunner):
        def _get_ckpt_save_dir(self, cfg):
            return str(job_dir / "model")

        def on_train_start(self):
            super().on_train_start()
            self.test_data_loader = None
            self.is_test_initialized = False

    use_basis = adapter in ("dpr", "static_routing")
    mc = PatchTSTConfig(
        input_len=input_len,
        output_len=output_len,
        num_features=num_features,
        dpr=DPRConfig(
            enabled=adapter != "none",
            adapter_type="dpr" if adapter == "none" else adapter,
            num_patterns=8,
            orth_lambda=1e-4 if use_basis else 0.0,
            conv_kernels=(1,),
            use_multiscale=False,
            identity_init=True,
        ),
    )

    def _make_cfg() -> BasicTSForecastingConfig:
        callbacks = [EarlyStopping(patience=10), PairedEpochs()]
        if use_basis:
            callbacks.append(AddAuxiliaryLoss(losses=["dpr_orth"]))
        return BasicTSForecastingConfig(
            model=PatchTSTForForecasting,
            model_config=mc,
            dataset_name=dataset_name,
            input_len=input_len,
            output_len=output_len,
            use_timestamps=False,
            use_clean_targets=False,
            gpus="0",
            ckpt_save_dir=str(job_dir / "model"),
            num_epochs=num_epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            seed=seed,
            loss="MAE",
            target_metric="MSE",
            lr=lr,
            optimizer_params={"lr": lr, "weight_decay": 5e-4},
            train_data_num_workers=0,
            val_data_num_workers=0,
            test_data_num_workers=0,
            train_data_pin_memory=True,
            val_data_pin_memory=True,
            test_data_pin_memory=True,
            eval_after_train=False,
            test_interval=1000000,
            metrics=["MSE", "MAE"],
            deterministic=True,
            cudnn_benchmark=False,
            cudnn_determinstic=True,
            save_results=False,
            rescale=False,
            norm_each_channel=True,
        )

    if existing is None:
        runner = IsolatedRunner(_make_cfg())
        runner.init_logger(logger_name="DPR-controls", log_file_name="training")
        _seed_all(seed)
        # Guarantee identical host initialization across adapters for the same seed.
        base_cfg = dataclasses.replace(mc, dpr=DPRConfig(enabled=False))
        base_model = PatchTSTForForecasting(base_cfg)
        missing, unexpected = runner.model.load_state_dict(base_model.state_dict(), strict=False)
        assert not unexpected and all(k.startswith("dpr.") for k in missing)
        del base_model

        runner.train()
        best_path = Path(runner.ckpt_save_dir) / f"{runner.model_name}_best_val_MSE.pt"
        ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        adapter_mod = getattr(runner.model, "dpr", None)
        existing = {
            "adapter": adapter,
            "dataset": dataset_name,
            "input_len": input_len,
            "output_len": output_len,
            "lr": lr,
            "seed": seed,
            "checkpoint": str(best_path),
            "validation_mse": float(ckpt["best_metrics"]["val/MSE"]),
            "parameters": sum(p.numel() for p in runner.model.parameters()),
            "adapter_parameters": sum(p.numel() for p in adapter_mod.parameters())
            if adapter_mod is not None
            else 0,
        }
        _atomic_json(result_path, existing)

    if phase == "final":
        # Fresh runner avoids re-registering test meters in the same BasicTSRunner instance.
        eval_runner = IsolatedRunner(_make_cfg())
        eval_runner.init_logger(logger_name="DPR-controls-eval", log_file_name="eval")
        eval_runner.eval(existing["checkpoint"])
        existing["test"] = {
            metric: float(eval_runner.meter_pool.get_value(f"test/{metric}"))
            for metric in ("MSE", "MAE")
        }
        _atomic_json(result_path, existing)


def _dispatch_subprocesses(
    commands: List[Tuple[str, List[str], Path]], gpus: List[int], jobs_per_gpu: int
) -> None:
    gpu_q: queue.Queue[int] = queue.Queue()
    for _ in range(jobs_per_gpu):
        for gid in gpus:
            gpu_q.put(gid)

    def run_one(item: Tuple[str, List[str], Path]) -> Tuple[str, int]:
        label, cmd, log_path = item
        gid = gpu_q.get()
        try:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gid)
            env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[Start] {label} on GPU {gid}", flush=True)
            with log_path.open("w") as log_f:
                rc = subprocess.call(cmd, cwd=REPO_ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT)
            print(f"[{'Done' if rc == 0 else 'FAIL'}] {label} (rc={rc})", flush=True)
            return label, rc
        finally:
            gpu_q.put(gid)

    with ThreadPoolExecutor(max_workers=len(gpus) * jobs_per_gpu) as pool:
        results = list(pool.map(run_one, commands))
    failed = [label for label, rc in results if rc != 0]
    if failed:
        raise RuntimeError(f"{len(failed)} control job(s) failed: {failed}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--suite",
        choices=["matched", "routing"],
        default="matched",
        help="'matched': Table 2 modulation controls; 'routing': Table 4 3-seed routing controls.",
    )
    ap.add_argument("--models", nargs="+", choices=MATCHED_MODELS, default=MATCHED_MODELS)
    ap.add_argument(
        "--adapters",
        nargs="+",
        default=None,
        help="Subset of adapters to run (defaults to the full suite list).",
    )
    ap.add_argument("--datasets", nargs="+", default=None, help="Subset of datasets to run.")
    ap.add_argument("--seed", type=int, default=42, help="Seed for --suite matched.")
    ap.add_argument("--seeds", type=int, nargs="+", default=ROUTING_SEEDS, help="Seeds for --suite routing.")
    ap.add_argument("--lrs", type=float, nargs="+", default=ROUTING_LRS, help="LR grid for --suite routing.")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--gpus", type=int, nargs="+", default=None)
    ap.add_argument("--jobs-per-gpu", type=int, default=2)
    ap.add_argument("--output-dir", type=Path, default=None)
    # Internal worker dispatch flag
    ap.add_argument("--worker-spec", default=None, help=argparse.SUPPRESS)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(REPO_ROOT)

    if args.worker_spec:
        spec = json.loads(args.worker_spec)
        if spec["suite"] == "matched":
            _run_matched_worker(
                model_name=spec["model"],
                adapter=spec["adapter"],
                dataset_name=spec["dataset"],
                num_features=spec["num_features"],
                input_len=spec["input_len"],
                output_len=spec["output_len"],
                seed=spec["seed"],
                batch_size=spec["batch_size"],
                num_epochs=spec["epochs"],
                num_workers=spec["num_workers"],
                out_dir=Path(spec["out_dir"]),
            )
        else:
            _run_routing_worker(
                adapter=spec["adapter"],
                dataset_name=spec["dataset"],
                num_features=spec["num_features"],
                input_len=spec["input_len"],
                output_len=spec["output_len"],
                lr=spec["lr"],
                seed=spec["seed"],
                phase=spec["phase"],
                batch_size=spec["batch_size"],
                num_epochs=spec["epochs"],
                out_dir=Path(spec["out_dir"]),
            )
        return

    gpus = resolve_gpus(args.gpus)
    out_dir = args.output_dir or (REPO_ROOT / "checkpoints" / f"controls_{args.suite}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = REPO_ROOT / "logs" / f"controls_{args.suite}"

    if args.suite == "matched":
        adapters = args.adapters or MATCHED_ADAPTERS
        tasks = [t for t in MATCHED_TASKS if args.datasets is None or t[0] in args.datasets]
        commands = []
        for model_name in args.models:
            for ds, nf, il, ol in tasks:
                for adapter in adapters:
                    spec = {
                        "suite": "matched",
                        "model": model_name,
                        "adapter": adapter,
                        "dataset": ds,
                        "num_features": nf,
                        "input_len": il,
                        "output_len": ol,
                        "seed": args.seed,
                        "batch_size": args.batch_size,
                        "epochs": args.epochs,
                        "num_workers": args.num_workers,
                        "out_dir": str(out_dir),
                    }
                    label = f"{model_name}_{adapter}_{ds}_{il}to{ol}"
                    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-spec", json.dumps(spec)]
                    commands.append((label, cmd, log_dir / f"{label}.log"))
        _dispatch_subprocesses(commands, gpus, args.jobs_per_gpu)
        print(f"Matched controls finished. Results under {out_dir}", flush=True)
        return

    # Routing controls: Phase 1 (validation-MSE LR search on first seed) -> Phase 2 (all seeds eval)
    adapters = args.adapters or ROUTING_ADAPTERS
    tasks = [t for t in ROUTING_TASKS if args.datasets is None or t[0] in args.datasets]
    sel_seed = args.seeds[0]

    search_cmds = []
    for ds, nf, il, ol in tasks:
        for adapter in adapters:
            for lr in args.lrs:
                spec = {
                    "suite": "routing",
                    "adapter": adapter,
                    "dataset": ds,
                    "num_features": nf,
                    "input_len": il,
                    "output_len": ol,
                    "lr": lr,
                    "seed": sel_seed,
                    "phase": "search",
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "out_dir": str(out_dir),
                }
                label = f"search_PatchTST_{adapter}_{ds}_lr{lr:g}_s{sel_seed}"
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-spec", json.dumps(spec)]
                search_cmds.append((label, cmd, log_dir / f"{label}.log"))
    _dispatch_subprocesses(search_cmds, gpus, args.jobs_per_gpu)

    selected: Dict[str, float] = {}
    for ds, nf, il, ol in tasks:
        for adapter in adapters:
            candidates = []
            for lr in args.lrs:
                res_path = (
                    out_dir
                    / f"PatchTST_{adapter}_{ds}_L{il}_H{ol}_lr{lr:g}_s{sel_seed}"
                    / "result.json"
                )
                rec = json.loads(res_path.read_text())
                candidates.append((rec["validation_mse"], lr))
            best_val, best_lr = min(candidates)
            selected[f"{adapter}|{ds}"] = best_lr
            print(f"[Select] PatchTST/{adapter}/{ds}: lr={best_lr:g} (val MSE={best_val:.4f})", flush=True)

    final_cmds = []
    for ds, nf, il, ol in tasks:
        for adapter in adapters:
            best_lr = selected[f"{adapter}|{ds}"]
            for seed in args.seeds:
                spec = {
                    "suite": "routing",
                    "adapter": adapter,
                    "dataset": ds,
                    "num_features": nf,
                    "input_len": il,
                    "output_len": ol,
                    "lr": best_lr,
                    "seed": seed,
                    "phase": "final",
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "out_dir": str(out_dir),
                }
                label = f"final_PatchTST_{adapter}_{ds}_lr{best_lr:g}_s{seed}"
                cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-spec", json.dumps(spec)]
                final_cmds.append((label, cmd, log_dir / f"{label}.log"))
    _dispatch_subprocesses(final_cmds, gpus, args.jobs_per_gpu)

    summary: Dict[str, Any] = {}
    for ds, nf, il, ol in tasks:
        for adapter in adapters:
            best_lr = selected[f"{adapter}|{ds}"]
            mses, maes = [], []
            for seed in args.seeds:
                res_path = (
                    out_dir
                    / f"PatchTST_{adapter}_{ds}_L{il}_H{ol}_lr{best_lr:g}_s{seed}"
                    / "result.json"
                )
                rec = json.loads(res_path.read_text())
                mses.append(rec["test"]["MSE"])
                maes.append(rec["test"]["MAE"])
            summary[f"{ds}/{adapter}"] = {
                "selected_lr": best_lr,
                "MSE_mean": statistics.mean(mses),
                "MSE_std": statistics.stdev(mses) if len(mses) > 1 else 0.0,
                "MAE_mean": statistics.mean(maes),
                "MAE_std": statistics.stdev(maes) if len(maes) > 1 else 0.0,
            }
            s = summary[f"{ds}/{adapter}"]
            print(
                f"  {ds:10s} {adapter:15s} lr={best_lr:g} | "
                f"MSE={s['MSE_mean']:.4f}±{s['MSE_std']:.4f}  MAE={s['MAE_mean']:.4f}±{s['MAE_std']:.4f}",
                flush=True,
            )
    _atomic_json(out_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
