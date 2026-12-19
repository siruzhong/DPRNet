"""Shared dataset registries, backbone builders, and GPU helpers for DPR experiments."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def ensure_src_on_path() -> None:
    """Ensure repository root and ``src/`` are importable without ``pip install -e .``."""
    for path in (str(REPO_ROOT), str(SRC_DIR)):
        if path not in sys.path:
            sys.path.insert(0, path)


# Eleven core benchmarks reported in the main paper (Table 7 / Appendix A).
CORE_DATASETS: List[Tuple[str, int]] = [
    ("ETTh1", 7),
    ("ETTh2", 7),
    ("ETTm1", 7),
    ("ETTm2", 7),
    ("Weather", 21),
    ("Illness", 7),
    ("ExchangeRate", 8),
    ("COVID19", 8),
    ("VIX", 1),
    ("NABCPU", 3),
    ("Sunspots", 1),
]

ALL_DATASETS: Dict[str, int] = dict(CORE_DATASETS)

# Standard look-back window L and prediction horizons H per dataset.
DATASET_HORIZONS: Dict[str, Dict[str, List[int]]] = {
    "Illness": {"input_lens": [24], "output_lens": [24, 36, 48, 60]},
    "COVID19": {"input_lens": [36], "output_lens": [7, 14, 28, 60]},
    "NABCPU": {"input_lens": [96], "output_lens": [24, 48, 96, 192]},
    "Sunspots": {"input_lens": [36], "output_lens": [12, 24, 48, 96]},
    "default": {"input_lens": [96], "output_lens": [96, 192, 336, 720]},
}

CORE_PLUGIN_BACKBONES: List[str] = [
    "Informer",
    "Crossformer",
    "PatchTST",
    "TimesNet",
    "TimeMixer",
    "TimeFilter",
    "WPMixer",
]

STANDALONE_BASELINES: List[str] = [
    "iTransformer",
]

ALL_BACKBONES: List[str] = CORE_PLUGIN_BACKBONES + STANDALONE_BASELINES

# Patch-based hosts default to pointwise perception (k=1) so depthwise convolutions
# do not interfere with patch tokenization (Section 3.1 / Appendix C.3).
PATCH_BACKBONES = frozenset({"PatchTST", "WPMixer", "TimeFilter"})


def get_dataset_horizons(dataset_name: str) -> Dict[str, List[int]]:
    return DATASET_HORIZONS.get(dataset_name, DATASET_HORIZONS["default"])


def get_timestamp_sizes(dataset_name: str) -> List[int]:
    if dataset_name in ("ExchangeRate", "COVID19", "VIX"):
        return [1, 7, 31, 366]
    if dataset_name in ("ETTh1", "ETTh2"):
        return [24, 7, 31, 366]
    if dataset_name in ("ETTm1", "ETTm2"):
        return [96, 7, 31, 366]
    if dataset_name == "NABCPU":
        return [288, 7, 31, 366]
    if dataset_name == "Sunspots":
        return [1, 1, 1, 12]
    return [60, 7, 31, 366]


def resolve_gpus(gpus: Optional[Sequence[int]] = None) -> List[int]:
    """Return requested GPU indices or auto-detect all visible CUDA devices."""
    import torch

    visible = torch.cuda.device_count()
    if visible <= 0:
        raise RuntimeError(
            "No visible CUDA device detected. Check nvidia-smi and CUDA_VISIBLE_DEVICES."
        )
    if gpus is None:
        return list(range(visible))
    resolved = [int(g) for g in gpus]
    for gid in resolved:
        if gid < 0 or gid >= visible:
            raise ValueError(f"Requested GPU {gid} out of range for {visible} visible device(s).")
    return resolved


def checkpoint_model_dir(model_name: str) -> str:
    """Map logical model name to BasicTS checkpoint folder name."""
    if model_name in ("Informer", "Crossformer"):
        return model_name
    return f"{model_name}ForForecasting"


def parse_kernel_tuple(text: str) -> Tuple[int, ...]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Invalid kernel specification: {text!r}")
    return tuple(int(p) for p in parts)


def format_float_tag(value: float) -> str:
    if value == 0.0:
        return "0"
    exp = f"{value:.0e}"
    return exp if "e" in exp.lower() else f"{value:g}"


def _apply_overrides(cfg: Any, overrides: Optional[Dict[str, Any]]) -> None:
    if not overrides:
        return
    for key, val in overrides.items():
        if hasattr(cfg, key):
            setattr(cfg, key, val)
        else:
            raise ValueError(f"Unknown config field {key!r} for {type(cfg).__name__}")


def build_backbone_config(
    model_name: str,
    input_len: int,
    output_len: int,
    num_features: int,
    dataset_name: str,
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[type, Any, bool]:
    """Instantiate ``(model_class, model_config, use_timestamps)`` for any supported backbone."""
    ensure_src_on_path()
    o = dict(overrides or {})

    if model_name == "Crossformer":
        from basicts.models.Crossformer import Crossformer, CrossformerConfig

        cfg = CrossformerConfig(
            input_len=input_len,
            output_len=output_len,
            num_features=num_features,
        )
        _apply_overrides(cfg, o)
        return Crossformer, cfg, False

    if model_name == "Informer":
        from basicts.models.Informer import Informer, InformerConfig

        cfg = InformerConfig(
            input_len=input_len,
            output_len=output_len,
            label_len=max(1, output_len // 2),
            num_features=num_features,
            use_timestamps=True,
            timestamp_sizes=get_timestamp_sizes(dataset_name),
        )
        _apply_overrides(cfg, o)
        return Informer, cfg, True

    if model_name == "PatchTST":
        from basicts.models.PatchTST import PatchTSTConfig, PatchTSTForForecasting

        cfg = PatchTSTConfig(
            input_len=input_len,
            output_len=output_len,
            num_features=num_features,
        )
        _apply_overrides(cfg, o)
        return PatchTSTForForecasting, cfg, False

    if model_name == "TimesNet":
        from basicts.models.TimesNet import TimesNetConfig, TimesNetForForecasting

        cfg = TimesNetConfig(
            input_len=input_len,
            output_len=output_len,
            num_features=num_features,
            use_timestamps=True,
            timestamp_sizes=get_timestamp_sizes(dataset_name),
        )
        _apply_overrides(cfg, o)
        return TimesNetForForecasting, cfg, True

    if model_name == "TimeMixer":
        from basicts.models.TimeMixer import TimeMixerConfig, TimeMixerForForecasting

        cfg = TimeMixerConfig(
            input_len=input_len,
            output_len=output_len,
            num_features=num_features,
        )
        _apply_overrides(cfg, o)
        return TimeMixerForForecasting, cfg, False

    if model_name == "TimeFilter":
        from basicts.models.TimeFilter import TimeFilterConfig, TimeFilterForForecasting

        cfg = TimeFilterConfig(
            input_len=input_len,
            output_len=output_len,
            num_features=num_features,
            patch_len=6,
        )
        _apply_overrides(cfg, o)
        return TimeFilterForForecasting, cfg, False

    if model_name == "WPMixer":
        from basicts.models.WPMixer import WPMixerConfig, WPMixerForForecasting

        cfg = WPMixerConfig(
            input_len=input_len,
            output_len=output_len,
            num_features=num_features,
        )
        _apply_overrides(cfg, o)
        return WPMixerForForecasting, cfg, False

    if model_name == "iTransformer":
        from basicts.models.iTransformer import iTransformerConfig, iTransformerForForecasting

        cfg = iTransformerConfig(
            input_len=input_len,
            output_len=output_len,
            num_features=num_features,
        )
        _apply_overrides(cfg, o)
        return iTransformerForForecasting, cfg, False

    raise ValueError(f"Unsupported backbone: {model_name!r}. Choose from {ALL_BACKBONES}.")
