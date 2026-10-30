"""
factory.py
──────────
Builds the process-wide ModerationPipeline from settings and records which
models actually loaded, so readiness is visible via ``GET /health``.

Modes (``PIPELINE_MODE``)
─────────────────────────
- ``real`` (default): SER v2 (single-file ONNX), Whisper, DistilBERT toxicity.
  A model that fails to load is reported with its error and the runtime is
  marked not ready — there is no silent fallback to a mock.
- ``mock``: deterministic mock services.  Must be opted into explicitly and
  is reported as ``mode="mock"`` everywhere.

The runtime is built lazily on first use (or eagerly from the app lifespan)
and cached; model loading is blocking, so async callers should use
:func:`get_pipeline_runtime_async`.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional

from config.settings import Settings, settings as global_settings
from utils.logger import logger
from services.vad import vad_engine_name
from pipeline.asr_service import (
    ASRService,
    FasterWhisperASRService,
    MockASRService,
    WhisperASRService,
)
from pipeline.moderation_pipeline import ModerationPipeline
from config.pipeline_config import PipelineConfig
from pipeline.ser_service import MockSERInference, RealSERInference, SERInference
from pipeline.toxicity_service import MockToxicityInference, RealToxicityInference, ToxicityInference

# shield_models lives at the repository root, next to backend/.
_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ModelStatus:
    """Load state of one pipeline stage."""

    loaded: bool
    implementation: str
    mock: bool = False
    detail: Optional[str] = None
    error: Optional[str] = None


@dataclass
class PipelineRuntime:
    """The default pipeline plus the load status of each stage."""

    mode: str
    models: Dict[str, ModelStatus]
    pipeline: Optional[ModerationPipeline] = None
    executor: Optional[ThreadPoolExecutor] = field(default=None, repr=False)
    # Effective decision settings (see engine_config); None when not built from settings.
    config: Optional[Dict[str, object]] = None

    @property
    def ready(self) -> bool:
        return self.pipeline is not None and all(m.loaded for m in self.models.values())

    def describe(self) -> dict:
        """JSON-serialisable summary for health endpoints."""
        return {
            "mode": self.mode,
            "ready": self.ready,
            "models": {name: asdict(status) for name, status in self.models.items()},
            "config": self.config,
        }

    def failure_summary(self) -> str:
        failed = [f"{n}: {m.error}" for n, m in self.models.items() if not m.loaded]
        return "; ".join(failed) or "pipeline not initialised"


def _ensure_shield_models_importable() -> None:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))


def _load_stage(name: str, loader: Callable[[], tuple]) -> tuple:
    """Run ``loader`` -> (service, ModelStatus); capture failures as status."""
    try:
        return loader()
    except Exception as exc:  # noqa: BLE001 — any load failure must be reported, not raised
        logger.error(f"[PipelineFactory] {name} failed to load: {exc}")
        return None, ModelStatus(loaded=False, implementation="unavailable", error=str(exc))


def engine_config(cfg: Settings, pipeline_cfg: PipelineConfig) -> Dict[str, object]:
    """Decision settings shown by ``GET /health`` as ``pipeline.config``.

    Thresholds come from the PipelineConfig the pipeline actually runs with, so
    ``fusion_mute_threshold`` is the thresholds file's ``fusion_theta`` when
    PIPELINE_THRESHOLDS_FILE is in use.  The frontend's Settings → Decision
    Rules table parses these keys (frontend/src/hooks/useHealthCheck.ts).
    """
    return {
        "toxicity_model": cfg.PIPELINE_TOXICITY_MODEL,
        "asr_fallback": cfg.asr_fallback_mode,
        "transcribe_all": cfg.PIPELINE_TRANSCRIBE_ALL,
        "partial_asr": cfg.PIPELINE_PARTIAL_ASR,
        "vad_engine": vad_engine_name(cfg),
        "input_normalize": cfg.PIPELINE_INPUT_NORMALIZE,
        "toxicity_threshold": pipeline_cfg.toxicity_threshold,
        "offensive_threshold": pipeline_cfg.offensive_threshold,
        "fusion_mute_threshold": pipeline_cfg.mute_fusion_threshold,
        "fusion_mask_threshold": pipeline_cfg.mask_fusion_threshold,
        "toxic_mask_ignores_emotion": pipeline_cfg.toxic_mask_ignores_emotion,
    }


def build_mock_runtime(cfg: Settings = global_settings) -> PipelineRuntime:
    logger.warning("[PipelineFactory] PIPELINE_MODE=mock — moderation decisions are NOT model-based.")
    ser, asr, tox = MockSERInference(), MockASRService(), MockToxicityInference()
    models = {
        stage: ModelStatus(loaded=True, implementation=type(svc).__name__, mock=True)
        for stage, svc in (("ser", ser), ("asr", asr), ("toxicity", tox))
    }
    pipeline = ModerationPipeline(ser=ser, asr=asr, toxicity=tox)
    return PipelineRuntime(
        mode="mock", models=models, pipeline=pipeline, config=engine_config(cfg, pipeline.config)
    )


def ser_trigger_threshold(cfg: Settings) -> Optional[float]:
    """SER trigger threshold for the selected head.

    The ``binary`` head (D24) was tuned on its own validation run, so it uses
    the threshold in its metadata (``None``) unless
    ``PIPELINE_SER_AGGRESSION_THRESHOLD`` is set explicitly; the 0.50 default
    belongs to the 7-class heads (D15).
    """
    if cfg.PIPELINE_SER_MODEL == "binary" and "PIPELINE_SER_AGGRESSION_THRESHOLD" not in cfg.model_fields_set:
        return None
    return cfg.PIPELINE_SER_AGGRESSION_THRESHOLD


def ser_window_seconds(cfg: Settings) -> float:
    """SER analysis window for the selected head.

    Like the threshold, the ``binary`` head's window was chosen with it on
    validation (D24) and is read from its metadata (``window_seconds``) unless
    ``PIPELINE_SER_WINDOW_SECONDS`` is set explicitly; the 1.5 s default
    belongs to the 7-class heads (D14).
    """
    if cfg.PIPELINE_SER_MODEL == "binary" and "PIPELINE_SER_WINDOW_SECONDS" not in cfg.model_fields_set:
        _ensure_shield_models_importable()
        try:
            from shield_models.inference.ser_inference import BINARY_META_PATH

            return float(json.loads(BINARY_META_PATH.read_text())["window_seconds"])
        except (ImportError, OSError, KeyError, ValueError) as exc:
            logger.warning(f"[factory] binary SER window unavailable ({exc}); using "
                           f"PIPELINE_SER_WINDOW_SECONDS={cfg.PIPELINE_SER_WINDOW_SECONDS}")
    return cfg.PIPELINE_SER_WINDOW_SECONDS


def build_real_runtime(cfg: Settings) -> PipelineRuntime:
    _ensure_shield_models_importable()
    executor = ThreadPoolExecutor(
        max_workers=cfg.PIPELINE_INFERENCE_THREADS, thread_name_prefix="shield-inference"
    )

    def load_ser() -> tuple:
        from shield_models.inference.ser_inference import SERInference as SEREngine

        engine = SEREngine(
            trigger_threshold=ser_trigger_threshold(cfg),
            temperature_condition=cfg.PIPELINE_SER_TEMPERATURE,
            variant=cfg.PIPELINE_SER_MODEL,
        )
        detail = (
            f"{engine.model_path.name}, T({engine.temperature_condition})={engine.temperature:.3f}, "
            f"trigger P({'|'.join(engine.trigger_labels)})>={engine.trigger_threshold:.2f}"
        )
        return RealSERInference(engine, executor), ModelStatus(True, "RealSERInference", detail=detail)

    def load_asr() -> tuple:
        from shield_models.model_cache import resolve_faster_whisper, resolve_whisper

        if cfg.ASR_ENGINE == "faster":
            name = cfg.FASTER_WHISPER_MODEL
            model = resolve_faster_whisper(name, cfg.SHIELD_MODELS_CACHE_DIR)
            asr = FasterWhisperASRService(
                model=model,
                executor=executor,
                cpu_threads=cfg.ASR_CPU_THREADS,
                compute_type=cfg.FASTER_WHISPER_COMPUTE_TYPE,
            )
            asr.load()
            source = "local cache" if model != name else "download cache"
            return asr, ModelStatus(
                True,
                "FasterWhisperASRService",
                detail=f"faster-whisper-{name} {cfg.FASTER_WHISPER_COMPUTE_TYPE} ({source})",
            )

        # A cached checkpoint path loads offline; a bare size downloads on first use.
        model = resolve_whisper(cfg.WHISPER_MODEL_SIZE, cfg.SHIELD_MODELS_CACHE_DIR)
        asr = WhisperASRService(model_size=model, executor=executor)
        asr.load()
        source = "local cache" if model != cfg.WHISPER_MODEL_SIZE else "download cache"
        return asr, ModelStatus(
            True, "WhisperASRService", detail=f"whisper-{cfg.WHISPER_MODEL_SIZE} ({source})"
        )

    def load_toxicity() -> tuple:
        if cfg.PIPELINE_TOXICITY_MODEL == "phase2":
            # Multi-source rebuild: own tokenizer, text cleaning and Platt calibration
            # (shield_models/exported/phase2/), same predict() contract.
            from shield_models.toxicity.phase2_inference import ToxicityInference as Phase2Engine

            engine = Phase2Engine()
        else:
            from shield_models.inference.toxicity_inference import ToxicityInference as ToxicityEngine

            engine = ToxicityEngine(models_cache_dir=cfg.SHIELD_MODELS_CACHE_DIR, variant=cfg.PIPELINE_TOXICITY_MODEL)
        tox = RealToxicityInference(
            engine,
            executor,
            toxic_threshold=cfg.PIPELINE_TOXICITY_THRESHOLD,
            offensive_threshold=cfg.PIPELINE_OFFENSIVE_THRESHOLD,
        )
        return tox, ModelStatus(True, "RealToxicityInference", detail=engine.model_path.name)

    ser, ser_status = _load_stage("ser", load_ser)
    asr, asr_status = _load_stage("asr", load_asr)
    tox, tox_status = _load_stage("toxicity", load_toxicity)

    pipeline_cfg = build_pipeline_config(cfg)
    runtime = PipelineRuntime(
        mode="real",
        models={"ser": ser_status, "asr": asr_status, "toxicity": tox_status},
        executor=executor,
        config=engine_config(cfg, pipeline_cfg),
    )
    if all(s is not None for s in (ser, asr, tox)):
        runtime.pipeline = ModerationPipeline(ser=ser, asr=asr, toxicity=tox, config=pipeline_cfg)
    else:
        logger.error(f"[PipelineFactory] Pipeline NOT ready — {runtime.failure_summary()}")
    return runtime


def resolve_mute_fusion_threshold(cfg: Settings) -> float:
    """PIPELINE_FUSION_MUTE_THRESHOLD, or the calibrated fusion_theta when
    PIPELINE_THRESHOLDS_FILE points at an existing thresholds.json."""
    path = cfg.PIPELINE_THRESHOLDS_FILE
    if not path:
        return cfg.PIPELINE_FUSION_MUTE_THRESHOLD
    path = Path(path)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    if not path.exists():
        logger.warning(
            f"[PipelineFactory] PIPELINE_THRESHOLDS_FILE={path} not found — "
            f"using PIPELINE_FUSION_MUTE_THRESHOLD={cfg.PIPELINE_FUSION_MUTE_THRESHOLD}."
        )
        return cfg.PIPELINE_FUSION_MUTE_THRESHOLD
    _ensure_shield_models_importable()
    from shield_models.pipeline.thresholds import load_thresholds

    theta = load_thresholds(path)["fusion_theta"]
    logger.info(f"[PipelineFactory] Mute fusion threshold from {path.name}: fusion_theta={theta:.3f}")
    return theta


def build_pipeline_config(cfg: Settings) -> PipelineConfig:
    """PipelineConfig built from ``cfg`` (rather than import-time defaults)."""
    mute = resolve_mute_fusion_threshold(cfg)
    return PipelineConfig(
        ser_trigger_threshold=cfg.PIPELINE_SER_TRIGGER_THRESHOLD,
        ser_timeout_seconds=cfg.PIPELINE_SER_TIMEOUT_SECONDS,
        ser_window_seconds=ser_window_seconds(cfg),
        asr_window_seconds=cfg.PIPELINE_ASR_WINDOW_SECONDS,
        asr_timeout_seconds=cfg.PIPELINE_ASR_TIMEOUT_SECONDS,
        whisper_model_size=cfg.WHISPER_MODEL_SIZE,
        toxicity_threshold=cfg.PIPELINE_TOXICITY_THRESHOLD,
        offensive_threshold=cfg.PIPELINE_OFFENSIVE_THRESHOLD,
        toxicity_timeout_seconds=cfg.PIPELINE_TOXICITY_TIMEOUT_SECONDS,
        emotion_weight=cfg.PIPELINE_EMOTION_WEIGHT,
        toxicity_weight=cfg.PIPELINE_TOXICITY_WEIGHT,
        mute_fusion_threshold=mute,
        mask_fusion_threshold=min(cfg.PIPELINE_FUSION_MASK_THRESHOLD, mute),
        toxic_mask_ignores_emotion=cfg.PIPELINE_TOXIC_MASK_IGNORES_EMOTION,
    )


def build_pipeline(
    ser: SERInference, asr: ASRService, toxicity: ToxicityInference, cfg: Settings
) -> ModerationPipeline:
    return ModerationPipeline(ser=ser, asr=asr, toxicity=toxicity, config=build_pipeline_config(cfg))


def build_runtime_from_settings(cfg: Settings = global_settings) -> PipelineRuntime:
    if cfg.PIPELINE_MODE == "mock":
        return build_mock_runtime(cfg)
    return build_real_runtime(cfg)


# ── Process-wide singleton ─────────────────────────────────────────────────────

_runtime: Optional[PipelineRuntime] = None
_runtime_lock = threading.Lock()


def get_pipeline_runtime() -> PipelineRuntime:
    """Return the cached runtime, building it on first call (blocking)."""
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                _runtime = build_runtime_from_settings()
    return _runtime


async def get_pipeline_runtime_async() -> PipelineRuntime:
    """Async-safe accessor: builds the runtime in a worker thread if needed."""
    if _runtime is not None:
        return _runtime
    return await asyncio.to_thread(get_pipeline_runtime)


def set_pipeline_runtime(runtime: Optional[PipelineRuntime]) -> None:
    """Override the cached runtime (tests, alternative wiring)."""
    global _runtime
    with _runtime_lock:
        _runtime = runtime
