"""CLI imports heavy dependencies only for commands that require them."""

import argparse
import importlib
import json
import logging
import subprocess
import sys
from pathlib import Path


def doctor(config) -> int:
    """Print dependency, device and writable-storage diagnostics."""
    from video_highlight.storage.json_store import save_json

    checks = {"python": sys.version, "python_supported": (3, 12) <= sys.version_info[:2] < (3, 14)}
    healthy = checks["python_supported"]
    for name in (
        "torch",
        "torchvision",
        "numpy",
        "cv2",
        "pydantic",
        "yaml",
        "pandas",
        "sklearn",
        "matplotlib",
    ):
        try:
            module = importlib.import_module(name)
            checks[name] = getattr(module, "__version__", "available")
        except Exception as error:
            checks[name] = str(error)
            healthy = False
    for name in ("ffmpeg", "ffprobe"):
        executable = getattr(config.runtime, name)
        try:
            result = subprocess.run([executable, "-version"], capture_output=True, check=True)
            checks[name] = result.stdout.decode(errors="replace").splitlines()[0]
        except (OSError, subprocess.CalledProcessError) as error:
            checks[name] = str(error)
            healthy = False
    try:
        from video_highlight.core.device import available_devices

        checks["devices"] = available_devices()
    except Exception as error:
        checks["devices"] = str(error)
        healthy = False
    for name, value in config.storage:
        try:
            path = Path(value) / ".doctor-write-test.json"
            save_json(path, {"ok": True})
            path.unlink()
            checks[name] = str(value)
        except OSError as error:
            checks[name] = str(error)
            healthy = False
    checks["optional_gui"] = importlib.util.find_spec("PySide6") is not None
    checks["healthy"] = healthy
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    return 0 if healthy else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="video-highlight")
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("doctor", "gui"):
        commands.add_parser(name).add_argument("--config", type=Path)
    analyze = commands.add_parser("analyze")
    analyze.add_argument("--config", type=Path)
    analyze.add_argument("--video", required=True, type=Path)
    analyze.add_argument("--checkpoint", type=Path)
    analyze.add_argument("--model", choices=["resnet_lstm"])
    analyze.add_argument("--allow-untrained", action="store_true")
    analyze.add_argument("--output", type=Path, default=Path("artifacts/predictions.json"))
    prepare = commands.add_parser("prepare-dataset")
    prepare.add_argument("--config", type=Path)
    prepare.add_argument("--manifest", required=True, type=Path)
    prepare.add_argument("--output", type=Path, default=Path("data/processed/dataset.json"))
    train = commands.add_parser("train")
    train.add_argument("--config", type=Path)
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--resume", type=Path)
    train.add_argument("--output", type=Path, default=Path("artifacts/checkpoints/run"))
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--dataset", required=True, type=Path)
    evaluate.add_argument("--checkpoints", nargs="+", required=True, type=Path)
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--threshold", type=float, default=0.5)
    evaluate.add_argument("--output", type=Path, default=Path("artifacts/reports"))
    export = commands.add_parser("export")
    export.add_argument("--predictions", required=True, type=Path)
    export.add_argument("--output", type=Path, default=Path("artifacts/highlights"))
    export.add_argument("--ffmpeg", default="ffmpeg")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from video_highlight.core.config import load_config
    from video_highlight.core.logging import configure_logging

    configure_logging(args.log_level)
    try:
        config = load_config(getattr(args, "config", None))
        if args.command == "doctor":
            return doctor(config)
        if args.command == "analyze":
            from video_highlight.evaluation.reports import plot_scores
            from video_highlight.inference.pipeline import InferencePipeline
            from video_highlight.models.registry import default_registry
            from video_highlight.training.checkpoint import load_model

            if args.checkpoint:
                model, saved, payload = load_model(args.checkpoint)
                if args.config and (config.model != saved.model or config.video != saved.video):
                    raise ValueError("Inference model/video settings differ from checkpoint")
                config.model, config.video = saved.model, saved.video
                trained = payload.get("trained_for_highlights", False)
            else:
                if not args.allow_untrained:
                    raise ValueError("Supply --checkpoint or explicitly use --allow-untrained")
                model = default_registry().create(config.model.name, config.model)
                trained = False
            if args.model and args.model != config.model.name:
                raise ValueError("Model name differs from checkpoint")
            result = InferencePipeline(model, config, trained).analyze(args.video, args.output)
            plot_scores(result, args.output.with_suffix(".png"))
            print(args.output)
        elif args.command == "prepare-dataset":
            from video_highlight.datasets.custom import prepare_dataset

            result = prepare_dataset(args.manifest, args.output, config)
            print(f"Prepared {len(result['examples'])} examples: {args.output}")
        elif args.command == "train":
            from video_highlight.datasets.custom import CustomDataset, validate_prepared
            from video_highlight.models.registry import default_registry
            from video_highlight.training.trainer import Trainer, seed_everything

            prepared = json.loads(args.dataset.read_text("utf-8"))
            validate_prepared(prepared, verify_sources=True)
            seed_everything(config.runtime.seed)
            model = default_registry().create(
                config.model.name, config.model, load_pretrained=args.resume is None
            )
            Trainer(model, config).fit(
                CustomDataset(prepared, "train", config),
                CustomDataset(prepared, "validation", config),
                args.output,
                args.resume,
                provenance={key: prepared[key] for key in ("dataset_hash", "split_id")},
            )
            print(args.output)
        elif args.command == "evaluate":
            from video_highlight.evaluation.benchmark import benchmark

            benchmark(args.checkpoints, args.dataset, args.output, args.device, args.threshold)
            print(args.output)
        elif args.command == "export":
            from video_highlight.core.entities import Highlight, VideoMetadata
            from video_highlight.storage.json_store import save_json
            from video_highlight.video.exporter import export_clip

            result = json.loads(args.predictions.read_text("utf-8"))
            metadata = VideoMetadata.model_validate(result["metadata"])
            intervals = [Highlight.model_validate(h) for h in result["highlights"]]
            for index, interval in enumerate(intervals):
                if interval.end > metadata.duration or interval.video_id != metadata.video_id:
                    raise ValueError("Highlight does not match source video")
                interval.exported_path = export_clip(
                    metadata.path,
                    args.output / f"clip_{index:04}.mp4",
                    interval.start,
                    interval.end,
                    args.ffmpeg,
                )
            save_json(
                args.output / "highlights.json", [h.model_dump(mode="json") for h in intervals]
            )
        elif args.command == "gui":
            from video_highlight.gui.main_window import run_gui

            return run_gui(config)
        return 0
    except KeyboardInterrupt:
        logging.getLogger(__name__).warning("Operation cancelled")
        return 130
    except Exception:
        logging.getLogger(__name__).exception("Operation failed")
        return 1
