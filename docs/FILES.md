# Файлы проекта

Обновлено 2026-12-09. Исходный проект расширен рабочим местом разметки и этапом A.

Основные новые модули: `annotation_document`, `annotation_repository`, `annotation_converter`,
`annotation_service`, `dataset_service`, `storage.library`, `LibraryPage`, `AnnotationPage`,
виджеты таймлайна/редактора/списка/плеера, `playback_controller`, `waveform`.

Добавлены интеграционные проверки плеера, рабочего места и библиотеки;
обновлены сущности, кеш, inference, GUI shell, конфигурация pytest и документация.

## Исходники и конфигурация

- `AGENTS.md`
- `README.md`
- `configs/default.yaml`
- `configs/manifest.example.json`
- `docs/ARCHITECTURE.md`
- `docs/DATA_FORMAT.md`
- `docs/EXPERIMENTS.md`
- `docs/FILES.md`
- `docs/MODELS.md`
- `docs/STATUS.md`
- `pyproject.toml`
- `requirements-tested.txt`
- `scripts/run.ps1`
- `src/video_highlight/__init__.py`
- `src/video_highlight/__main__.py`
- `src/video_highlight/cli/commands.py`
- `src/video_highlight/core/config.py`
- `src/video_highlight/core/device.py`
- `src/video_highlight/core/entities.py`
- `src/video_highlight/core/interfaces.py`
- `src/video_highlight/core/logging.py`
- `src/video_highlight/datasets/annotation_converter.py`
- `src/video_highlight/datasets/annotation_document.py`
- `src/video_highlight/datasets/annotation_repository.py`
- `src/video_highlight/datasets/annotations.py`
- `src/video_highlight/datasets/custom.py`
- `src/video_highlight/datasets/splitter.py`
- `src/video_highlight/evaluation/benchmark.py`
- `src/video_highlight/evaluation/metrics.py`
- `src/video_highlight/evaluation/reports.py`
- `src/video_highlight/evaluation/temporal_metrics.py`
- `src/video_highlight/features/base.py`
- `src/video_highlight/features/cache.py`
- `src/video_highlight/gui/main_window.py`
- `src/video_highlight/gui/pages/annotation_page.py`
- `src/video_highlight/gui/pages/library_page.py`
- `src/video_highlight/gui/widgets/annotation_editor.py`
- `src/video_highlight/gui/widgets/annotation_list.py`
- `src/video_highlight/gui/widgets/playback_controls.py`
- `src/video_highlight/gui/widgets/timeline.py`
- `src/video_highlight/gui/workers.py`
- `src/video_highlight/inference/highlight_selector.py`
- `src/video_highlight/inference/pipeline.py`
- `src/video_highlight/inference/smoothing.py`
- `src/video_highlight/models/base.py`
- `src/video_highlight/models/registry.py`
- `src/video_highlight/models/resnet_lstm.py`
- `src/video_highlight/services/annotation_service.py`
- `src/video_highlight/services/dataset_service.py`
- `src/video_highlight/storage/json_store.py`
- `src/video_highlight/storage/library.py`
- `src/video_highlight/training/checkpoint.py`
- `src/video_highlight/training/trainer.py`
- `src/video_highlight/video/audio_extractor.py`
- `src/video_highlight/video/exporter.py`
- `src/video_highlight/video/frame_sampler.py`
- `src/video_highlight/video/metadata.py`
- `src/video_highlight/video/playback_controller.py`
- `src/video_highlight/video/reader.py`
- `src/video_highlight/video/segmenter.py`
- `src/video_highlight/video/waveform.py`
- `tests/conftest.py`
- `tests/integration/test_annotation_player.py`
- `tests/integration/test_annotation_workspace.py`
- `tests/integration/test_gui.py`
- `tests/integration/test_library.py`
- `tests/integration/test_vertical.py`
- `tests/unit/test_annotation.py`
- `tests/unit/test_core.py`
- `tests/unit/test_training.py`

## Проверочные артефакты

- `artifacts/test-results.xml` — фактический JUnit.
- `artifacts/playback-rates.json` — измеренные скорости плеера.
- `artifacts/annotation-workspace.png` — снимок Qt-редактора в автоматическом тесте.
- `artifacts/library-workspace.png` — снимок библиотеки в автоматическом тесте.

`.venv`, `.tools`, данные, кеши и веса не являются исходниками проекта.
Ранее собранный wheel относится к исходному проходу и не является актуальным релизом этапа A.
