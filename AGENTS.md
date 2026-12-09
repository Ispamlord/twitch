# Development instructions

- Read README and docs/STATUS.md before extending the implementation.
- Keep business logic independent of PySide6; CLI must run without GUI dependencies.
- Use typed domain/config values, seconds, logits for training, explicit score scales.
- Never register placeholders or fabricate predictions or experiment results.
- Preserve video/group isolation in every dataset split. Do not label unknown spans negative.
- Cache identity must include source contents, encoder weights and preprocessing.
- Never feed detached cached features when fine tuning the encoder.
- Keep checkpoint loads weights_only=True; never introduce unrestricted pickle loading.
- Validate changes with relevant pytest cases, ruff, CLI and import checks.
- Do not download large weights/datasets for base tests. Use pretrained=False for smoke tests.
- Keep actual validation evidence and unfinished requirements in docs/STATUS.md.
- Do not commit datasets, model weights, portable tools or environments.
- Preserve annotation v2 IDs, legacy migration and source files; unknown and reviewed-only time is not negative.
- Library collections reference video IDs; snapshots copy labels/config, never source media.
- Keep known group/session/streamer components isolated in snapshot splits; fewer than three groups is unassigned.
- Do not overwrite local annotation on bundle import. Validate source hashes and portable paths.
- Keep GUI disk/media work asynchronous and wait for pending saves when closing.
- On Windows use pytest's configured sys capture: Qt FFmpeg can retain native stderr handles.
