# Форматы

Все времена — секунды, интервалы `[start, end)`. Домен валидирует конечность чисел,
положительную длительность, диапазоны. Сериализация Path — строка JSON.

## Документ разметки v2

`schema_version=2`, `video_id` (SHA256 содержимого), `video_path`, `duration`,
`group_id`, `fully_annotated`, `playback_state {position,speed}`, `reviewed_ranges`,
`annotations`, `predictions`, `categories` (ID → название), `workspace`.
Событие содержит `annotation_id`, `video_id`, start/end, importance 0–4,
categories[], description, reason, climax_time, context_start/end, annotator_id,
source, status, created_at/updated_at (UTC). Старое поле `id` принимается при чтении;
при записи используется `annotation_id`. category/comment сохранены для совместимости.

Пересечения допустимы. Категории множественные, оценки редактора целые 0–4;
дробные значения разрешены для агрегированного legacy manifest. Время вне разметки
не становится отрицательным. Сам факт просмотра не задаёт метку. Предложения модели
хранятся отдельно, status proposed/rejected не участвует в обучении.

Конвертер поддерживает max, weighted и largest_overlap. В weighted одновременно
действующие оценки сначала усредняются на элементарных временных участках, затем
взвешиваются по длительности. Покрытие — объединение интервалов. По умолчанию
окно 2 с, min_coverage=1, target=importance/4, binary_label=(target>=0.5).
Последнее короткое окно сохраняется. Непокрытое окно имеет target=null и label_mask=false.
«Хайлайты 3–4» в статистике событий и бинарные цели окон — разные показатели.
Экспорт для Trainer пишет непересекающиеся размеченные окна и отдельный audit JSON.

v1 мигрируется при известной длительности исходного видео, без изменения исходного JSON.
Относительный video_path разрешается относительно расположения JSON.

## Библиотека и коллекции

`data/library/<SHA256>/metadata.json`: технические поля VideoMetadata (width/height
задают разрешение), content_hash, original_path, storage_mode reference/copy,
streamer_id, session_id, platform, game, genre, language, content_type,
has_facecam/has_microphone (true/false/null), source_url, usage_permission, added_at,
annotation_status not_started/in_progress/completed. Неизвестные строки пустые.
Технические поля не редактируются вручную. Рядом — `annotations.json` и резервная `.bak`;
в режиме copy также `video.<ext>`. Состояние not_started отображается как in_progress,
если уже есть события или просмотренные области; completed задаёт разметчик.

`data/datasets/<UUID>.json`: id, name, video_ids[], created_at. Удаление ID из коллекции
не удаляет источник или разметку. Снимки в `data/datasets/snapshots/<version>.json`:
metadata/annotations, config, label_rule, grouping, splits, statistics, created_at,
snapshot_hash. Меньше трёх независимых групп → splits.unassigned, без вымышленного test.

Полный экспорт содержит `manifest.json` schema_version=1, includes_video=true и videos[]
с metadata, video_path, annotations_path. Пути относительны корню пакета; путь внутри
annotations.json относителен этому JSON. Импорт проверяет хеши и запрещает выход путей
за корень. Уже имеющаяся локальная разметка не перезаписывается импортом пакета.
Metadata-only экспорт сохраняет ссылки на исходники и переносится вместе с ними вручную.
JSON рядом с клипом содержит clip_id, video_id, annotation_id, source_start/end,
clip_start/end, importance, categories, description, reason, game, genre, language.

## Legacy manifest для Trainer

```json
{"version":"1", "records":[{"video_id":"stream_001", "video_path":"../raw/one.mp4",
  "group_id":"session_001", "fully_annotated":false,
  "annotations":[{"start":10,"end":18,"importance":4,"category":"gameplay",
                  "annotator_id":"user_001","comment":""}]}]}
```

Значимость 0–4, допускаются дробные агрегированные значения. Цель окна — среднее
importance/4, взвешенное длительностью пересечений. Если окно покрыто не полностью,
оно исключается; fully_annotated разрешает заполнить пробелы нулём. Перекрытия
аннотаций отклоняются, чтобы не удваивать покрытие. Группировка — group_id или video_id.

## Подготовленный датасет

Содержит manifest, splits с video_id, examples с target/segment/metadata,
video_config, dataset_hash и split_id. Это воспроизводимый артефакт подготовки;
ручное изменение недопустимо. Изменение кадров, разметки или конфигурации требует
повторной подготовки и нового эксперимента.

## Предсказания

`schema_version`, `metadata`, `trained_for_highlights`, `warning`, `config`,
`raw_scores`, `predictions`, `highlights`, `analysis_seconds`.
Каждый prediction содержит segment_id, start/end, score в 0–1, model_id и
model_version (SHA256 весов). score после smoothing, raw_scores до smoothing.
Highlight содержит video_id, границы, максимальный score объединённых окон,
segment_ids, exported_path. При разбиении длинного события segment_ids сохраняют
происхождение объединённого события; это не покадровая разметка каждого клипа.

## Хранение

JSON/CSV/PNG не содержат фиктивных метрик. Неопределённые метрики — JSON null.
Кеш — `.npy` float32 с allow_pickle=False. Checkpoint — schema_version=1,
state_dict модели, optimizer/scheduler/scaler, config, epoch, best, bad_epochs,
history, provenance, RNG и время. Используется безопасный режим torch.load.
