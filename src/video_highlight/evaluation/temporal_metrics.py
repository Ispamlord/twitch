def temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Intersection over union of two valid temporal intervals."""
    if a[1] <= a[0] or b[1] <= b[0]:
        raise ValueError("Invalid interval")
    intersection = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return intersection / (a[1] - a[0] + b[1] - b[0] - intersection)


def match_events(
    predictions: list[tuple[float, float, float]],
    reference: list[tuple[float, float]],
    threshold: float = 0.5,
) -> dict:
    """Confidence-ordered greedy one-to-one event matching."""
    if not 0 < threshold <= 1:
        raise ValueError("tIoU threshold must lie within (0, 1]")
    matched = set()
    for start, end, score in sorted(predictions, key=lambda p: -p[2]):
        candidates = [
            (temporal_iou((start, end), event), i)
            for i, event in enumerate(reference)
            if i not in matched
        ]
        if candidates:
            overlap, index = max(candidates)
            if overlap >= threshold:
                matched.add(index)
    return {
        "true_positives": len(matched),
        "false_positives": len(predictions) - len(matched),
        "false_negatives": len(reference) - len(matched),
    }
