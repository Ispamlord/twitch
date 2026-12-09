import random

from video_highlight.datasets.annotations import VideoRecord


class DatasetSplitter:
    """Assign entire source groups to disjoint partitions."""

    def split(
        self,
        records: list[VideoRecord],
        seed: int = 42,
        ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    ) -> dict[str, list[str]]:
        if any(r <= 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-8:
            raise ValueError("Three positive split ratios must sum to one")
        groups = sorted({r.group_id or r.video_id for r in records})
        if len(groups) < 3:
            raise ValueError("At least three independent groups required for train/val/test")
        random.Random(seed).shuffle(groups)
        n_train = min(len(groups) - 2, max(1, round(len(groups) * ratios[0])))
        n_val = min(len(groups) - n_train - 1, max(1, round(len(groups) * ratios[1])))
        partitions = [
            groups[:n_train],
            groups[n_train : n_train + n_val],
            groups[n_train + n_val :],
        ]
        return {
            name: sorted(r.video_id for r in records if (r.group_id or r.video_id) in group)
            for name, group in zip(("train", "validation", "test"), partitions, strict=True)
        }
