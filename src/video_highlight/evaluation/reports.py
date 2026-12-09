from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_scores(result: dict, destination: Path) -> None:
    """Persist real segment scores and selected intervals."""
    figure, axis = plt.subplots(figsize=(12, 4))
    axis.plot(
        [(p["start"] + p["end"]) / 2 for p in result["predictions"]],
        [p["score"] for p in result["predictions"]],
    )
    for interval in result["highlights"]:
        axis.axvspan(interval["start"], interval["end"], alpha=0.2, color="green")
    axis.set(
        xlabel="Time (s)",
        ylabel="Importance score",
        ylim=(0, 1),
        title="Highlight importance" if result["trained_for_highlights"] else "UNTRAINED MODEL",
    )
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination)
    plt.close(figure)
