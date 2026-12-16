import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLORS = {"baseline": "#28569a", "finetuned": "#c35817"}
LABELS = {"baseline": "Исходный детектор", "finetuned": "Дообученная модель"}


def pairs(report):
    results = {}
    for row in report["trials"]:
        if row["policy"] == "switch":
            continue
        key = (row["clients"], row["policy"])
        if key in results:
            raise ValueError(f"Дублируется замер {key}")
        results[key] = row
    counts = sorted({n for n, _ in results})
    return [(n, results[n, "baseline"], results[n, "finetuned"]) for n in counts]


def plot(reports, out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    fig, grid = plt.subplots(2, 2, figsize=(11, 6.7))
    fig.subplots_adjust(left=0.07, bottom=0.12, right=0.98, top=0.81, wspace=0.18, hspace=0.49)
    dark = "#152e47"
    fig.text(0.035, 0.94, "Нагрузка на сервис маскирования ПД", size=18, weight="bold", color=dark)
    for row, (device, data) in enumerate(reports.items()):
        counts = [n for n, _, _ in data]
        x = list(range(len(counts)))
        speed, delay = grid[row]
        for i, policy in enumerate(LABELS):
            points = [pair[i + 1] for pair in data]
            speed.plot(
                x,
                [p["rps"] for p in points],
                color=COLORS[policy],
                label=LABELS[policy],
                linewidth=2.2,
                marker=("o", "D")[i],
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=0.8,
            )
            delay.bar(
                [j + (i - 0.5) * 0.36 for j in x],
                [p["http_ms"]["p95"] / 1000 for p in points],
                width=0.34,
                color=COLORS[policy],
            )
        for axis, title in zip(
            grid[row], ("запросов в секунду", "p95 времени ответа, с"), strict=True
        ):
            axis.set_title(
                f"{device}   ·   {title}", loc="left", size=13, weight="bold", color=dark, pad=10
            )
            axis.set_xticks(x, counts)
            axis.set_xlim(-0.55, len(counts) - 0.45)
            axis.set_ylim(0, axis.get_ylim()[1] * 1.07)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            axis.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:g}".replace(".", ",")))
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#dce4eb")
            axis.tick_params(length=0, pad=7, colors="#395066", labelsize=10)
            axis.spines[:].set_visible(False)
    fig.legend(
        *grid[0, 0].get_legend_handles_labels(),
        loc="upper right",
        ncol=2,
        bbox_to_anchor=(0.99, 0.928),
        frameon=False,
        fontsize=11,
        labelcolor=dark,
    )
    fig.text(0.035, 0.88, "По горизонтали — число одновременных клиентов", size=11, color="#395066")
    fig.text(
        0.035,
        0.027,
        "Время ответа включает ожидание в очереди. Шкалы CPU и GPU различаются.",
        color="#395066",
        size=10,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=165, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Сравнить замеры по сохранённым отчётам")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=HERE / "figures/load.png")
    args = parser.parse_args()
    reports = {}
    for device, name in (("cuda", "GPU"), ("cpu", "CPU")):
        report = json.loads((args.results / f"{device}.json").read_text())
        if report["device"] != device:
            raise ValueError("Устройство не совпадает с именем файла")
        reports[name] = pairs(report)
        for n, old, new in reports[name]:
            ratio = new["http_ms"]["p95"] / old["http_ms"]["p95"]
            print(f"{name} {n:>2}   p95 после / до = {ratio:.1%}")
    plot(reports, args.out)


if __name__ == "__main__":
    main()
