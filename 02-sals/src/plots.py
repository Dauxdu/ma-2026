from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from src.notch import NotchFilter

VIEW_R, ZOOM_W = 1.25, 0.05
AXIS_COLOR = "#8b949e"
TICKS, TICK_LABELS = (-1.0, -0.5, 0.5, 1.0), ("", "-0.5", "0.5", "")
DARK_THEME = {
    "figure.facecolor": "#0d1117",
    "savefig.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "axes.titlecolor": "#e6edf3",
    "text.color": "#c9d1d9",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "grid.alpha": 0.3,
}


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _draw_zp(ax: plt.Axes, notch: NotchFilter) -> None:
    t = np.exp(1j * np.linspace(0, 2 * np.pi, 1441))
    ax.plot(t.real, t.imag, color="gray", label="Единичная окружность |z| = 1")
    ax.plot(
        notch.radius * t.real,
        notch.radius * t.imag,
        "--",
        color=AXIS_COLOR,
        label=f"|z| = {notch.radius}",
    )
    ax.scatter(
        notch.zeros.real,
        notch.zeros.imag,
        facecolors="none",
        edgecolors="C0",
        s=90,
        label="Нули (zₘ, z̄ₘ)",
    )
    ax.scatter(
        notch.poles.real,
        notch.poles.imag,
        marker="x",
        color="C1",
        s=65,
        label="Полюса (pₘ, p̄ₘ)",
    )
    ax.set(aspect="equal")


def plot_poles_zeros(notch: NotchFilter, path: Path) -> None:
    """Карта нулей и полюсов: область сходимости |z| > r и увеличенная верхняя пара."""
    with plt.style.context(DARK_THEME):
        fig, (ax, zoom) = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
        fig.get_layout_engine().set(wspace=0.1)

        ax.add_patch(
            Circle(
                (0, 0),
                VIEW_R,
                fc="#1f6feb",
                alpha=0.15,
                ec="none",
                zorder=0,
                label=f"Область сходимости |z| > {notch.radius}",
            )
        )
        ax.add_patch(
            Circle(
                (0, 0),
                notch.radius,
                fc=DARK_THEME["axes.facecolor"],
                ec="none",
                zorder=0,
            )
        )
        _draw_zp(ax, notch)
        ax.set(
            xlim=(-VIEW_R, VIEW_R),
            ylim=(-VIEW_R, VIEW_R),
            xticks=TICKS,
            yticks=TICKS,
            xticklabels=TICK_LABELS,
            yticklabels=TICK_LABELS,
            title="Нули и полюса H(z)",
        )

        for side in ("left", "bottom"):
            ax.spines[side].set_position(("data", 0))
            ax.spines[side].set_color(AXIS_COLOR)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.plot(VIEW_R, 0, ">", color=AXIS_COLOR, clip_on=False)
        ax.plot(0, VIEW_R, "^", color=AXIS_COLOR, clip_on=False)
        ax.annotate(
            "Re z", (VIEW_R, 0), xytext=(9, 0), textcoords="offset points", va="center"
        )
        ax.annotate(
            "Im z", (0, VIEW_R), xytext=(7, -3), textcoords="offset points", va="top"
        )

        idx_first = int(np.argmin(notch.omega0))
        z0, p0 = notch.zeros[idx_first], notch.poles[idx_first]
        k_first = notch.k0[idx_first]

        _draw_zp(zoom, notch)
        zoom.set(
            xlim=(z0.real - ZOOM_W, z0.real + ZOOM_W),
            ylim=(z0.imag - ZOOM_W, z0.imag + ZOOM_W),
            title=f"Увеличение у пары k = {k_first}",
        )
        zoom.set_xlabel("Re z", loc="right")
        zoom.annotate(
            "Im z",
            (0, 1),
            xycoords="axes fraction",
            xytext=(0, 5),
            textcoords="offset points",
            va="bottom",
        )
        zoom.annotate(
            "z₀", (z0.real, z0.imag), xytext=(5, 5), textcoords="offset points"
        )
        zoom.annotate(
            "p₀", (p0.real, p0.imag), xytext=(-22, -12), textcoords="offset points"
        )
        zoom.annotate(
            "",
            xy=(p0.real, p0.imag),
            xytext=(z0.real, z0.imag),
            arrowprops={
                "arrowstyle": "<->",
                "color": "#c9d1d9",
                "shrinkA": 7,
                "shrinkB": 6,
                "lw": 0.8,
            },
        )
        zoom.annotate(
            f"1 - r = {1 - notch.radius:.2f}",
            ((z0.real + p0.real) / 2, (z0.imag + p0.imag) / 2),
            xytext=(10, -14),
            textcoords="offset points",
        )

        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=5)
        _save(fig, path)


def plot_filtering(
    traffic: np.ndarray,
    filtered: np.ndarray,
    X_k: np.ndarray,
    Y_k: np.ndarray,
    k0: int | tuple[int, ...],
    K_max: int,
    path: Path,
) -> None:
    """Исходный x[n] и очищенный y[n] ряд во времени и по спектру (|X_k|, |Y_k|)."""
    harmonics = (k0,) if isinstance(k0, int) else tuple(k0)

    with plt.style.context(DARK_THEME):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
        ax1.plot(traffic, lw=0.9, label="Исходный ряд x[n]")
        ax1.plot(filtered, lw=0.9, alpha=0.8, label="После фильтрации y[n]")
        ax1.set(xlabel="Номер отсчёта n", ylabel="пакетов/с")

        bins, N = np.arange(1, K_max + 1), len(traffic)
        ax2.plot(bins, 2 * np.abs(X_k[bins]) / N, ".-", label="До фильтрации")
        ax2.plot(bins, 2 * np.abs(Y_k[bins]) / N, ".-", label="После фильтрации")

        label_k = f"k₀ = {', '.join(map(str, harmonics))}"
        for i, k in enumerate(harmonics):
            ax2.axvline(k, color="gray", ls="--", label=label_k if i == 0 else None)

        ax2.set(xlabel="Номер гармоники k", ylabel="Амплитуда A_k")

        for ax in (ax1, ax2):
            ax1.grid(alpha=0.25)
            ax1.legend(loc="upper left")
            ax2.grid(alpha=0.25)
            ax2.legend(loc="upper left")

        _save(fig, path)
