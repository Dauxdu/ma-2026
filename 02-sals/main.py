import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from src.laurent import laurent_coefficients, laurent_model_str
from src.notch import NotchFilter
from src.plots import plot_filtering, plot_poles_zeros

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "01-stad" / "src"))
from dft import amplitudes, fourier_coefficients, three_sigma_peaks

K_MAX = 50
K_MODEL = 5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "data",
        type=Path,
        nargs="?",
        default=ROOT.parent / "01-stad" / "data" / "var_01.csv",
    )
    p.add_argument("--k", type=int, help=f"аномальная гармоника (1–{K_MAX})")
    p.add_argument(
        "--radius", type=float, default=0.95, help="радиус полюсов r ∈ (0.8, 0.99)"
    )
    p.add_argument("--output", type=Path, default=ROOT)
    args = p.parse_args()
    if args.k is not None and not 1 <= args.k <= K_MAX:
        p.error(f"--k должен быть от 1 до {K_MAX}")
    if not 0.8 < args.radius < 0.99:
        p.error("--radius должен лежать в (0.8, 0.99)")
    return args


def load_traffic(path: Path) -> np.ndarray:
    try:
        traffic = pd.to_numeric(
            pd.read_csv(path).sort_values("index")["traffic"]
        ).to_numpy()
    except Exception as exc:
        sys.exit(f"Ошибка чтения {path}: {exc}")
    if len(traffic) <= 2 * K_MAX or not np.isfinite(traffic).all():
        sys.exit(f"Некорректный ряд в {path}")
    return traffic


def main() -> None:
    args = parse_args()
    traffic = load_traffic(args.data)
    n = len(traffic)

    a, b = fourier_coefficients(traffic, K_MAX)
    amp = amplitudes(a, b)
    c = laurent_coefficients(a, b)
    peaks, threshold = three_sigma_peaks(amp)
    k = (
        args.k
        if args.k is not None
        else max(peaks or range(1, len(amp)), key=amp.__getitem__)
    )

    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "k": np.arange(len(c)),
            "a_k": a,
            "b_k": b,
            "Re(c_k)": c.real,
            "Im(c_k)": c.imag,
            "|c_k|": np.abs(c),
            "A_k": amp,
        }
    ).to_csv(args.output / "coefficients.csv", index=False)

    print(
        f"N = {n}, порог 3σ = {threshold:.4f}, пики: {peaks or 'нет'}, выбранная гармоника k = {k}"
    )
    print(laurent_model_str(c, K_MODEL))

    notch = NotchFilter(k, n, args.radius)
    cos_w = np.cos(notch.omega0)
    print(
        f"\nω0 = {notch.omega0:.6f} рад/отсчёт, |p| = {np.abs(notch.poles[0]):.2f} < 1 (фильтр устойчив)"
    )
    print(f"Нули: {notch.zeros}\nПолюса: {notch.poles}")
    print(
        f"H(z) = {notch.gain:.6f} · (z² - {2 * cos_w:.6f}z + 1) / (z² - {2 * notch.radius * cos_w:.6f}z + {notch.radius**2:.6f})"
    )

    x_k, y_k, y_n = notch.apply(traffic)
    print(f"\nАмплитуда A_{k}: до = {amp[k]:.4f}, после = {2 * np.abs(y_k[k]) / n:.2e}")
    print(f"Среднее трафика: до = {traffic.mean():.4f}, после = {y_n.mean():.4f}")

    figs = args.output / "figures"
    plot_poles_zeros(notch, figs / "poles-zeros.png")
    plot_filtering(traffic, y_n, x_k, y_k, k, K_MAX, figs / "filtering.png")
    print(f"Файлы сохранены в {args.output}")


if __name__ == "__main__":
    main()
