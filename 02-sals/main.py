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
K_MIN = 1
K_MODEL = 5
R_MIN = 0
R_MAX = 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="путь до .csv файла")
    p.add_argument(
        "--k", dest="k0", type=int, help=f"аномальная гармоника k₀ (1–{K_MAX})"
    )
    p.add_argument(
        "--radius", type=float, default=0.95, help="радиус полюсов r ∈ (0.8, 0.99)"
    )
    p.add_argument("--output", type=Path, default=ROOT)
    args = p.parse_args()
    if args.k0 is not None and not K_MIN <= args.k0 <= K_MAX:
        p.error(f"--k должен быть от 1 до {K_MAX}")
    if not R_MIN < args.radius < R_MAX:
        p.error(f"--radius должен лежать в ({R_MIN}, {R_MAX})")
    return args


def load_traffic(path: Path) -> np.ndarray:
    try:
        traffic = pd.to_numeric(
            pd.read_csv(path).sort_values("index")["traffic"]
        ).to_numpy()
    except (
        OSError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        sys.exit(f"Ошибка чтения {path}: {exc}")
    if len(traffic) <= 2 * K_MAX or not np.isfinite(traffic).all():
        sys.exit(f"Некорректный ряд в {path}")
    return traffic


def main() -> None:
    args = parse_args()
    traffic = load_traffic(args.data)
    N = len(traffic)

    a, b = fourier_coefficients(traffic, K_MAX)
    A = amplitudes(a, b)
    c = laurent_coefficients(a, b)
    peaks, threshold = three_sigma_peaks(A)
    k0 = (
        args.k0
        if args.k0 is not None
        else max(peaks or range(1, len(A)), key=A.__getitem__)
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
            "A_k": A,
        }
    ).to_csv(args.output / "coefficients.csv", index=False)

    print(
        f"N = {N}, порог 3σ = {threshold:.4f}, пики: {peaks or 'нет'}, выбранная гармоника k₀ = {k0}"
    )
    print(laurent_model_str(c, K_MODEL))

    notch = NotchFilter(k0, N, args.radius)
    cos_w0 = np.cos(notch.omega0)
    print(
        f"\nω₀ = {notch.omega0:.6f} рад/отсчёт, |p₀| = {np.abs(notch.poles[0]):.2f} < 1 (фильтр устойчив)"
    )
    print(f"Нули (z₀, z̄₀): {notch.zeros}\nПолюса (p₀, p̄₀): {notch.poles}")
    print(
        f"H(z) = {notch.gain:.6f} · (z² - {2 * cos_w0:.6f}z + 1) / (z² - {2 * notch.radius * cos_w0:.6f}z + {notch.radius**2:.6f})"
    )

    X_k, Y_k, y_n = notch.apply(traffic)
    print(
        f"\nАмплитуда A_{k0}: до = {A[k0]:.4f}, после = {2 * np.abs(Y_k[k0]) / N:.2e}"
    )
    print(f"Среднее трафика: до = {traffic.mean():.4f}, после = {y_n.mean():.4f}")

    figs = args.output / "figures"
    plot_poles_zeros(notch, figs / "poles-zeros.png")
    plot_filtering(traffic, y_n, X_k, Y_k, k0, K_MAX, figs / "filtering.png")
    print(f"Файлы сохранены в {args.output}")


if __name__ == "__main__":
    main()
