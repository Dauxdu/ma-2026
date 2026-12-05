"""Комплексные коэффициенты c_k и модель трафика в виде ряда Лорана."""

import numpy as np


def laurent_coefficients(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """c_k = (a_k - i·b_k)/2; при k = 0 даёт a_0/2."""
    return (a - 1j * b) / 2


def laurent_model_str(c: np.ndarray, order: int = 5) -> str:
    """Строка ряда Лорана T(z) для первых order гармоник."""
    terms = [f"{c[0].real:.4f}"] + [
        f"({c[k].real:+.4f}{c[k].imag:+.4f}i)z^{k} + ({c[k].real:+.4f}{-c[k].imag:+.4f}i)z^-{k}"
        for k in range(1, order + 1)
    ]
    return "T(z) ≈ " + " +\n       ".join(terms)
