from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class NotchFilter:
    """Многочастотный режекторный фильтр H(z) = G · ∏(z - z_m)(z - z̄_m) / ∏(z - p_m)(z - p̄_m)."""

    k0: tuple[int, ...]
    N: int
    radius: float

    @property
    def omega0(self) -> np.ndarray:
        """Частоты режекции ω₀ = 2πk₀/N, рад/отсчёт."""
        return 2 * np.pi * np.asarray(self.k0) / self.N

    @property
    def zeros(self) -> np.ndarray:
        """Комплексно-сопряжённые пары нулей на единичной окружности."""
        z = np.exp(1j * self.omega0)
        return np.concatenate([z, z.conjugate()])

    @property
    def poles(self) -> np.ndarray:
        """Комплексно-сопряжённые пары полюсов p = r·z внутри единичного круга."""
        return self.radius * self.zeros

    @property
    def gain(self) -> float:
        """Нормирующий множитель G = 1 / H₀(1) для сохранения среднего уровня (|H(1)| = 1)."""
        c = np.cos(self.omega0)
        return float(np.prod((1 - 2 * self.radius * c + self.radius**2) / (2 - 2 * c)))

    def frequency_response(self) -> np.ndarray:
        """Частотная характеристика H(z_k) на всех частотах ДПФ z_k = e(2πik/N)."""
        k = np.arange(self.N)
        z_k = np.exp(2j * np.pi * k / self.N)[..., None]
        return (
            self.gain
            * np.prod(z_k - self.zeros, axis=-1)
            / np.prod(z_k - self.poles, axis=-1)
        )

    def apply(self, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Круговая фильтрация блока: Y_k = H(z_k)·X_k, затем обратное ДПФ.

        Возвращает кортеж (X_k, Y_k, y[n]).
        """
        X_k = np.fft.fft(signal)
        Y_k = self.frequency_response() * X_k
        return X_k, Y_k, np.fft.ifft(Y_k).real
