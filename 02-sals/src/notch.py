from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class NotchFilter:
    """H(z) = G·(z - z₀)(z - z̄₀) / ((z - p₀)(z - p̄₀)), где z₀ = e^{iω₀}, p₀ = r·z₀.

    Нули лежат на единичной окружности и дают нуль АЧХ на частоте ω₀ = 2πk₀/N.
    Полюса p₀ и p̄₀ лежат строго внутри единичного круга (|p₀| = r < 1) и подтягивают
    АЧХ к единице вдали от ω₀, а параметр r задаёт ширину провала.
    Множитель G = 1/H₀(1) сохраняет постоянную составляющую и средний уровень ряда.
    """

    k0: int
    N: int
    radius: float

    @property
    def omega0(self) -> float:
        """Частота режекции ω₀ = 2πk₀/N, рад/отсчёт."""
        return 2 * np.pi * self.k0 / self.N

    @property
    def zeros(self) -> np.ndarray:
        """Комплексно-сопряжённая пара нулей z₀, z̄₀ на единичной окружности."""
        z0 = np.exp(1j * self.omega0)
        return np.array([z0, z0.conjugate()])

    @property
    def poles(self) -> np.ndarray:
        """Комплексно-сопряжённая пара полюсов p₀ = r·z₀, p̄₀ внутри единичного круга."""
        return self.radius * self.zeros

    @property
    def gain(self) -> float:
        """Нормирующий множитель G = 1/H₀(1) = (1 - 2r·cos ω₀ + r²) / (2 - 2·cos ω₀)."""
        c = np.cos(self.omega0)
        return (1 - 2 * self.radius * c + self.radius**2) / (2 - 2 * c)

    def frequency_response(self) -> np.ndarray:
        """Частотная характеристика H(z_k) на всех частотах ДПФ z_k = exp(2πik/N)."""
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
