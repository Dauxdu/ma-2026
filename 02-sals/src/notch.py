from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class NotchFilter:
    """H(z) = G·(z - z₀)(z - z₀*) / ((z - p₀)(z - p₀*)), где z₀ = e^{iω₀}, p₀ = r·z₀.

    Нули лежат на единичной окружности и дают нуль АЧХ на частоте ω₀ = 2πk/N. Полюса
    подтягивают АЧХ к единице вдали от ω₀, а r задаёт ширину провала. Множитель G
    равен 1/H₀(1): фильтр сохраняет постоянную составляющую и средний уровень ряда.
    """

    k: int
    n: int
    radius: float

    @property
    def omega0(self) -> float:
        """Частота режекции ω₀ = 2πk/N, рад/отсчёт."""
        return 2 * np.pi * self.k / self.n

    @property
    def zeros(self) -> np.ndarray:
        """Комплексно-сопряжённая пара нулей z₀, z₀* на единичной окружности."""
        zero = np.exp(1j * self.omega0)
        return np.array([zero, zero.conjugate()])

    @property
    def poles(self) -> np.ndarray:
        """Комплексно-сопряжённая пара полюсов p₀ = r·z₀ внутри единичного круга."""
        return self.radius * self.zeros

    @property
    def gain(self) -> float:
        """Нормирующий множитель G = 1/H₀(1) = (1 - 2r·cos ω₀ + r²) / (2 - 2·cos ω₀)."""
        c = np.cos(self.omega0)
        return (1 - 2 * self.radius * c + self.radius**2) / (2 - 2 * c)

    def frequency_response(self) -> np.ndarray:
        """Частотная характеристика H(z_k) на всех частотах ДПФ z_k = exp(2πi·k/N)."""
        z = np.exp(2j * np.pi * np.arange(self.n) / self.n)[..., None]
        return (
            self.gain
            * np.prod(z - self.zeros, axis=-1)
            / np.prod(z - self.poles, axis=-1)
        )

    def apply(self, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Круговая фильтрация блока: Y_k = H(z_k)·X_k, затем обратное ДПФ.

        Возвращает кортеж (X_k, Y_k, y[n]).
        """
        x_k = np.fft.fft(signal)
        y_k = self.frequency_response() * x_k
        return x_k, y_k, np.fft.ifft(y_k).real
