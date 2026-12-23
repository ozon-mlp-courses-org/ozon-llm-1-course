import numpy as np


# ===== Часть 1. Спекулятивный сэмплинг =====

class SpeculativeSampler:
    """Преобразует поток индексов из распределения q в поток из p."""

    def __init__(self, q: np.ndarray, p: np.ndarray) -> None:
        self.q = np.asarray(q, dtype=float)
        self.p = np.asarray(p, dtype=float)

        if self.q.shape != self.p.shape:
            raise ValueError("Распределения должны иметь одинаковую форму")

        if self.q.ndim != 1 or self.q.size == 0:
            raise ValueError("Распределения должны быть непустыми одномерными массивами")

        if np.any(self.q < 0) or np.any(self.p < 0):
            raise ValueError("Вероятности не могут быть отрицательными")

        if not np.isclose(self.q.sum(), 1) or not np.isclose(self.p.sum(), 1):
            raise ValueError("Сумма вероятностей должна быть равна 1")

        self.accept_probs = np.divide(
            self.p,
            self.q,
            out=np.full_like(self.p, np.inf),
            where=self.q > 0,
        )

        self.residual = np.maximum(self.p - self.q, 0)

        if self.residual.sum() > 0:
            self.residual /= self.residual.sum()

    def accept_or_resample(self, sample: int) -> int:
        if not isinstance(sample, (int, np.integer)) or not 0 <= sample < len(self.q):
            raise ValueError("Индекс выборки находится вне допустимого диапазона")

        if np.random.random() < min(1.0, self.accept_probs[sample]):
            return int(sample)

        return int(np.random.choice(len(self.p), p=self.residual))


# ===== Часть 2. DeltaNet и Linear Attention =====

def update_memory(S: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    return S + np.outer(k, v - k @ S)


def query(S: np.ndarray, q: np.ndarray) -> np.ndarray:
    return q @ S
