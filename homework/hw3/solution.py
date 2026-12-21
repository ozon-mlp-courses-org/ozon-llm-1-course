import numpy as np


# ===== Часть 1. Спекулятивный сэмплинг =====

class SpeculativeSampler:
    """Преобразует поток индексов из распределения q в поток из p."""

    def __init__(self, q: np.ndarray, p: np.ndarray) -> None:
        self.q = np.asarray(q, dtype=float)
        self.p = np.asarray(p, dtype=float)

        residual = np.maximum(self.p - self.q, 0.0)
        if residual.sum() > 0:
            self.residual = residual / residual.sum()
        else:
            self.residual = None

    def accept_or_resample(self, sample: int) -> int:
        """Принимает один индекс, сэмплированный из q, и возвращает индекс из p."""

        if self.q[sample] > 0:
            if np.random.random() < min(1.0, self.p[sample] / self.q[sample]):
                return sample
        if self.residual is None:
            return sample
        return int(np.random.choice(self.p.size, p=self.residual))


# ===== Часть 2. DeltaNet и Linear Attention =====

def update_memory(S: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Обновляет матрицу S по векторам k и v."""

    delta = v - k @ S
    return S + np.outer(k, delta)


def query(S: np.ndarray, q: np.ndarray) -> np.ndarray:
    """По запросу q к матрице S возвращает вектор того что нашлось в памяти."""

    return q @ S

