import numpy as np


# ===== Часть 1. Спекулятивный сэмплинг =====

class SpeculativeSampler:
    """Преобразует поток индексов из распределения q в поток из p."""

    def __init__(self, q: np.ndarray, p: np.ndarray) -> None:
        q = np.asarray(q, dtype=float)
        p = np.asarray(p, dtype=float)

        self.accept = np.ones_like(q)
        mask = q > p
        self.accept[mask] = p[mask] / q[mask]

        self.residual = np.maximum(p - q, 0)
        total = self.residual.sum()
        if total > 0:
            self.residual /= total

    def accept_or_resample(self, sample: int) -> int:
        """Принимает один индекс, сэмплированный из q, и возвращает индекс из p."""

        if np.random.random() < self.accept[sample]:
            return int(sample)
        return int(np.random.choice(self.residual.size, p=self.residual))


# ===== Часть 2. DeltaNet и Linear Attention =====

def update_memory(S: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Обновляет матрицу S по векторам k и v."""

    return S + np.outer(v - S @ k, k)


def query(S: np.ndarray, q: np.ndarray) -> np.ndarray:
    """По запросу q к матрице S возвращает вектор того что нашлось в памяти."""

    return S @ q

