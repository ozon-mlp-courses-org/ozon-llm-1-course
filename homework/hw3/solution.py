import numpy as np


# ===== Часть 1. Спекулятивный сэмплинг =====

class SpeculativeSampler:
    """Преобразует поток индексов из распределения q в поток из p."""

    def __init__(self, q: np.ndarray, p: np.ndarray) -> None:
        self.q = q
        self.p = p
        self.r = np.maximum(p - q, 0)

        if np.sum(self.r) > 0:
            self.r /= np.sum(self.r)
        
    def accept_or_resample(self, sample: int) -> int:
        """Принимает один индекс, сэмплированный из q, и возвращает индекс из p."""

        if self.p[sample] >= self.q[sample]: return sample

        if self.q[sample] * np.random.rand() < self.p[sample]: return sample

        return np.random.choice(len(self.p), p=self.r)


# ===== Часть 2. DeltaNet и Linear Attention =====

def update_memory(S: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Обновляет матрицу S по векторам k и v."""

    return S + np.outer(v - S @ k, k)


def query(S: np.ndarray, q: np.ndarray) -> np.ndarray:
    """По запросу q к матрице S возвращает вектор того что нашлось в памяти."""

    return S @ q
