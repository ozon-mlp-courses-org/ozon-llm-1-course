import numpy as np


# ===== Часть 1. Спекулятивный сэмплинг =====

class SpeculativeSampler:
    """Преобразует поток индексов из распределения q в поток из p."""

    def __init__(self, q: np.ndarray, p: np.ndarray) -> None:
        self.accept = np.divide(np.minimum(q, p), q, out=np.ones_like(q, dtype=float), where=q > 0)
        residual = np.maximum(p - q, 0)
        mass = residual.sum()
        self.residual = residual / mass if mass > 0 else None
        self.rng = np.random.default_rng()

    def accept_or_resample(self, sample: int) -> int:
        """Принимает один индекс, сэмплированный из q, и возвращает индекс из p."""

        if self.residual is None or self.rng.random() < self.accept[sample]:
            return sample
        return int(self.rng.choice(self.residual.size, p=self.residual))


# ===== Часть 2. DeltaNet и Linear Attention =====

def update_memory(S: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Обновляет матрицу S по векторам k и v."""

    return S + np.outer(v - query(S, k), k)


def query(S: np.ndarray, q: np.ndarray) -> np.ndarray:
    """По запросу q к матрице S возвращает вектор того что нашлось в памяти."""

    return S @ q

