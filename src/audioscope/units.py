"""Przeliczanie amplitudy na decybele względem pełnej skali (dBFS).

Amplituda 1.0 odpowiada pełnej skali (0 dBFS); mniejsze amplitudy mają wartości
ujemne. Cisza to -inf.
"""

import numpy as np


def amplitude_to_dbfs(amplitude):
    """Zamienia amplitudę (liniowo, 1.0 = pełna skala) na dBFS.

    Wzór: 20 * log10(A). Połowa amplitudy to ok. -6,02 dB.
    Dla amplitudy 0 zwracamy -inf jawnie, zamiast ostrzeżenia NumPy
    o logarytmie z zera.

    Działa dla pojedynczej liczby i dla tablicy (np. wartości dla każdego kanału).
    """
    a = np.asarray(amplitude, dtype=np.float64)
    with np.errstate(divide="ignore"):
        db = 20.0 * np.log10(a)
    db = np.where(a > 0, db, -np.inf)
    if db.ndim == 0:
        return float(db)
    return db
