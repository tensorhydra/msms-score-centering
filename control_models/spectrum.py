from __future__ import annotations
import numpy as np
def peaks_for_model(mz, inten, precursor_mz: float, *, max_peaks: int = 128,
                    floor: float = 1e-3, win: float = 50.0, per_win: int = 8):
    """Peak selection for the spectrum->fingerprint network.

    Windowed selection keeps the low-mass backbone of the spectrum instead of
    letting a handful of intense high-mass peaks crowd everything out.
    """
    mz = np.asarray(mz, dtype=np.float64)
    inten = np.asarray(inten, dtype=np.float64)
    if mz.size == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    keep = mz <= precursor_mz + 1.5          # drop peaks above the precursor + 2 Da (host cleaning)
    mz, inten = mz[keep], inten[keep]
    if mz.size == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    peak = inten.max()
    if peak <= 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    keep = inten >= floor * peak
    mz, inten = mz[keep], inten[keep]
    if mz.size > max_peaks:
        order = np.argsort(-inten)
        bucket = (mz // win).astype(np.int64)
        seen = {}
        selected = []
        for i in order:
            b = bucket[i]
            c = seen.get(b, 0)
            if c < per_win:
                seen[b] = c + 1
                selected.append(i)
        selected = np.asarray(selected)
        if selected.size > max_peaks:
            selected = selected[np.argsort(-inten[selected])[:max_peaks]]
        elif selected.size < max_peaks:
            rest = np.asarray([i for i in order if i not in set(selected.tolist())])
            need = max_peaks - selected.size
            if rest.size:
                selected = np.concatenate([selected, rest[:need]])
        mz, inten = mz[selected], inten[selected]
    order = np.argsort(mz)
    mz, inten = mz[order], inten[order]
    value = np.sqrt(inten / inten.max())
    return mz.astype(np.float32), value.astype(np.float32)
