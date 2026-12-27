from __future__ import annotations
import numpy as np
import math
from typing import Optional
from .config import Config
from .spectrum import peaks_for_model

ADDUCT_LIST = [
    "[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M+Cl]-", "[M]-",
    "[M+2H]2+", "[M-2H]-", "[2M+H]+", "[2M+Na]+", "[2M+NH4]+", "[2M-H]-", "[2M+K]+",
    "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Na-2H]-", "[M+Na-2H]-", "[M-H2O]+", "<unk>",
]
ADDUCT_IX = {a: i for i, a in enumerate(ADDUCT_LIST)}
INSTR_LIST = ["timsTOF", "Orbitrap", "QTOF", "IT", "other"]
INSTR_IX = {a: i for i, a in enumerate(INSTR_LIST)}


def instr_family(value) -> int:
    if value is None:
        return 4
    text = str(value).lower()
    if "timstof" in text:
        return 0
    if "orbitrap" in text or "qft" in text or "ftms" in text or "exactive" in text:
        return 1
    if "tof" in text:
        return 2
    if "trap" in text or "qq" in text:
        return 3
    return 4

def _ce(value) -> float:
    try:
        arr = np.atleast_1d(np.asarray(value, dtype=np.float64))
        arr = arr[np.isfinite(arr)]
        return float(np.mean(np.abs(arr))) if arr.size else 25.0
    except Exception:
        return 25.0

def build_model(cfg: Config):
    import torch
    import torch.nn as nn

    f = cfg.fpnet
    dim = f.d_model

    class SinEmb(nn.Module):
        def __init__(self, d, lo=-2.0, hi=3.2, power=1.0):
            super().__init__()
            n = d // 2
            wav = torch.pow(10.0, (hi - lo) * torch.pow(torch.linspace(0, 1, n), power) + lo)
            self.register_buffer("inv", (2 * math.pi) / wav)

        def forward(self, x):
            a = x.unsqueeze(-1) * self.inv
            return torch.cat([torch.sin(a), torch.cos(a)], -1)

    class Block(nn.Module):
        def __init__(self, d, h, drop):
            super().__init__()
            self.h = h
            self.n1 = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.o = nn.Linear(d, d)
            self.n2 = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
            self.drop = nn.Dropout(drop)

        def forward(self, x, pad):
            B, N, D = x.shape
            y = self.n1(x)
            q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
            mask = (~pad)[:, None, None, :]
            attn = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + self.drop(self.o(attn.transpose(1, 2).reshape(B, N, D)))
            return x + self.drop(self.ff(self.n2(x)))

    class FPNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.mz_emb = SinEmb(dim)
            self.nl_emb = SinEmb(dim)
            self.pk = nn.Linear(2 * dim + 1, dim)
            self.prec_emb = SinEmb(dim)
            self.ad = nn.Embedding(len(ADDUCT_LIST), dim)
            self.ins = nn.Embedding(len(INSTR_LIST), dim)
            self.gl = nn.Linear(dim + 3, dim)
            self.blocks = nn.ModuleList([Block(dim, f.heads, f.dropout) for _ in range(f.layers)])
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Sequential(nn.Linear(2 * dim, 2048), nn.GELU(), nn.Dropout(f.dropout),
                                      nn.Linear(2048, f.nbits))

        def encode(self, mz, inten, pad, prec, adduct, instr, ce, mode):
            B, N = mz.shape
            neutral_loss = (prec[:, None] - mz).clamp(min=0)
            peak = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(neutral_loss), inten.unsqueeze(-1)], -1))
            global_vec = self.gl(torch.cat([self.prec_emb(prec),
                                            (ce / 100.0).unsqueeze(-1),
                                            mode.unsqueeze(-1),
                                            torch.log1p(prec).unsqueeze(-1) / 10.0], -1)) \
                + self.ad(adduct) + self.ins(instr)
            x = torch.cat([global_vec.unsqueeze(1), peak], 1)
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)
            for block in self.blocks:
                x = block(x, pad)
            x = self.norm(x)
            cls = x[:, 0]
            mask = (~pad[:, 1:]).float().unsqueeze(-1)
            mean = (x[:, 1:] * mask).sum(1) / mask.sum(1).clamp(min=1)
            return torch.cat([cls, mean], -1)

        def forward(self, mz, inten, pad, prec, adduct, instr, ce, mode):
            return self.head(self.encode(mz, inten, pad, prec, adduct, instr, ce, mode))

    return FPNet()

def _collate(rows, nbits_targets: Optional[np.ndarray], cfg: Config):
    import torch

    max_peaks = cfg.fpnet.max_peaks
    B = len(rows)
    mz = np.zeros((B, max_peaks), np.float32)
    inten = np.zeros((B, max_peaks), np.float32)
    pad = np.ones((B, max_peaks), dtype=bool)
    prec = np.zeros(B, np.float32)
    adduct = np.zeros(B, np.int64)
    instr = np.zeros(B, np.int64)
    ce = np.zeros(B, np.float32)
    mode = np.zeros(B, np.float32)
    for i, row in enumerate(rows):
        a, b = peaks_for_model(row["ms2_mzs"], row["ms2_normalized_intensities"],
                               float(row["precursor_mz"]), max_peaks=max_peaks)
        n = min(len(a), max_peaks)
        if n:
            mz[i, :n] = a[:n]
            inten[i, :n] = b[:n]
            pad[i, :n] = False
        prec[i] = float(row["precursor_mz"])
        adduct[i] = ADDUCT_IX.get(row.get("adduct"), ADDUCT_IX["<unk>"])
        instr[i] = instr_family(row.get("instrument_type"))
        ce[i] = _ce(row.get("collision_energy_ev"))
        mode[i] = 1.0 if row.get("ionization_mode") == "positive" else -1.0
    batch = dict(mz=torch.as_tensor(mz), inten=torch.as_tensor(inten), pad=torch.as_tensor(pad),
                 prec=torch.as_tensor(prec), adduct=torch.as_tensor(adduct),
                 instr=torch.as_tensor(instr), ce=torch.as_tensor(ce), mode=torch.as_tensor(mode))
    if nbits_targets is not None:
        batch["target"] = torch.as_tensor(nbits_targets)
    return batch
