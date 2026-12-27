"""Only the architecture and preprocessing options used in the archived controls."""
from dataclasses import dataclass, field


@dataclass
class FpNetCfg:
    d_model: int = 128
    heads: int = 4
    layers: int = 3
    dropout: float = 0.1
    max_peaks: int = 96
    nbits: int = 2048


@dataclass
class Config:
    fpnet: FpNetCfg = field(default_factory=FpNetCfg)
