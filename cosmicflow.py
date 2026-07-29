"""
CosmicFlow
==========
A generative art & physics engine, written in pure Python (numpy + PIL).

Two modes:
  1. "flow"   — thousands of particles drift through a hand-rolled Perlin-style
                noise vector field, leaving glowing trails that build into a
                single generative art piece (PNG) and an animated formation (GIF).
  2. "galaxy" — an N-body gravitational simulation: particles orbit a handful
                of massive bodies, rendered as a glowing animated star trail (GIF).

No external noise/physics libraries required — the noise function and the
N-body integrator are both implemented from scratch with numpy.

Usage:
    python cosmicflow.py flow   --particles 2500 --frames 120 --out flow_art
    python cosmicflow.py galaxy --particles 400  --frames 150 --out galaxy_sim
    python cosmicflow.py demo                      # runs both with nice defaults
"""

import argparse
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ----------------------------------------------------------------------------
# Palettes
# ----------------------------------------------------------------------------
PALETTES = {
    "nebula": ["#0B0F19", "#3B0764", "#7C3AED", "#22D3EE", "#F0ABFC"],
    "ember": ["#0B0F19", "#7C2D12", "#EA580C", "#FACC15", "#FEF3C7"],
    "aurora": ["#0B0F19", "#064E3B", "#059669", "#34D399", "#A7F3D0"],
}


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def make_gradient(colors, n=256):
    rgbs = [np.array(hex_to_rgb(c), dtype=float) for c in colors]
    segs = len(rgbs) - 1
    out = np.zeros((n, 3))
    for i in range(n):
        t = i / (n - 1) * segs
        seg = min(int(t), segs - 1)
        local_t = t - seg
        out[i] = rgbs[seg] * (1 - local_t) + rgbs[seg + 1] * local_t
    return out.astype(np.uint8)
