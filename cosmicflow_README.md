# 🌌 CosmicFlow

A generative art & physics engine, written in pure Python — no external noise or physics libraries, just numpy and PIL.

## Two modes

### 1. Flow-field generative art (`flow`)
Thousands of particles drift through a hand-rolled Perlin-style noise vector field (implemented from scratch — no `noise`/`opensimplex` dependency), leaving glowing trails that build into a single generative art piece. Includes a real glow pass (blur + screen blend) for a luminous look.

### 2. N-body galaxy simulation (`galaxy`)
A real gravitational simulation: a few massive bodies pull hundreds of orbiting particles into swirling galactic trails, integrated frame-by-frame with actual Newtonian gravity (`F = Gm₁m₂/r²`), fully vectorized with numpy.

Both modes render a final high-res PNG **and** an animated GIF showing the formation process.

## Run it

```bash
pip install numpy pillow

# Generative art
python cosmicflow.py flow --particles 2500 --frames 120 --palette nebula --out flow_art

# Galaxy simulation
python cosmicflow.py galaxy --particles 400 --frames 150 --palette aurora --out galaxy_sim

# Both, with sensible defaults
python cosmicflow.py demo
```

Palettes available: `nebula`, `ember`, `aurora` (or add your own hex list to `PALETTES`).

## Why it's cool
- The "noise" is a real from-scratch 2D value-noise implementation with quintic smoothing and angle-vector interpolation (no wraparound artifacts) — not a library call.
- The galaxy sim is genuine physics: mutual gravity between massive bodies too, softened to avoid singularities, all vectorized so hundreds of particles run smoothly.
- Every run is unique — change `--seed` for a completely different piece.
