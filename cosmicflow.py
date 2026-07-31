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


# ----------------------------------------------------------------------------
# Hand-rolled 2D value noise (Perlin-ish), fully vectorized with numpy
# ----------------------------------------------------------------------------
class ValueNoise2D:
    def __init__(self, seed=0, grid_size=256):
        rng = np.random.default_rng(seed)
        self.grid = rng.uniform(0, 2 * math.pi, (grid_size, grid_size))
        self.grid_size = grid_size

    @staticmethod
    def _smooth(t):
        return t * t * t * (t * (t * 6 - 15) + 10)  # quintic smoothstep

    def angle_field(self, xs, ys, scale=0.06):
        """Return a smoothly-varying angle field (radians) at points xs, ys."""
        gs = self.grid_size
        x = (xs * scale) % gs
        y = (ys * scale) % gs
        x0 = np.floor(x).astype(int) % gs
        y0 = np.floor(y).astype(int) % gs
        x1 = (x0 + 1) % gs
        y1 = (y0 + 1) % gs
        tx = self._smooth(x - np.floor(x))
        ty = self._smooth(y - np.floor(y))

        g00 = self.grid[y0, x0]
        g10 = self.grid[y0, x1]
        g01 = self.grid[y1, x0]
        g11 = self.grid[y1, x1]

        # interpolate angles via their unit vectors to avoid wraparound artifacts
        def lerp_angle_pair(a, b, t):
            va = np.stack([np.cos(a), np.sin(a)], axis=-1)
            vb = np.stack([np.cos(b), np.sin(b)], axis=-1)
            v = va * (1 - t)[..., None] + vb * t[..., None]
            return np.arctan2(v[..., 1], v[..., 0])

        top = lerp_angle_pair(g00, g10, tx)
        bot = lerp_angle_pair(g01, g11, tx)
        return lerp_angle_pair(top, bot, ty)


# ----------------------------------------------------------------------------
# Flow-field generative art
# ----------------------------------------------------------------------------
def run_flow_art(width=900, height=900, n_particles=2500, n_frames=120,
                  palette="nebula", seed=7, out_prefix="flow_art"):
    rng = np.random.default_rng(seed)
    noise = ValueNoise2D(seed=seed, grid_size=128)
    grad = make_gradient(PALETTES[palette])

    bg_rgb = hex_to_rgb(PALETTES[palette][0])
    # subtle radial vignette background instead of flat color
    bg_arr = np.zeros((height, width, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:height, 0:width]
    dist = np.sqrt((xx - width / 2) ** 2 + (yy - height / 2) ** 2) / (max(width, height) * 0.7)
    dist = np.clip(dist, 0, 1)
    for c in range(3):
        bg_arr[..., c] = (bg_rgb[c] * (1 - dist * 0.5)).astype(np.uint8)
    canvas = Image.fromarray(bg_arr, mode="RGB")

    x = rng.uniform(0, width, n_particles)
    y = rng.uniform(0, height, n_particles)
    speed = rng.uniform(1.2, 2.6, n_particles)
    color_idx = rng.integers(110, 256, n_particles)

    frames = []
    save_every = max(1, n_frames // 30)  # keep gif to ~30 frames

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for frame in range(n_frames):
        angles = noise.angle_field(x, y, scale=0.012)
        dx = np.cos(angles) * speed
        dy = np.sin(angles) * speed
        x_new = x + dx
        y_new = y + dy

        for i in range(n_particles):
            c = tuple(int(v) for v in grad[color_idx[i]]) + (48,)
            draw.line([(x[i], y[i]), (x_new[i], y_new[i])], fill=c, width=1)

        x, y = x_new, y_new
        # wrap around edges
        out_of_bounds = (x < 0) | (x >= width) | (y < 0) | (y >= height)
        if out_of_bounds.any():
            idx = np.where(out_of_bounds)[0]
            x[idx] = rng.uniform(0, width, len(idx))
            y[idx] = rng.uniform(0, height, len(idx))

        if frame % save_every == 0:
            composed = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
            frames.append(composed.resize((width // 2, height // 2)))

    final = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    # glow pass: blurred bright copy screened on top for a luminous look
    glow = final.filter(ImageFilter.GaussianBlur(4))
    final_arr = np.array(final).astype(np.float32)
    glow_arr = np.array(glow).astype(np.float32)
    screened = 255 - (255 - final_arr) * (255 - glow_arr) / 255
    final = Image.fromarray(np.clip(screened, 0, 255).astype(np.uint8))
    png_path = f"{out_prefix}.png"
    gif_path = f"{out_prefix}.gif"
    final.save(png_path)
    if frames:
        frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                        duration=60, loop=0)
    return png_path, gif_path


# ----------------------------------------------------------------------------
# N-body galaxy simulation
# ----------------------------------------------------------------------------
def run_galaxy_sim(width=800, height=800, n_particles=400, n_frames=150,
                    palette="aurora", seed=3, out_prefix="galaxy_sim", n_massive=3):
    rng = np.random.default_rng(seed)
    grad = make_gradient(PALETTES[palette])
    G = 1200.0
    dt = 0.02
    softening = 12.0

    cx, cy = width / 2, height / 2

    # massive bodies orbiting near center
    mass_pos = np.array([
        [cx + rng.uniform(-60, 60), cy + rng.uniform(-60, 60)] for _ in range(n_massive)
    ])
    mass_vel = rng.uniform(-15, 15, (n_massive, 2))
    mass_m = rng.uniform(800, 2200, n_massive)

    # small particles in orbits around the center of mass
    radii = rng.uniform(60, min(width, height) / 2 - 20, n_particles)
    theta = rng.uniform(0, 2 * math.pi, n_particles)
    pos = np.stack([cx + radii * np.cos(theta), cy + radii * np.sin(theta)], axis=1)
    # give roughly circular initial velocity
    speed = np.sqrt(G * mass_m.sum() / (radii + softening)) * 0.55
    vel = np.stack([-np.sin(theta) * speed, np.cos(theta) * speed], axis=1)
    vel += rng.normal(0, 3, vel.shape)

    color_idx = np.clip((radii / radii.max() * 200 + 40), 0, 255).astype(int)

    bg = hex_to_rgb(PALETTES[palette][0])
    frames = []
    save_every = max(1, n_frames // 60)

    trail_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    for frame in range(n_frames):
        # gravity from massive bodies on small particles
        acc = np.zeros_like(pos)
        for mi in range(n_massive):
            diff = mass_pos[mi] - pos
            dist2 = (diff ** 2).sum(axis=1) + softening ** 2
            f = G * mass_m[mi] / dist2
            acc += diff / np.sqrt(dist2)[:, None] * f[:, None]
        vel += acc * dt
        pos += vel * dt

        # mutual gravity between massive bodies
        macc = np.zeros_like(mass_pos)
        for i in range(n_massive):
            for j in range(n_massive):
                if i == j:
                    continue
                diff = mass_pos[j] - mass_pos[i]
                dist2 = (diff ** 2).sum() + softening ** 2
                f = G * mass_m[j] / dist2
                macc[i] += diff / math.sqrt(dist2) * f
        mass_vel += macc * dt
        mass_pos += mass_vel * dt

        # fade the trail layer slightly each frame, then draw new points
        trail_arr = np.array(trail_layer)
        trail_arr[..., 3] = (trail_arr[..., 3].astype(float) * 0.90).astype(np.uint8)
        trail_layer = Image.fromarray(trail_arr, mode="RGBA")
        draw = ImageDraw.Draw(trail_layer)

        for i in range(n_particles):
            px, py = pos[i]
            if 0 <= px < width and 0 <= py < height:
                c = tuple(int(v) for v in grad[color_idx[i]]) + (230,)
                draw.ellipse([px - 1, py - 1, px + 1, py + 1], fill=c)

        for mi in range(n_massive):
            mx, my = mass_pos[mi]
            r = 4 + mass_m[mi] / 700
            draw.ellipse([mx - r, my - r, mx + r, my + r], fill=(255, 255, 255, 255))

        if frame % save_every == 0:
            base = Image.new("RGB", (width, height), bg)
            composed = Image.alpha_composite(base.convert("RGBA"), trail_layer).convert("RGB")
            frames.append(composed.resize((width // 2, height // 2)))

    gif_path = f"{out_prefix}.gif"
    png_path = f"{out_prefix}.png"
    if frames:
        frames[-1].resize((width, height)).save(png_path)
        frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                        duration=45, loop=0)
    return png_path, gif_path


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="CosmicFlow — generative art & N-body physics engine")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_flow = sub.add_parser("flow", help="Flow-field generative art")
    p_flow.add_argument("--particles", type=int, default=2500)
    p_flow.add_argument("--frames", type=int, default=120)
    p_flow.add_argument("--palette", choices=PALETTES.keys(), default="nebula")
    p_flow.add_argument("--seed", type=int, default=7)
    p_flow.add_argument("--out", default="flow_art")

    p_gal = sub.add_parser("galaxy", help="N-body galaxy simulation")
    p_gal.add_argument("--particles", type=int, default=400)
    p_gal.add_argument("--frames", type=int, default=150)
    p_gal.add_argument("--palette", choices=PALETTES.keys(), default="aurora")
    p_gal.add_argument("--seed", type=int, default=3)
    p_gal.add_argument("--out", default="galaxy_sim")

    sub.add_parser("demo", help="Run both modes with nice defaults")

    args = parser.parse_args()

    if args.mode == "flow":
        png, gif = run_flow_art(n_particles=args.particles, n_frames=args.frames,
                                 palette=args.palette, seed=args.seed, out_prefix=args.out)
        print(f"Saved {png} and {gif}")
    elif args.mode == "galaxy":
        png, gif = run_galaxy_sim(n_particles=args.particles, n_frames=args.frames,
                                   palette=args.palette, seed=args.seed, out_prefix=args.out)
        print(f"Saved {png} and {gif}")
    elif args.mode == "demo":
        print("Rendering flow-field art...")
        png1, gif1 = run_flow_art(out_prefix="flow_art_demo")
        print(f"  -> {png1}, {gif1}")
        print("Rendering galaxy simulation...")
        png2, gif2 = run_galaxy_sim(out_prefix="galaxy_sim_demo")
        print(f"  -> {png2}, {gif2}")


if __name__ == "__main__":
    main()
