"""Live pygame view.   Run: uv run forestfire-view [--config config.yaml] [--seed 7]

Keys
  space        pause / resume (starts paused)
  . or n       advance one tick (handy while paused)
  r            restart with the next seed
  arrow keys   wind blows toward that direction (restarts with the same seed)
  [ and ]      wind strength -/+ 0.1 (restarts with the same seed)
  esc / q      quit

Why restart when the wind changes? A run is "seed + config". Changing config mid-run
would make what you see impossible to reproduce.
"""

from __future__ import annotations

import argparse

import numpy as np
import pygame

from forestfire.config import SimConfig, load_config
from forestfire.rules import step
from forestfire.sim import make_rng
from forestfire.state import ASH, BURNING, EMPTY, TREE, ForestState, init_state

HUD_HEIGHT = 44
KEY_TO_WIND = {pygame.K_UP: "N", pygame.K_DOWN: "S", pygame.K_LEFT: "W", pygame.K_RIGHT: "E"}

DRY_TREE = np.array([70, 160, 50])
WET_TREE = np.array([20, 90, 80])


def render(state: ForestState) -> np.ndarray:
    """Turn the grid into an (H, W, 3) RGB image. Wetter trees are drawn darker and bluer."""
    h, w = state.grid.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[state.grid == EMPTY] = (40, 30, 20)
    m = state.moisture[..., None]
    tree_rgb = (DRY_TREE * (1 - m) + WET_TREE * m).astype(np.uint8)
    trees = state.grid == TREE
    img[trees] = tree_rgb[trees]
    img[state.grid == BURNING] = (255, 120, 20)
    img[state.grid == ASH] = (110, 110, 110)
    return img


class App:
    def __init__(self, cfg: SimConfig, seed: int):
        self.cfg, self.seed = cfg, seed
        g, v = cfg.grid, cfg.viewer
        self.size = (g.width * v.cell_size, g.height * v.cell_size)
        self.screen = pygame.display.set_mode((self.size[0], self.size[1] + HUD_HEIGHT))
        self.font = pygame.font.SysFont("menlo,monospace", 14)
        self.clock = pygame.time.Clock()
        self.paused = True
        self.error: str | None = None
        self.reset()

    def reset(self) -> None:
        self.rng = make_rng(self.seed)
        self.state = init_state(self.cfg, self.rng)
        self.error = None
        pygame.display.set_caption(f"Forest fire  seed={self.seed}")

    def advance(self) -> None:
        try:
            self.state = step(self.state, self.cfg, self.rng)
        except NotImplementedError:
            self.error = "step() not written yet: see src/forestfire/rules.py"
            self.paused = True

    def set_wind(self, **changes) -> None:
        self.cfg = self.cfg.replace(wind=self.cfg.wind.__class__(**{
            "blows_toward": self.cfg.wind.blows_toward, "strength": self.cfg.wind.strength, **changes}))
        self.reset()

    def handle(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.QUIT:
            return False
        if event.type != pygame.KEYDOWN:
            return True
        k = event.key
        if k in (pygame.K_ESCAPE, pygame.K_q):
            return False
        if k == pygame.K_SPACE:
            self.paused = not self.paused
        elif k in (pygame.K_PERIOD, pygame.K_n):
            self.advance()
        elif k == pygame.K_r:
            self.seed += 1
            self.reset()
        elif k in KEY_TO_WIND:
            self.set_wind(blows_toward=KEY_TO_WIND[k])
        elif k == pygame.K_LEFTBRACKET:
            self.set_wind(strength=round(max(0.0, self.cfg.wind.strength - 0.1), 2))
        elif k == pygame.K_RIGHTBRACKET:
            self.set_wind(strength=round(min(1.0, self.cfg.wind.strength + 0.1), 2))
        return True

    def draw(self) -> None:
        surf = pygame.surfarray.make_surface(render(self.state).swapaxes(0, 1))  # pygame wants (W, H)
        self.screen.blit(pygame.transform.scale(surf, self.size), (0, 0))
        pygame.draw.rect(self.screen, (15, 15, 15), (0, self.size[1], self.size[0], HUD_HEIGHT))
        s, w = self.state, self.cfg.wind
        burning = int((s.grid == BURNING).sum())
        line1 = (f"tick {s.tick:5d}  trees {s.tree_density:5.1%}  burning {burning:4d}  "
                 f"fires {s.next_fire_id - 1}  {'PAUSED' if self.paused else ''}")
        line2 = self.error or (f"seed {self.seed}  wind -> {w.blows_toward} {w.strength:.1f}  "
                               f"p_grow {self.cfg.rates.p_grow}  [space . r arrows [ ]]")
        color = (255, 110, 110) if self.error else (200, 200, 200)
        self.screen.blit(self.font.render(line1, True, (230, 230, 230)), (8, self.size[1] + 4))
        self.screen.blit(self.font.render(line2, True, color), (8, self.size[1] + 23))
        pygame.display.flip()

    def run(self) -> None:
        running = True
        while running:
            for event in pygame.event.get():
                running = running and self.handle(event)
            if not self.paused:
                self.advance()
            self.draw()
            self.clock.tick(self.cfg.viewer.fps)


def main() -> None:
    ap = argparse.ArgumentParser(description="Live forest-fire viewer")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seed", type=int, default=None, help="overrides config seed")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pygame.init()
    try:
        App(cfg, cfg.seed if args.seed is None else args.seed).run()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
