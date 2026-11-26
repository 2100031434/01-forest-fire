import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # no real window during tests

import numpy as np  # noqa: E402

from forestfire.viewer import render  # noqa: E402
from helpers import make_state  # noqa: E402


def test_render_colours_each_state():
    img = render(make_state([".TBA"]))
    assert img.shape == (1, 4, 3) and img.dtype == np.uint8
    assert len({tuple(px) for px in img[0]}) == 4  # four distinct colours
