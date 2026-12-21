"""Take the pictures of the examples on the welcome page.

    python tools/welcome_pictures.py

Writes one PNG per example of ``lumacryst.gui.welcome.EXAMPLES`` into
``src/lumacryst/gui/pictures``, at twice the size of a card so they stay sharp on a
high-resolution screen. Each is the example as it opens, drawn headlessly with the
software adapter, so it can be taken again on any machine. Run by hand when the
examples or the default look change; the pictures are committed.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src" / "lumacryst" / "gui" / "pictures"


def main() -> int:
    os.environ["LUMACRYST_CONFIG_DIR"] = tempfile.mkdtemp(prefix="lumacryst-welcome-")
    import numpy as np
    import pygfx
    from PIL import Image

    pygfx.renderers.wgpu.enable_wgpu_features("!float32-filterable")
    from dataclasses import replace

    from lumacryst.gui.welcome import CARD, EXAMPLES
    from lumacryst.render.realtime.view import render_image
    from lumacryst.support import gallery
    from lumacryst.visual.build import Style, build_scene, style_for_new_structure

    size = (2 * CARD.width(), 2 * CARD.height())
    OUT.mkdir(parents=True, exist_ok=True)
    for key in EXAMPLES:
        data = gallery.by_key(key).build()
        style = replace(style_for_new_structure(Style()), show_axes=False)
        scene = build_scene(data, style)
        # a little more room than the view gives: the card is small
        scene = replace(scene, camera=replace(scene.camera, radius=scene.camera.radius * 1.12))
        image = render_image(scene, size=(2 * size[0], 2 * size[1]), style=style)
        picture = Image.fromarray(np.ascontiguousarray(image[..., :3]))
        picture = picture.resize(size, Image.Resampling.LANCZOS)
        target = OUT / f"{key}.png"
        picture.save(target, optimize=True)
        print(f"{target.name}: {target.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
