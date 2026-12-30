"""Turn a RenderScene into pygfx objects and render it (interactive or offscreen)."""

from __future__ import annotations

import numpy as np
import pygfx as gfx

from lumacryst.render.realtime import gpu
from lumacryst.render.realtime.impostors import (
    AtomSpheres,
    BondCylinders,
    ImpostorMaterial,
    VeilMaterial,
)
from lumacryst.visual.scene import CameraSpec, RenderScene, ViewCamera


def _srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class SceneGraph:
    """pygfx scene built from a RenderScene; reusable across renderers."""

    def __init__(self):
        self.root = gfx.Scene()
        self.content = gfx.Group()
        self.background = gfx.Background.from_color("#ffffff")
        self.root.add(self.background, self.content)
        self.material = ImpostorMaterial(pick_write=True)
        self.veil_materials = (VeilMaterial("depth"), VeilMaterial("colour"))
        # Lights for meshes (isosurfaces); impostor atoms shade themselves.
        self.root.add(gfx.AmbientLight(intensity=0.9))
        self.headlight = gfx.DirectionalLight(intensity=2.2)
        self.render_scene: RenderScene | None = None
        #: id(object) -> (role, ids, centres): what a click on an instance hit, and where
        self._pick_map: dict[int, tuple[str, np.ndarray, np.ndarray]] = {}
        #: The same for the frame still on screen, until the new scene is drawn: a click
        #: is looked up in the drawn frame, whose objects a refresh has replaced by then.
        self._drawn_map: dict[int, tuple[str, np.ndarray, np.ndarray]] = {}
        self._drawn_objects: list[gfx.WorldObject] = []
        #: Text objects that turn to face the camera (atom labels, triad letters).
        self._billboards: list[gfx.WorldObject] = []
        #: Axis triad (E10), drawn in a corner by :meth:`render_triad`.
        self.triad = gfx.Scene()
        self.triad.add(gfx.AmbientLight(intensity=1.0))
        self.triad_camera = gfx.OrthographicCamera(3.0, 3.0)
        self.triad_camera.local.position = (0, 0, 10)
        self._triad_texts: list[gfx.WorldObject] = []
        self.has_triad = False
        #: Legend and scale bar (E10): a flat scene drawn in screen space over a
        #: corner, like the triad. Screen-space text does not render on the software
        #: adapter, so these are world-space objects seen by an orthographic camera
        #: whose units are pixels — which also makes their size exact.
        self.overlay = gfx.Scene()
        self.overlay.add(gfx.AmbientLight(intensity=1.0))
        self.overlay_camera = gfx.OrthographicCamera(100, 100)
        self.overlay_camera.local.position = (0, 0, 10)
        self.has_overlay = False
        self._overlay_spec: tuple = (None, None, (0, 0))
        #: Outline of a box or lasso being dragged (in logical pixels, y down), drawn
        #: over everything by :meth:`render_region`; None when nothing is dragged.
        self.region = gfx.Scene()
        self.frame = gfx.Scene()  # the outline of the active pane
        self.region_camera = gfx.OrthographicCamera(100, 100)
        self.region_camera.local.position = (0, 0, 10)
        self.region_points: np.ndarray | None = None
        #: A caption at the bottom of the view (the idle showcase): title, detail.
        self.caption = gfx.Scene()
        self.caption_text: tuple[str, str] | None = None
        self._caption_built_for: tuple = ()
        self._caption_opacity = 1.0

    @property
    def has_caption(self) -> bool:
        return self.caption_text is not None

    def set_caption(self, title: str | None, detail: str = "", opacity: float = 1.0) -> None:
        """Show ``title`` and ``detail`` in a dark box at the bottom; ``None`` takes
        the caption away. ``opacity`` fades it without laying the text out again."""
        self.caption_text = None if title is None else (str(title), str(detail))
        self._caption_opacity = float(min(max(opacity, 0.0), 1.0))
        for obj in self.caption.children:
            material = getattr(obj, "material", None)
            if material is not None:
                material.opacity = self._caption_opacity

    def render_caption(self, renderer) -> None:
        if self.caption_text is None:
            return
        width, height = (int(v) for v in renderer.logical_size)
        signature = (self.caption_text, width, height)
        if signature != self._caption_built_for:
            self._build_caption(width, height)
            self._caption_built_for = signature
        self.overlay_camera.width = max(width, 1)
        self.overlay_camera.height = max(height, 1)
        self.overlay_camera.local.position = (width / 2, -height / 2, 10)
        renderer.render(self.caption, self.overlay_camera, rect=(0, 0, width, height),
                        clear=False)  # fmt: skip

    def _build_caption(self, width: int, height: int) -> None:
        title, detail = self.caption_text
        self.caption.clear()
        self.caption.add(gfx.AmbientLight(intensity=1.0))
        big, small, pad, margin = 18.0, 13.0, 12.0, 18.0
        lines = [(title, big)] + ([(detail, small)] if detail else [])
        # a generous estimate of the text's width: the box is for legibility, not a fit
        text_w = max(len(t) * size * 0.56 for t, size in lines)
        box_w = min(text_w + 2 * pad, width - 2 * margin)
        box_h = sum(size * 1.45 for _t, size in lines) + 2 * pad - 4
        # bottom centre: the axis triad has the bottom-left corner, the legend and the
        # scale bar the others
        x0, y0 = max(margin, (width - box_w) / 2), height - margin - box_h
        panel = gfx.Mesh(gfx.plane_geometry(box_w, box_h),
                         gfx.MeshBasicMaterial(color=(0.05, 0.06, 0.08, 0.72),
                                               depth_test=False))  # fmt: skip
        panel.local.position = (x0 + box_w / 2, -(y0 + box_h / 2), -1)
        panel.render_order = 29
        self.caption.add(panel)
        y = y0 + pad
        for k, (text, size) in enumerate(lines):
            colour = (1.0, 1.0, 1.0, 1.0) if k == 0 else (0.82, 0.86, 0.92, 1.0)
            obj = _flat_text(text, size, colour, "top-left")
            obj.local.position = (x0 + pad, -y, 0)
            self.caption.add(obj)
            y += size * 1.45
        self.set_caption(title, detail, self._caption_opacity)

    def set_scene(self, rs: RenderScene) -> None:
        self.render_scene = rs
        self.material.apply(rs.shading)
        self._keep_drawn(rs)
        self.content.clear()
        self._pick_map = {}
        self._billboards = []
        veils = []
        for b in rs.spheres:
            if len(b) and b.faded:
                veils.append((AtomSpheres, (b.centers, b.radii, b.colors)))
            elif len(b):
                obj = AtomSpheres(b.centers, b.radii, b.colors, self.material)
                self._pick_map[id(obj)] = (b.role, b.ids, b.centers)
                self.content.add(obj)
        for c in rs.cylinders:
            if len(c) and c.faded:
                veils.append((BondCylinders, (c.p0, c.p1, c.radii, c.colors0, c.colors1)))
            elif len(c):
                self.content.add(
                    BondCylinders(c.p0, c.p1, c.radii, c.colors0, c.colors1, self.material)
                )
        for order, material in enumerate(self.veil_materials if veils else ()):
            material.apply(rs.shading)
            for kind, arrays in veils:
                obj = kind(*arrays, material)
                obj.render_order = order - 2  # after the solid atoms, before other blending
                self.content.add(obj)
        for m in rs.meshes:
            if len(m):
                self.content.add(_mesh(m))
        for cloud in rs.volumes:
            from lumacryst.render.realtime.volume import cloud_objects

            for obj in cloud_objects(cloud):
                self.content.add(obj)
        for ls in rs.lines:
            if len(ls.points):
                kw = {"dash_pattern": (5, 3)} if ls.dashed else {}
                material = gfx.LineSegmentMaterial(
                    thickness=ls.width, color=ls.color, aa=True, depth_test=not ls.on_top, **kw
                )
                line = gfx.Line(gfx.Geometry(positions=ls.points), material)
                if ls.on_top:
                    line.render_order = 10
                self.content.add(line)
        for lb in rs.labels:
            for pos, text in zip(lb.positions, lb.texts, strict=True):
                obj = _label(text, lb.size, lb.color)
                obj.local.position = tuple(float(x) for x in pos)
                self.content.add(obj)
                self._billboards.append(obj)
        self._set_triad(rs.axes)
        self._overlay_spec = (rs.legend, rs.scale_bar, (0, 0))
        self.has_overlay = rs.legend is not None or rs.scale_bar is not None
        self.set_background(rs.background, rs.background_top)

    def _set_triad(self, axes) -> None:
        self.triad.clear()
        self.triad.add(gfx.AmbientLight(intensity=1.0))
        self._triad_texts = []
        self.has_triad = axes is not None
        if axes is None:
            return
        vectors, names = axes
        colors = ("#d62728", "#2ca02c", "#1f77b4")
        for v, name, color in zip(np.asarray(vectors, float), names, colors, strict=True):
            d = v / (np.linalg.norm(v) or 1.0)
            line = gfx.Line(
                gfx.Geometry(positions=np.array([[0, 0, 0], d], np.float32)),
                gfx.LineSegmentMaterial(thickness=3.0, color=color, aa=True),
            )
            self.triad.add(line)
            text = _label(name, 0.42, color)
            text.local.position = tuple(float(x) for x in d * 1.18)
            self.triad.add(text)
            self._triad_texts.append(text)

    # ------------------------------------------------------------------ overlays
    def render_overlay(self, renderer, camera=None) -> None:
        """Draw the legend and the scale bar over what was just rendered (E10).

        The bar's length on screen follows the camera, so the overlay is rebuilt when
        the view has changed; everything else about it is fixed.
        """
        if not self.has_overlay:
            return
        width, height = renderer.logical_size
        width, height = int(width), int(height)
        legend, bar, built_for = self._overlay_spec
        per_angstrom = _pixels_per_angstrom(camera, height) if bar is not None else 0.0
        signature = (width, height, round(per_angstrom, 3))
        if built_for != signature:
            self._build_overlay(legend, bar, width, height, per_angstrom)
            self._overlay_spec = (legend, bar, signature)
        self.overlay_camera.width = max(width, 1)
        self.overlay_camera.height = max(height, 1)
        self.overlay_camera.local.position = (width / 2, -height / 2, 10)
        # clear=False: the overlay goes over the frame that was just drawn
        renderer.render(self.overlay, self.overlay_camera, rect=(0, 0, width, height),
                        clear=False)  # fmt: skip

    def _build_overlay(self, legend, bar, width: int, height: int, per_angstrom: float) -> None:
        """Lay the overlay out in pixels, with y downwards from the top-left corner."""
        self.overlay.clear()
        self.overlay.add(gfx.AmbientLight(intensity=1.0))
        margin = 14.0
        if legend is not None and len(legend):
            size = float(legend.size)
            step = size * 1.55
            block = step * len(legend)
            right = legend.corner.endswith("right")
            x = width - margin if right else margin
            y = margin if legend.corner.startswith("top") else height - margin - block
            for k, (label, rgba) in enumerate(legend.entries):
                top = y + k * step
                swatch = gfx.Mesh(
                    gfx.plane_geometry(size, size),
                    gfx.MeshBasicMaterial(color=tuple(float(c) for c in rgba)),
                )
                sx = x - size / 2 if right else x + size / 2
                swatch.local.position = (sx, -(top + size / 2), 0)
                self.overlay.add(swatch)
                text = _flat_text(label, size, legend.color,
                                  "middle-right" if right else "middle-left")  # fmt: skip
                tx = x - size - 6 if right else x + size + 6
                text.local.position = (tx, -(top + size / 2), 0)
                self.overlay.add(text)
        if bar is not None and per_angstrom > 0:
            length = float(bar.length) * per_angstrom
            length = max(10.0, min(length, width - 2 * margin))
            right = bar.corner.endswith("right")
            x1 = width - margin if right else margin + length
            x0 = x1 - length
            y = margin + bar.size if bar.corner.startswith("top") else height - margin
            tint = tuple(float(c) for c in bar.color)
            material = gfx.LineSegmentMaterial(thickness=float(bar.thickness), aa=True, color=tint)
            points = np.array([[x0, -y, 0], [x1, -y, 0]], np.float32)
            line = gfx.Line(gfx.Geometry(positions=points), material)
            self.overlay.add(line)
            text = _flat_text(bar.label, float(bar.size), bar.color, "bottom-center")
            text.local.position = ((x0 + x1) / 2, -(y - bar.thickness - 3), 0)
            self.overlay.add(text)

    def set_region(self, points, color=(0.12, 0.45, 0.95, 1.0)) -> None:
        """Show the outline of a region being dragged; ``None`` removes it."""
        self.region.clear()
        if points is None or len(points) < 2:
            self.region_points = None
            return
        pts = np.asarray(points, np.float32).reshape(-1, 2)
        self.region_points = pts
        closed = np.vstack([pts, pts[:1]])
        xyz = np.zeros((len(closed), 3), np.float32)
        xyz[:, 0], xyz[:, 1] = closed[:, 0], -closed[:, 1]
        for order, (thickness, tint) in enumerate(((4.0, (1.0, 1.0, 1.0, 0.9)), (2.0, color))):
            # no depth test: the scene's depth buffer is still bound under the overlay
            material = gfx.LineMaterial(thickness=thickness, color=tint, aa=True,
                                        depth_test=False)  # fmt: skip
            line = gfx.Line(gfx.Geometry(positions=xyz), material)
            line.render_order = order
            self.region.add(line)

    def render_frame(self, renderer, rect, color=(0.12, 0.45, 0.95, 1.0),
                     flush: bool = True) -> None:  # fmt: skip
        """Outline ``rect`` (x, y, width, height in logical pixels): the active pane
        of a split view (G09)."""
        x, y, w, h = (float(v) for v in rect)
        inset = 1.5
        corners = np.array([[x + inset, y + inset], [x + w - inset, y + inset],
                            [x + w - inset, y + h - inset], [x + inset, y + h - inset],
                            [x + inset, y + inset]], np.float32)  # fmt: skip
        xyz = np.zeros((5, 3), np.float32)
        xyz[:, 0], xyz[:, 1] = corners[:, 0], -corners[:, 1]
        self.frame.clear()
        material = gfx.LineMaterial(thickness=3.0, color=color, aa=True, depth_test=False)
        self.frame.add(gfx.Line(gfx.Geometry(positions=xyz), material))
        width, height = (int(v) for v in renderer.logical_size)
        self.region_camera.width = max(width, 1)
        self.region_camera.height = max(height, 1)
        self.region_camera.local.position = (width / 2, -height / 2, 10)
        renderer.render(self.frame, self.region_camera, rect=(0, 0, width, height),
                        clear=False, flush=flush)  # fmt: skip

    def render_region(self, renderer) -> None:
        """Draw the region outline over what was just rendered."""
        if self.region_points is None:
            return
        width, height = (int(v) for v in renderer.logical_size)
        self.region_camera.width = max(width, 1)
        self.region_camera.height = max(height, 1)
        self.region_camera.local.position = (width / 2, -height / 2, 10)
        renderer.render(self.region, self.region_camera, rect=(0, 0, width, height),
                        clear=False)  # fmt: skip

    def face(self, camera: gfx.Camera) -> None:
        """Turn labels towards the camera and align the triad with it (call per frame)."""
        q = camera.world.rotation
        for obj in self._billboards:
            obj.local.rotation = q
        if self.has_triad:
            import pylinalg as la

            self.triad_camera.local.rotation = q
            self.triad_camera.local.position = la.vec_transform_quat((0.0, 0.0, 10.0), q)
            for obj in self._triad_texts:
                obj.local.rotation = q

    def render_triad(self, renderer, size_px: int = 90) -> None:
        """Draw the axis triad in the bottom-left corner of what was just rendered."""
        if not self.has_triad:
            return
        _w, h = renderer.logical_size
        renderer.render(self.triad, self.triad_camera, rect=(0, h - size_px, size_px, size_px))

    def attach_camera(self, camera: gfx.Camera) -> None:
        """Put the camera in the scene with a headlight, so meshes are lit from the
        viewer the way the impostor atoms are."""
        if camera.parent is not self.root:
            self.root.add(camera)
        if self.headlight.parent is not camera:
            camera.add(self.headlight)
            self.headlight.local.position = (0, 0, 0)

    def _keep_drawn(self, rs: RenderScene) -> None:
        """Before the scene is replaced: keep what a click on the frame on screen needs, for
        the kinds of sphere that stay the same (a selection changes only their look). An
        index into atoms that have since moved or gone would mean another atom."""
        if not self._drawn_map:
            self._drawn_map = dict(self._pick_map)
            self._drawn_objects = [o for o in self.content.children if id(o) in self._pick_map]
        new = [(b.role, b.ids, b.centers) for b in rs.spheres if len(b) and not b.faded]
        for role in {entry[0] for entry in self._drawn_map.values()}:
            old = [entry for entry in self._drawn_map.values() if entry[0] == role]
            now = [entry for entry in new if entry[0] == role]
            same = len(old) == len(now) and all(
                np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
                for a, b in zip(old, now, strict=True)
            )
            if not same:
                self._drawn_map = {k: e for k, e in self._drawn_map.items() if e[0] != role}

    def drawn(self) -> None:
        """The scene has been drawn: clicks are looked up in it from now on."""
        self._drawn_map, self._drawn_objects = {}, []

    def _picked_entry(self, info: dict):
        obj = info.get("world_object")
        if obj is None or "instance_index" not in info:
            return None
        return self._pick_map.get(id(obj)) or self._drawn_map.get(id(obj))

    def pick(self, info: dict) -> tuple[str, int] | None:
        """(role, index) from ``renderer.get_pick_info`` output, e.g. ("atom", 12)."""
        entry = self._picked_entry(info)
        if entry is None:
            return None
        role, ids, _centers = entry
        k = int(info["instance_index"])
        return (role, int(ids[k])) if 0 <= k < len(ids) else None

    def pick_position(self, info: dict) -> np.ndarray | None:
        """Centre of the clicked instance (the periodic image that was clicked)."""
        entry = self._picked_entry(info)
        if entry is None:
            return None
        k = int(info["instance_index"])
        centers = entry[2]
        return np.asarray(centers[k], float) if 0 <= k < len(centers) else None

    def atom_from_pick(self, info: dict) -> int | None:
        hit = self.pick(info)
        return hit[1] if hit and hit[0] == "atom" else None

    def set_background(self, rgba, top=None) -> None:
        """A flat canvas, or a gradient from ``rgba`` at the bottom to ``top`` (G12)."""
        # Background colours are given in sRGB; pygfx takes them as such.
        bottom = tuple(float(x) for x in rgba)
        if top is None:
            self.background.material.set_colors(bottom)
        else:
            self.background.material.set_colors(bottom, tuple(float(x) for x in top))


def _flat_text(text: str, size: float, color, anchor: str) -> gfx.Text:
    """Text for the pixel-space overlay: no billboarding, no depth test (E10)."""
    material = gfx.TextMaterial(
        color=tuple(float(c) for c in color) if not isinstance(color, str) else color,
        outline_color="#00000000", outline_thickness=0.0, depth_test=False,
    )  # fmt: skip
    obj = gfx.Text(text=text, font_size=size, anchor=anchor, material=material)
    obj.render_order = 30
    return obj


def _pixels_per_angstrom(camera, height_px: int) -> float:
    """How many pixels an ångström covers at the centre of the view."""
    if camera is None or height_px <= 0:
        return 0.0
    try:
        state = camera.get_state()
    except Exception:  # pragma: no cover - not a camera
        return 0.0
    fov = float(state.get("fov", 0.0) or 0.0)
    if fov < 1e-6:  # orthographic: the view height is in world units
        world = float(state.get("height", 0.0) or 0.0)
        return height_px / world if world > 0 else 0.0
    position = np.asarray(state.get("position", (0.0, 0.0, 1.0)), float)
    target = state.get("target")
    distance = (
        float(np.linalg.norm(position - np.asarray(target, float)))
        if target is not None
        else float(np.linalg.norm(position))
    )
    if distance <= 0:
        return 0.0
    world = 2.0 * distance * np.tan(np.radians(fov) / 2.0)
    return height_px / world if world > 0 else 0.0


def _label(text: str, size: float, color) -> gfx.Text:
    """World-space text (scales with zoom), drawn over everything; turned towards the
    camera by :meth:`SceneGraph.face`."""
    material = gfx.TextMaterial(color=color if isinstance(color, str) else tuple(color),
                                outline_color="#ffffff", outline_thickness=0.25,
                                depth_test=False)  # fmt: skip
    obj = gfx.Text(text=text, font_size=size, anchor="bottom-left", material=material)
    obj.render_order = 20
    return obj


def _mesh(m) -> gfx.Mesh:
    """Translucent, two-sided, unpickable mesh drawn after the opaque atoms."""
    r, g, b, a = (float(x) for x in m.color)
    opaque = a >= 0.999
    painted = getattr(m, "vertex_colors", None) is not None
    material = gfx.MeshPhongMaterial(
        color=(r, g, b, 1.0),
        color_mode="vertex" if painted else "auto",
        opacity=a,
        shininess=40,
        specular="#3a3a3a",
        side="both",
        pick_write=False,
        alpha_mode="solid" if opaque else "blend",
        depth_write=opaque,
    )
    geometry = gfx.Geometry(positions=m.vertices, indices=m.faces, normals=m.normals)
    if painted:
        # an isosurface painted with a second field (F06): the opacity stays the
        # material's, so a translucent surface keeps its transparency
        geometry.colors = np.ascontiguousarray(m.vertex_colors, dtype=np.float32)
    return gfx.Mesh(geometry, material)


def make_camera(spec: CameraSpec | None, aspect: float = 4 / 3) -> gfx.Camera:
    if spec is None:
        spec = CameraSpec(center=(0.0, 0.0, 0.0), radius=5.0)
    fov = spec.fov if spec.projection == "perspective" else 0
    cam = gfx.PerspectiveCamera(fov, aspect, depth_range=None)
    fit_camera(cam, spec)
    return cam


def fit_camera(cam: gfx.Camera, spec: CameraSpec, margin: float = 1.08) -> None:
    """Frame the bounding sphere given by the spec."""
    if spec.projection == "perspective":
        cam.fov = spec.fov
    else:
        cam.fov = 0
    cam.show_object(
        (*spec.center, spec.radius * margin), view_dir=spec.view_dir, up=spec.up, scale=1.0
    )


def view_camera(camera: gfx.Camera, size: tuple[int, int]) -> ViewCamera:
    """Freeze a pygfx camera into a backend-neutral ViewCamera for an image of ``size``.

    The field of view is read from pygfx's own projection matrix at that aspect ratio,
    so other renderers frame the scene exactly like the viewport.
    """
    cam = gfx.PerspectiveCamera()
    cam.set_state(camera.get_state())
    cam.set_view_size(*size)  # projection_matrix is recomputed lazily
    world = np.asarray(cam.world.matrix)
    eye = world[:3, 3]
    forward = -world[:3, 2] / np.linalg.norm(world[:3, 2])
    up = world[:3, 1] / np.linalg.norm(world[:3, 1])
    proj = np.asarray(cam.projection_matrix)
    as_tuple = lambda v: tuple(float(x) for x in v)  # noqa: E731
    if cam.fov > 0:
        fov_y = float(np.degrees(2 * np.arctan(1.0 / proj[1, 1])))
        return ViewCamera(as_tuple(eye), as_tuple(forward), as_tuple(up), fov_y=fov_y)
    return ViewCamera(as_tuple(eye), as_tuple(forward), as_tuple(up),
                      ortho_height=float(2.0 / proj[1, 1]))  # fmt: skip


def camera_for(rs: RenderScene, size: tuple[int, int], camera_state: dict | None = None):
    """pygfx camera framing ``rs`` (or restored from ``camera_state``) for ``size``."""
    camera = make_camera(rs.camera, aspect=size[0] / size[1])
    if camera_state:
        camera.set_state(camera_state)
    return camera


def render_image(
    rs: RenderScene,
    size: tuple[int, int] = (1200, 900),
    camera_state: dict | None = None,
    transparent: bool = False,
    safe_mode: bool = False,
    ambient_occlusion: float = 0.0,
    ao_radius: float = 2.5,
    shadows: float = 0.0,
    shadow_reach: float = 6.0,
    style=None,
) -> np.ndarray:
    """Render headlessly; returns an (H, W, 4) uint8 sRGBA image.

    Pass ``style`` and the screen-space effects it asks for — occlusion and soft
    shadows (G01) — are applied, so a saved picture matches the window instead of
    quietly losing them. The four scalars are the older way of saying the same thing.
    """
    from rendercanvas.offscreen import RenderCanvas

    gpu.configure(safe_mode)
    w, h = size
    canvas = RenderCanvas(size=(w, h), pixel_ratio=1)
    # pygfx draws at twice the size and scales down, for smooth edges. A big picture
    # needs no help, and four times its pixels in GPU memory (a 4× export, 3740 ×
    # 2812, is 42 million) did not fit on the owner's card: nothing was saved.
    ratio = 2 if w * h <= SUPERSAMPLE_UP_TO else 1
    renderer = gfx.renderers.WgpuRenderer(canvas, pixel_ratio=ratio)
    graph = SceneGraph()
    graph.set_scene(rs)
    if transparent:
        graph.background.visible = False
    camera = make_camera(rs.camera, aspect=w / h)
    if camera_state:
        camera.set_state(camera_state)
    graph.attach_camera(camera)
    graph.face(camera)
    if style is not None:  # the style is the authority when it is given
        ambient_occlusion = float(getattr(style, "ambient_occlusion", 0.0) or 0.0)
        ao_radius = float(getattr(style, "ao_radius", 2.5) or 2.5)
        shadows = float(getattr(style, "shadows", 0.0) or 0.0)
        shadow_reach = float(getattr(style, "shadow_reach", 6.0) or 6.0)
    if ambient_occlusion > 0:  # so a saved picture matches the window (G01)
        from lumacryst.render.realtime import occlusion

        occlusion.apply_to(renderer, camera, ambient_occlusion, ao_radius, 1.0, h)
    if shadows > 0:  # likewise for the shadows (G01)
        from lumacryst.render.realtime import shadows as soft_shadows

        soft_shadows.apply_to(renderer, camera, shadows, shadow_reach, 1.0, h,
                              frontal=rs.shading.frontal)  # fmt: skip

    def draw() -> None:
        corners = graph.has_triad or graph.has_overlay
        renderer.render(graph.root, camera, flush=not corners)
        if corners:  # the legend and the scale bar belong in a saved picture too (E10)
            graph.render_triad(renderer)
            graph.render_overlay(renderer, camera)

    canvas.request_draw(draw)
    img = np.asarray(canvas.draw()).copy()
    if transparent:
        img = _unpremultiply(img)
    return img


#: Pictures of up to this many pixels are drawn at twice the size and scaled down.
SUPERSAMPLE_UP_TO = 4_000_000


def _unpremultiply(img: np.ndarray) -> np.ndarray:
    a = img[..., 3:4].astype(np.float32) / 255.0
    rgb = img[..., :3].astype(np.float32)
    out = img.copy()
    nz = a[..., 0] > 0
    out[..., :3][nz] = np.clip(rgb[nz] / a[nz], 0, 255).astype(np.uint8)
    return out
