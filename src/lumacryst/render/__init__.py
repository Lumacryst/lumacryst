"""Render backends. Only this package may import pygfx, wgpu or mitsuba."""

#: Render backends added by plugins (O04): name -> render(scene, **kwargs).
PLUGIN_BACKENDS: dict[str, object] = {}
