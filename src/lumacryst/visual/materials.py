"""The material library (G12): how each kind of surface takes the light.

Five materials, chosen to cover what a structure figure needs rather than to be a
complete shading model: **matte** (a textbook plate), **glossy** (the default, a
highlight and a soft falloff), **metallic** (a tinted, blurred reflection),
**glass** (sees through, with refraction) and **translucent** (sees through without
bending the light, which is what a polyhedron or an isosurface wants).

A material is assigned per *surface* — the atoms, the bonds, the coordination
polyhedra, the isosurfaces — so a figure can show glassy polyhedra over matte atoms
without three dialogs. Each material is a handful of numbers, which both renderers
read: the path tracer builds a principled BSDF from them, and the viewport
approximates them in its own shading (it has one lighting model for everything, so
the atoms' material sets the tone and the transparent ones only change opacity).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: The surfaces that can carry a material of their own.
SURFACES = ("atoms", "bonds", "polyhedra", "isosurfaces")
#: What each surface is made of unless the user says otherwise. Everything starts
#: glossy — a finish, not a transparency: polyhedra and isosurfaces already have an
#: opacity of their own, and a material only dims them further when one that sees
#: through is chosen on purpose.
DEFAULTS = dict.fromkeys(("atoms", "bonds", "polyhedra", "isosurfaces"), "glossy")
#: The mesh roles each surface covers (:class:`~lumacryst.visual.scene.MeshBatch`).
ROLES = {"polyhedron": "polyhedra", "isosurface": "isosurfaces", "arrow": "atoms"}


@dataclass(frozen=True)
class Material:
    """How a surface scatters light, in the terms a principled BSDF takes."""

    name: str
    label: str
    #: 0 is a mirror, 1 is fully diffuse.
    roughness: float
    metallic: float
    specular: float
    #: How much of the surface is there at all (1 is solid).
    opacity: float = 1.0
    #: How much light goes through it and is bent (glass).
    transmission: float = 0.0
    ior: float = 1.5

    @property
    def transparent(self) -> bool:
        return self.opacity < 1.0 or self.transmission > 0.0


LIBRARY: dict[str, Material] = {
    "matte": Material("matte", "Matte", roughness=0.85, metallic=0.0, specular=0.25),
    "glossy": Material("glossy", "Glossy", roughness=0.30, metallic=0.0, specular=0.50),
    "metallic": Material("metallic", "Metallic", roughness=0.32, metallic=0.75, specular=0.50),
    "glass": Material(
        "glass",
        "Glass",
        roughness=0.05,
        metallic=0.0,
        specular=0.5,
        transmission=0.92,
        ior=1.52,
    ),
    "translucent": Material(
        "translucent",
        "Translucent",
        roughness=0.45,
        metallic=0.0,
        specular=0.35,
        opacity=0.45,
    ),
}

#: Lighting presets, shared by the viewport and the path tracer.
LIGHTING = ("studio", "soft", "dramatic", "daylight", "rim")


def of(name: str | None) -> Material:
    """One material by name; an unknown name falls back to the default look."""
    if not name:
        return LIBRARY[DEFAULTS["atoms"]]
    return LIBRARY.get(str(name), LIBRARY[DEFAULTS["atoms"]])


def chosen(assignment, surface: str) -> Material:
    """The material of one surface, from whatever the style carries.

    ``assignment`` may be a mapping, a sequence of (surface, material) pairs — which
    is what a style stores, so it stays easy to write to a recipe — or a single name
    meaning every surface at once.
    """
    if surface not in SURFACES:
        raise KeyError(f"unknown surface {surface!r}; choose from {', '.join(SURFACES)}")
    if isinstance(assignment, str):
        return of(assignment)
    table = as_dict(assignment)
    return of(table.get(surface, DEFAULTS[surface]))


def as_dict(assignment) -> dict[str, str]:
    """A style's material assignment as {surface: material}, defaults filled in."""
    table = dict(DEFAULTS)
    if isinstance(assignment, str):
        return dict.fromkeys(SURFACES, assignment)
    pairs = assignment.items() if isinstance(assignment, dict) else list(assignment or ())
    for surface, material in pairs:
        if surface in SURFACES and material in LIBRARY:
            table[surface] = material
    return table


def as_pairs(table) -> tuple[tuple[str, str], ...]:
    """The assignment as a tuple of pairs: hashable, and writes to a recipe as it is."""
    resolved = as_dict(table)
    return tuple((surface, resolved[surface]) for surface in SURFACES)


def for_role(assignment, role: str) -> Material:
    """The material a mesh of this role is made of."""
    return chosen(assignment, ROLES.get(role, "isosurfaces"))


def opacity_for(assignment, role: str, given: float) -> float:
    """The opacity a mesh should be drawn with: the user's own alpha, dimmed by the
    material when the material is a see-through one."""
    material = for_role(assignment, role)
    if not material.transparent:
        return float(given)
    through = material.opacity * (1.0 - 0.5 * material.transmission)
    return float(np.clip(given * through, 0.04, 1.0))


def shading_for(material: Material, base):
    """The viewport's shading for a material, keeping everything else of ``base``.

    The viewport has one lighting model for the whole scene, so this is the atoms'
    material translated into it: a rougher surface spreads its highlight and dims it,
    a metal keeps a tight bright one.
    """
    from dataclasses import replace

    if base.bands:  # line art and flat shading answer to the render mode, not to this
        return base
    shine = float(np.clip(4.0 + 120.0 * (1.0 - material.roughness) ** 2, 4.0, 160.0))
    strength = material.specular * (1.0 - 0.6 * material.roughness)
    if material.metallic:
        strength *= 1.0 + material.metallic
    diffuse = float(np.clip(0.78 * (1.0 - 0.45 * material.metallic), 0.2, 1.0))
    return replace(base, specular=float(np.clip(strength, 0.0, 1.5)), shininess=shine,
                   diffuse=diffuse)  # fmt: skip


def bsdf(material: Material, rgb_linear) -> dict:
    """A Mitsuba principled BSDF, as a plain dictionary (no renderer needed here)."""
    color = {"type": "rgb", "value": [float(x) for x in rgb_linear[:3]]}
    surface: dict = {
        "type": "principled",
        "base_color": color,
        "roughness": float(material.roughness),
    }
    if material.metallic:
        surface["metallic"] = float(material.metallic)
    if material.transmission:
        # a principled BSDF takes either the reflectance or the index of refraction,
        # and for something you see through it is the index that means anything
        surface["spec_trans"] = float(material.transmission)
        surface["eta"] = float(material.ior)
    else:
        surface["specular"] = float(material.specular)
    return surface
