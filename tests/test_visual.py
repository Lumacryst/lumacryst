import numpy as np
import pytest
from ase.build import bulk, molecule

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.core.data import DataCollection, Structure
from lumacryst.visual.build import STYLES, Style, build_scene, cell_edges
from lumacryst.visual.elements import element_colors, vdw_radius
from lumacryst.visual.scene import SphereBatch


def data_of(atoms):
    s = Structure.from_ase(atoms)
    return DataCollection(structure=s, bonds=detect_bonds(s))


def test_element_colors_shape_and_unknown():
    c = element_colors(np.array([1, 8, 500]))
    assert c.shape == (3, 4) and np.all(c[:, 3] == 1)
    np.testing.assert_allclose(c[2, :3], [1, 0, 1])  # out-of-range → magenta


def test_vdw_fallback_has_no_nan():
    assert not np.isnan(vdw_radius(np.arange(1, 104))).any()


def test_cell_edges():
    e = cell_edges(np.eye(3) * 2)
    assert e.shape == (24, 3)
    lengths = np.linalg.norm(e[1::2] - e[0::2], axis=1)
    np.testing.assert_allclose(lengths, 2.0)


@pytest.mark.parametrize("mode", STYLES)
def test_build_scene_styles(mode):
    scene = build_scene(data_of(molecule("CH4")), Style(mode=mode))
    assert scene.n_spheres == 5
    if mode == "space-filling":
        assert scene.n_cylinders == 0
    else:
        assert scene.n_cylinders == 4
    assert scene.camera is not None and scene.camera.radius > 0
    assert not scene.lines  # molecule without a cell


def test_periodic_bonds_without_boundary_are_half_bonds():
    d = data_of(bulk("Si", "diamond", a=5.43))
    scene = build_scene(d, Style(boundary=False, complete_bonds=False))
    assert scene.n_spheres == 2
    n_periodic = int(d.bonds.periodic.sum())
    assert scene.n_cylinders == (len(d.bonds) - n_periodic) + 2 * n_periodic
    assert len(scene.lines) == 1  # unit cell


def _counts(scene, structure):
    from collections import Counter

    return Counter(np.array(structure.symbols)[scene.spheres[0].ids])


def test_boundary_atoms_nacl_27():
    d = data_of(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    scene = build_scene(d)
    assert _counts(scene, d.structure) == {"Na": 14, "Cl": 13}
    assert scene.n_cylinders == 54  # all nearest-neighbour bonds inside the cube, no stubs


def test_boundary_atoms_silicon_18():
    d = data_of(bulk("Si", "diamond", a=5.43, cubic=True))
    assert build_scene(d).n_spheres == 18


def test_repeat_images():
    d = data_of(bulk("Si", "diamond", a=5.43, cubic=True))
    scene = build_scene(d, Style(boundary=False, repeat=(2, 2, 1)))
    assert scene.n_spheres == 32
    assert set(scene.spheres[0].ids) == set(range(8))  # images report their atom index


def test_display_wraps_atoms_into_cell():
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.positions += atoms.cell[0] * 1.5  # move everything outside the cell
    d = data_of(atoms)
    pos = build_scene(d, Style(boundary=False)).spheres[0].centers
    frac = np.linalg.solve(d.structure.cell.T, pos.T).T
    assert frac.min() > -1e-3 and frac.max() < 1 + 1e-3


def test_bonded_neighbours_complete_adsorbates():
    from ase.build import fcc111

    from lumacryst.builders.adsorption import find_sites, place_adsorbate

    slab = fcc111("Pt", (3, 3, 3), vacuum=8.0)
    s0 = Structure.from_ase(slab)
    # A hollow site whose Pt atoms lie in different periodic images (spans the edge).
    site = next(
        x for x in find_sites(s0)
        if x.kind == "fcc"
        and max(np.linalg.norm(s0.positions[list(x.atoms)] - x.position, axis=1)) > 2.0
    )  # fmt: skip
    d = data_of(place_adsorbate(slab, "CO", site.position, site.normal, 1.3))
    c_index = d.structure.symbols.index("C")
    n_c_bonds = int(np.sum(d.bonds.pairs == c_index))
    assert n_c_bonds == 4  # 3 Pt + 1 O

    def bonds_at_carbon(scene):
        b = scene.spheres[0]
        centres = b.centers
        c_pos = centres[b.ids == c_index][0]
        cyl = scene.cylinders[0]
        full = half = 0
        for p0, p1 in zip(cyl.p0, cyl.p1, strict=True):
            for a, other in ((p0, p1), (p1, p0)):
                if np.linalg.norm(a - c_pos) < 1e-4:
                    ends_on_atom = np.min(np.linalg.norm(centres - other, axis=1)) < 1e-4
                    full += ends_on_atom
                    half += not ends_on_atom
        return full, half

    full_off, half_off = bonds_at_carbon(
        build_scene(d, Style(boundary=False, complete_bonds=False))
    )
    full_on, half_on = bonds_at_carbon(build_scene(d, Style(boundary=False, complete_bonds=True)))
    assert half_off >= 1 and full_off + half_off == 4  # broken across the boundary
    assert (full_on, half_on) == (4, 0)  # complete: every bond ends on a drawn atom
    assert bonds_at_carbon(build_scene(d))[1] == 0  # automatic mode completes slabs


def test_selection_highlights_every_image():
    d = data_of(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    scene = build_scene(d, selection={0})
    b = scene.spheres[0]
    tinted = b.colors[b.ids == 0]
    assert len(tinted) == 8  # the corner Na is drawn at all 8 corners
    assert np.allclose(tinted, tinted[0])


def test_batch_validation():
    with pytest.raises(ValueError):
        SphereBatch(np.zeros((3, 3)), np.zeros(2), np.zeros((3, 4)), np.arange(3))
    with pytest.raises(ValueError):
        Style(mode="cartoon")


def test_neighbour_images_bring_whole_molecules():
    """A boundary Pt image bonded to C must bring the whole CO, never a lone C."""
    from ase.build import fcc111

    from lumacryst.builders.adsorption import find_sites, place_adsorbate

    slab = fcc111("Pt", (3, 3, 3), vacuum=8.0)
    s0 = Structure.from_ase(slab)
    atoms = slab
    for site in [x for x in find_sites(s0) if x.kind == "ontop"][:3]:
        atoms = place_adsorbate(atoms, "CO", site.position, site.normal, 1.85)
    d = data_of(atoms)
    ids = build_scene(d).spheres[0].ids
    sym = np.array(d.structure.symbols)[ids]
    assert (sym == "C").sum() == (sym == "O").sum()


# ------------------------------------------- line art, presets and recipes (G13, G07, G16)
def test_render_modes_describe_the_shading():
    from lumacryst.visual.build import RENDER_MODES, Style, shading_for

    smooth = shading_for(Style())
    assert smooth.bands == 0 and smooth.outline == 0.0
    art = shading_for(Style(render_mode="line-art"))
    assert art.bands == 3 and art.outline > 0 and art.specular == 0.0
    flat = shading_for(Style(render_mode="flat"))
    assert flat.bands == 1 and flat.diffuse == 0.0
    assert set(RENDER_MODES) == {"shaded", "line-art", "flat"}
    # the outline follows the canvas, so it shows on a dark one too
    on_dark = shading_for(Style(render_mode="line-art", background=(0.1, 0.1, 0.1, 1.0)))
    assert on_dark.outline_color[0] > 0.5


def test_scene_carries_the_shading():
    from ase.build import bulk

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.visual.build import Style, build_scene

    data = DataCollection(structure=Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True)))
    assert build_scene(data, Style()).shading.bands == 0
    assert build_scene(data, Style(render_mode="line-art")).shading.bands == 3


def test_presets_and_recipes(tmp_path):
    from lumacryst.visual import recipe as recipes
    from lumacryst.visual.build import Style

    style = Style(repeat=(2, 2, 2), show_labels=True)
    for name in recipes.PRESETS:
        out = recipes.apply_preset(style, name)
        assert recipes.matches(out, name)
        assert out.repeat == (2, 2, 2)  # a preset is a look, not a structure setting
    assert not recipes.matches(style, "Greyscale print")
    with pytest.raises(KeyError):
        recipes.apply_preset(style, "No Such Preset")

    grey = recipes.apply_preset(style, "Greyscale print")
    recipe = recipes.from_style(grey, camera={"position": [1.0, 2.0, 3.0]}, name="Figure 1",
                                preset="Greyscale print")  # fmt: skip
    path = recipes.save(tmp_path / "fig", recipe)
    assert path.name == "fig.lcrecipe"
    back = recipes.load(path)
    assert back.name == "Figure 1" and back.preset == "Greyscale print"
    assert back.camera == {"position": [1.0, 2.0, 3.0]}
    assert "repeat" not in back.style  # structure settings stay out
    restored = recipes.style_from(back, Style(repeat=(3, 1, 1)))
    assert restored.render_mode == "line-art" and restored.color_scheme == "colorblind"
    assert restored.repeat == (3, 1, 1)  # the structure's own settings are kept

    (tmp_path / "bad.lcrecipe").write_text("not json")
    with pytest.raises(recipes.RecipeError, match="Could not read"):
        recipes.load(tmp_path / "bad.lcrecipe")
    (tmp_path / "other.lcrecipe").write_text('{"hello": 1}')
    with pytest.raises(recipes.RecipeError, match="not a render recipe"):
        recipes.load(tmp_path / "other.lcrecipe")
    (tmp_path / "new.lcrecipe").write_text('{"format": 99, "style": {}}')
    with pytest.raises(recipes.RecipeError, match="newer version"):
        recipes.load(tmp_path / "new.lcrecipe")


def test_material_library():
    """G12: a material per surface, in the viewport's terms and the renderer's."""
    from lumacryst.visual import materials as library

    assert set(library.SURFACES) == {"atoms", "bonds", "polyhedra", "isosurfaces"}
    assert set(library.LIBRARY) >= {"matte", "glossy", "metallic", "glass", "translucent"}
    assert library.of("nonsense").name == "glossy"  # an unknown name is not an error

    # an assignment may be pairs, a mapping, or one name for everything
    pairs = library.as_pairs({"atoms": "matte", "polyhedra": "glass"})
    assert dict(pairs)["atoms"] == "matte" and dict(pairs)["bonds"] == "glossy"
    assert library.chosen(pairs, "polyhedra").name == "glass"
    assert library.chosen("metallic", "bonds").name == "metallic"
    assert library.as_dict(()) == library.DEFAULTS
    with pytest.raises(KeyError):
        library.chosen(pairs, "walls")

    # the viewport's shading follows the atoms' finish
    from lumacryst.visual.scene import Shading

    matte = library.shading_for(library.of("matte"), Shading())
    glossy = library.shading_for(library.of("glossy"), Shading())
    metallic = library.shading_for(library.of("metallic"), Shading())
    assert matte.specular < glossy.specular < metallic.specular
    assert matte.shininess < glossy.shininess
    assert metallic.diffuse < glossy.diffuse  # a metal takes its colour from reflection
    # line art and flat shading answer to the render mode, not to the material
    banded = Shading(bands=3, outline=0.3)
    assert library.shading_for(library.of("metallic"), banded) == banded

    # only a see-through material changes what a mesh lets through
    assert library.opacity_for(pairs, "isosurface", 0.5) == pytest.approx(0.5)
    assert library.opacity_for(pairs, "polyhedron", 0.5) < 0.5
    assert library.opacity_for({"polyhedra": "translucent"}, "polyhedron", 0.8) == pytest.approx(
        0.8 * 0.45
    )

    # the BSDF is a plain dictionary, and glass is described by its index of refraction
    glass = library.bsdf(library.of("glass"), (0.4, 0.5, 0.6))
    assert glass["type"] == "principled" and glass["spec_trans"] > 0.5
    assert "eta" in glass and "specular" not in glass
    assert "specular" in library.bsdf(library.of("matte"), (0.4, 0.5, 0.6))


def test_materials_reach_the_scene():
    from ase.spacegroup import crystal

    from lumacryst.visual import materials as library

    rutile = crystal(["Ti", "O"], basis=[(0, 0, 0), (0.3049, 0.3049, 0)], spacegroup=136,
                     cellpar=[4.594, 4.594, 2.959, 90, 90, 90])  # fmt: skip
    rutile_data = data_of(rutile)
    plain = build_scene(rutile_data, Style(show_polyhedra=True))
    glassy = build_scene(rutile_data, Style(show_polyhedra=True,
                                            materials=(("polyhedra", "glass"),)))  # fmt: skip
    assert dict(glassy.materials)["polyhedra"] == "glass"
    assert dict(plain.materials)["polyhedra"] == library.DEFAULTS["polyhedra"]
    before = [m.color[3] for m in plain.meshes if m.role == "polyhedron"]
    after = [m.color[3] for m in glassy.meshes if m.role == "polyhedron"]
    assert after and all(a < b for a, b in zip(after, before, strict=True))

    # the atoms' material shows up in the shading the scene carries
    matte = build_scene(rutile_data, Style(materials=(("atoms", "matte"),)))
    assert matte.shading.specular < plain.shading.specular
