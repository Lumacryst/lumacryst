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
    if mode in ("space-filling", "wireframe"):
        # the spheres swallow the bonds; lines replace them
        assert scene.n_cylinders == 0
    else:
        # methane has no polyhedron (its ligands are the less electronegative ones),
        # so polyhedral mode falls back to the bonds it would otherwise hide
        assert scene.n_cylinders == 4
    assert scene.camera is not None and scene.camera.radius > 0
    if mode == "wireframe":
        assert scene.lines  # the bonds themselves, in colour groups
    else:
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


# ------------------------------------------------------------------ E01: five styles
def _rutile():
    from ase import Atoms

    a, c, u = 4.594, 2.959, 0.305
    sites = [
        (0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (u, u, 0.0),
        (1 - u, 1 - u, 0.0),
        (0.5 + u, 0.5 - u, 0.5),
        (0.5 - u, 0.5 + u, 0.5),
    ]
    return Atoms("Ti2O4", cell=[a, a, c], pbc=True, scaled_positions=sites)


def _with_bonds(atoms):
    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.core.data import DataCollection, Structure

    structure = Structure.from_ase(atoms)
    return DataCollection(structure=structure, bonds=detect_bonds(structure))


def test_there_are_five_styles() -> None:
    from lumacryst.visual.build import STYLES

    assert set(STYLES) == {"ball-and-stick", "space-filling", "stick", "wireframe", "polyhedral"}


def test_every_style_builds_a_scene_with_something_in_it() -> None:
    from lumacryst.visual.build import STYLES, Style, build_scene

    data = _with_bonds(_rutile())
    for mode in STYLES:
        scene = build_scene(data, Style(mode=mode))
        drawn = len(scene.spheres) + len(scene.cylinders) + len(scene.lines) + len(scene.meshes)
        assert drawn, f"{mode} drew nothing"


def test_wireframe_draws_lines_and_no_cylinders() -> None:
    """The point of the mode: lines are nearly free, cylinders are not."""
    from lumacryst.visual.build import Style, build_scene

    data = _with_bonds(_rutile())
    wire = build_scene(data, Style(mode="wireframe"))
    balls = build_scene(data, Style(mode="ball-and-stick"))
    assert not wire.cylinders
    assert balls.cylinders
    # one batch per element colour, plus the cell: far fewer batches than bonds
    assert 1 < len(wire.lines) <= 6
    wire_segments = sum(len(line.points) // 2 for line in wire.lines)
    assert wire_segments > sum(len(line.points) // 2 for line in balls.lines)


def test_wireframe_bonds_keep_both_atoms_colours() -> None:
    from lumacryst.visual.build import Style, build_scene, element_colors

    data = _with_bonds(_rutile())
    scene = build_scene(data, Style(mode="wireframe"))
    drawn = {tuple(round(c, 3) for c in line.color[:3]) for line in scene.lines}
    numbers = data.structure.numbers
    expected = {tuple(round(float(c), 3) for c in rgba[:3]) for rgba in element_colors(numbers)}
    assert expected & drawn, "neither element's colour appears in the wireframe"


def test_wireframe_atoms_are_vertices_not_balls() -> None:
    from lumacryst.visual.build import WIREFRAME_ATOM, Style, atom_radii

    numbers = _rutile().numbers
    small = atom_radii(numbers, Style(mode="wireframe"))
    assert small.max() == pytest.approx(WIREFRAME_ATOM)
    assert (small < atom_radii(numbers, Style(mode="ball-and-stick"))).all()


def test_the_atom_scale_still_has_an_effect_in_the_new_styles() -> None:
    from lumacryst.visual.build import Style, atom_radii

    numbers = _rutile().numbers
    for mode in ("wireframe", "polyhedral"):
        plain = atom_radii(numbers, Style(mode=mode))
        bigger = atom_radii(numbers, Style(mode=mode, atom_scale=0.9))
        assert (bigger > plain).all(), mode


def test_polyhedral_shows_polyhedra_instead_of_bonds() -> None:
    from lumacryst.visual.build import Style, build_scene

    scene = build_scene(_with_bonds(_rutile()), Style(mode="polyhedral"))
    assert scene.meshes, "no polyhedra"
    assert any(mesh.role == "polyhedron" for mesh in scene.meshes)
    assert not scene.cylinders, "bonds would hide inside the polyhedra"
    assert not scene.warnings


def test_polyhedral_atoms_shrink_back_but_stay_visible() -> None:
    from lumacryst.visual.build import Style, atom_radii, build_scene

    numbers = _rutile().numbers
    radii = atom_radii(numbers, Style(mode="polyhedral"))
    assert (radii > 0).all()
    assert (radii < atom_radii(numbers, Style(mode="ball-and-stick"))).all()
    scene = build_scene(_with_bonds(_rutile()), Style(mode="polyhedral"))
    assert scene.spheres


def test_polyhedral_falls_back_to_bonds_when_there_is_no_polyhedron() -> None:
    """A water molecule has two bonds: not enough to bound a volume."""
    from ase.build import molecule

    from lumacryst.visual.build import Style, build_scene

    scene = build_scene(_with_bonds(molecule("H2O")), Style(mode="polyhedral"))
    assert not [m for m in scene.meshes if m.role == "polyhedron"]
    assert scene.cylinders, "with no polyhedra the bonds must come back"
    assert any("polyhedra" in w for w in scene.warnings)


def test_a_structure_without_bonds_survives_the_new_styles() -> None:
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.visual.build import Style, build_scene

    data = DataCollection(structure=Structure.from_ase(_rutile()))
    for mode in ("wireframe", "polyhedral"):
        scene = build_scene(data, Style(mode=mode))
        assert scene.spheres, mode


def test_a_solid_is_matte_and_lit_from_the_camera():
    """Owner, 29 Dec: grain boundaries with even, crisp atoms. No highlight on a solid
    drawn as touching spheres; balls and sticks keep theirs."""
    from ase.build import bulk

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.visual.build import Style, build_scene
    from lumacryst.visual.recipe import apply_preset, matches

    data = DataCollection(structure=Structure.from_ase(bulk("Fe", cubic=True)))
    preset = apply_preset(Style(), "Matte solid")
    assert matches(preset, "Matte solid") and preset.ambient_occlusion > 0
    solid = build_scene(data, preset).shading
    assert solid.specular == 0.0 and solid.frontal == 1.0
    balls = build_scene(data, Style()).shading
    assert balls.specular > 0 and balls.frontal == 0.0


def _alloy():
    from ase.build import bulk

    from lumacryst.core.data import Structure

    atoms = bulk("Fe", cubic=True) * (4, 4, 4)
    atoms.symbols[63] = "Cr"
    return Structure.from_ase(atoms)


def test_the_host_fades_and_the_rest_stays_solid():
    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.core.data import DataCollection
    from lumacryst.visual.build import Style, build_scene, style_from_dict, style_to_dict

    s = _alloy()
    data = DataCollection(structure=s, bonds=detect_bonds(s))
    style = Style(mode="space-filling", boundary=False, fade="element == 'Fe'", fade_opacity=0.3)
    solid, veil = build_scene(data, style).spheres
    assert (len(solid), len(veil)) == (1, 127) and veil.faded and not solid.faded
    assert np.allclose(veil.colors[:, 3], 0.3) and list(solid.ids) == [63]
    # a selected atom is seen; of a bond, only the half at the solid atom is solid
    solid, veil = build_scene(data, style, selection={5}).spheres
    assert sorted(solid.ids) == [5, 63]
    sticks = build_scene(data, style.__class__(**{**style.__dict__, "mode": "stick"}))
    bonds = {b.faded: len(b) for b in sticks.cylinders[:2]}
    assert bonds[False] == 8 and bonds[True] > 1000
    # kept in a project; nothing to fade is no fuss; a mistake is said
    assert style_from_dict(style_to_dict(style)).fade == style.fade
    assert len(build_scene(data, Style(fade="element == 'W'")).spheres) == 1
    wrong = build_scene(data, Style(fade="element = 'W'"))
    assert any("Nothing is faded" in w for w in wrong.warnings)


def test_a_veil_does_not_add_up_with_thickness():
    pytest.importorskip("pygfx")
    from lumacryst.render.realtime.view import render_image
    from lumacryst.visual.scene import CameraSpec, RenderScene, SphereBatch

    def picture(layers):
        """A blue atom behind ``layers`` grey ones at 40 %, seen along -z."""
        z = np.array([0.0, *(3.0 * (k + 1) for k in range(layers))])
        centers = np.stack([0 * z, 0 * z, z], axis=1)
        grey = np.tile([0.6, 0.6, 0.6, 0.4], (layers, 1))
        spheres = [SphereBatch(centers[:1], [1.0], [[0.1, 0.2, 1.0, 1.0]], [0])]
        if layers:
            spheres.append(SphereBatch(centers[1:], np.ones(layers), grey,
                                       np.arange(1, layers + 1), faded=True))  # fmt: skip
        scene = RenderScene(spheres=spheres, background=(1.0, 1.0, 1.0, 1.0))
        scene.camera = CameraSpec((0, 0, 0), 2.0, (0, 0, -1), (0, 1, 0), "orthographic")
        try:
            image = render_image(scene, size=(80, 80), safe_mode=True)
        except Exception as e:
            pytest.skip(f"no graphics adapter: {e}")
        return image[40, 40, :3].astype(int)

    bare, one, five = picture(0), picture(1), picture(5)
    assert abs(bare - one).max() > 20  # it is a veil
    assert one[2] > one[0] + 30  # and the blue atom shows through it
    assert abs(one - five).max() <= 2  # five layers look like one


def test_a_faded_host_in_svg_pdf_and_path_tracing(tmp_path):
    """One layer there too: the picture without the host and the one with it, mixed."""
    from lumacryst.render.export import vector
    from lumacryst.visual.scene import unveil

    data = DataCollection(structure=_alloy())
    scene = build_scene(data, Style(mode="space-filling", boundary=False, show_cell=False,
                                    fade="element == 'Fe'", fade_opacity=0.3))  # fmt: skip
    left, bare, whole = unveil(scene)
    assert left == pytest.approx(0.3) and bare.n_spheres == 1 and whole.n_spheres == 128
    assert unveil(bare) is None and unveil(whole) is None
    page = vector.build_page(scene, (300, 300))
    text = vector.write_svg(page, tmp_path / "a.svg").read_text(encoding="utf-8")
    assert text.count('<g opacity="0.300">') == text.count("</g>") == 1
    assert "fill-opacity" not in text  # which would add up
    assert text.count("<circle") == 1 + 128
    assert vector.write_matplotlib(page, tmp_path / "a.pdf").stat().st_size > 1000
    half = vector.crop_page(page, (0.0, 0.0, 0.5, 1.0))
    assert half.whole.width == half.faded.width == 150

    from lumacryst.render.pathtrace.mitsuba_backend import _mix

    white, black = (np.full((2, 2, 4), [v, v, v, 255], np.uint8) for v in (255, 0))
    assert (_mix(white, white, 0.3) == 255).all()
    assert _mix(white, black, 0.5)[0, 0, 0] == 188  # half the light, not half the number


def test_path_tracing_a_faded_host_is_two_renders(monkeypatch):
    """Half the samples each; the floor and the lights stay where they were."""
    from lumacryst.render.pathtrace import mitsuba_backend as mb
    from lumacryst.visual.scene import unveil

    data = DataCollection(structure=_alloy())
    scene = build_scene(data, Style(mode="space-filling", boundary=False, show_cell=False,
                                    fade="element == 'Fe'", fade_opacity=0.3))  # fmt: skip
    seen, done, shown = [], [], []

    def fake(rs, cam, settings, mask, progress, cancelled, pass_spp, preview):
        assert unveil(rs) is None  # or it would never end
        seen.append((rs, settings.spp))
        progress(1.0)
        value = 100 if len(seen) == 1 else 200
        image = np.full((2, 2, 4), [value, value, value, 255], np.uint8)
        preview(image, 0.5)
        return image

    monkeypatch.setattr(mb, "render", fake)
    settings = mb.PathTraceSettings(spp=64)
    image = mb._render_veiled(scene, unveil(scene), None, settings, None, done.append, None,
                              16, lambda im, f: shown.append((im[0, 0, 0], f)))  # fmt: skip
    (bare, a), (whole, b) = seen
    assert a == b == 32 and done == [0.5, 1.0]
    assert [f for _, f in shown] == [0.25, 0.75] and shown[0][0] == 100
    assert 100 < image[0, 0, 0] < 200
    up = np.array([0.0, 0.0, 1.0])
    assert mb.ground_height(bare, up) == mb.ground_height(whole, up)
    assert np.allclose(bare.extent(), whole.extent())
