"""Subsurface and bottom-face adsorption sites (R46)."""

from collections import Counter

import numpy as np
import pytest
from ase.build import fcc100, fcc111

from lumacryst.builders.adsorption import SiteError, find_sites
from lumacryst.core.data import Structure


def test_subsurface_voids_of_fcc111_on_both_faces():
    st = Structure.from_ase(fcc111("Pd", (2, 2, 4), vacuum=10.0))
    top = find_sites(st, depth="subsurface")
    bottom = find_sites(st, face="bottom", depth="subsurface")
    assert Counter(s.kind for s in top) == {"octahedral": 4, "tetrahedral": 8}
    assert Counter(s.kind for s in bottom) == Counter(s.kind for s in top)
    assert all(s.normal[2] > 0.99 for s in top) and all(s.normal[2] < -0.99 for s in bottom)
    z = st.positions[:, 2]
    assert all(z.max() - 2.3 < s.position[2] < z.max() for s in top)
    assert all(z.min() < s.position[2] < z.min() + 2.3 for s in bottom)


def test_bottom_face_surface_sites_mirror_the_top():
    st = Structure.from_ase(fcc100("Pt", (2, 2, 3), vacuum=10.0))
    top, bottom = find_sites(st), find_sites(st, face="bottom")
    assert Counter(s.kind for s in top) == Counter(s.kind for s in bottom)
    assert min(s.position[2] for s in bottom) == pytest.approx(st.positions[:, 2].min())


def test_subsurface_needs_three_layers_and_a_face():
    with pytest.raises(SiteError, match="three layers"):
        find_sites(Structure.from_ase(fcc111("Pt", (2, 2, 2), vacuum=10.0)), depth="subsurface")
    with pytest.raises(SiteError, match="top or bottom"):
        find_sites(Structure.from_ase(fcc111("Pt", (2, 2, 3), vacuum=10.0)), face="side")


def test_an_atom_in_a_void_is_placed_at_height_zero():
    from lumacryst.core.data import DataCollection
    from lumacryst.pipeline.steps import AddAdsorbate, StepError

    st = Structure.from_ase(fcc111("Pt", (2, 2, 3), vacuum=10.0))
    site = find_sites(st, depth="subsurface")[0]
    out = AddAdsorbate("H", site.position, site.normal, 0.0, site=site.kind).apply(
        DataCollection(structure=st))  # fmt: skip
    assert np.allclose(out.structure.positions[-1], site.position)
    with pytest.raises(StepError, match=r"between 0\.3"):
        AddAdsorbate("H", site.position, site.normal, 0.0, site="fcc").apply(
            DataCollection(structure=st))  # fmt: skip
