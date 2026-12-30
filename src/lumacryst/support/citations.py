""" "Cite what you used" (O08).

Every library we wrap and every published method we implement has a reference. This
module keeps them in one place, works out which ones a session actually used (from the
pipeline steps, the files read and the analyses opened), and writes out BibTeX plus a
draft Methods paragraph. Nothing here touches the network: the entries are stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Reference:
    """One thing to cite."""

    key: str
    title: str
    bibtex: str
    note: str = ""  # what it was used for, in a Methods sentence
    doi: str = ""
    url: str = ""
    version_of: str = ""  # import name whose version is worth recording

    def with_version(self, version: str) -> str:
        """The BibTeX entry, with a version note when we know one."""
        if not version or "version" in self.bibtex.lower():
            return self.bibtex
        return self.bibtex.replace("\n}", f",\n  note = {{version {version}}}\n}}")


def _ref(key, title, bibtex, note="", doi="", url="", version_of="") -> Reference:
    return Reference(key, title, bibtex.strip(), note, doi, url, version_of)


REFERENCES: dict[str, Reference] = {
    "lumacryst": _ref(
        "lumacryst",
        "LumaCryst",
        """
@software{lumacryst,
  title = {LumaCryst: building, visualising and analysing crystal structures},
  author = {Boakye, Dennis},
  url = {https://github.com/Lumacryst/lumacryst}
}""",
        "Structures were built, visualised and analysed with LumaCryst",
        url="https://github.com/Lumacryst/lumacryst",
        version_of="lumacryst",
    ),
    "ase": _ref(
        "ase2017",
        "Atomic Simulation Environment (ASE)",
        """
@article{ase2017,
  title = {The atomic simulation environment---a Python library for working with atoms},
  author = {Larsen, Ask Hjorth and Mortensen, Jens J{\\o}rgen and Blomqvist, Jakob and
            others},
  journal = {Journal of Physics: Condensed Matter},
  volume = {29}, number = {27}, pages = {273002}, year = {2017},
  doi = {10.1088/1361-648X/aa680e}
}""",
        "structures were read, written and manipulated with ASE",
        doi="10.1088/1361-648X/aa680e",
        version_of="ase",
    ),
    "pymatgen": _ref(
        "pymatgen2013",
        "Python Materials Genomics (pymatgen)",
        """
@article{pymatgen2013,
  title = {Python Materials Genomics (pymatgen): A robust, open-source python library
           for materials analysis},
  author = {Ong, Shyue Ping and Richards, William Davidson and Jain, Anubhav and others},
  journal = {Computational Materials Science},
  volume = {68}, pages = {314--319}, year = {2013},
  doi = {10.1016/j.commatsci.2012.10.028}
}""",
        "crystallographic data were handled with pymatgen",
        doi="10.1016/j.commatsci.2012.10.028",
        version_of="pymatgen",
    ),
    "spglib": _ref(
        "spglib",
        "spglib",
        """
@article{spglib,
  title = {Spglib: a software library for crystal symmetry search},
  author = {Togo, Atsushi and Tanaka, Isao},
  journal = {arXiv preprint arXiv:1808.01590}, year = {2018}
}""",
        "symmetry was determined with spglib",
        url="https://spglib.readthedocs.io",
        version_of="spglib",
    ),
    "acat": _ref(
        "acat",
        "ACAT (Alloy Catalysis Automated Toolkit)",
        """
@software{acat,
  title = {ACAT: Alloy Catalysis Automated Toolkit},
  author = {Han, Shuang},
  url = {https://gitlab.com/asm-dtu/acat}
}""",
        "adsorption sites were enumerated with ACAT",
        url="https://gitlab.com/asm-dtu/acat",
        version_of="acat",
    ),
    "numpy": _ref(
        "numpy2020",
        "NumPy",
        """
@article{numpy2020,
  title = {Array programming with NumPy},
  author = {Harris, Charles R. and Millman, K. Jarrod and van der Walt, St{\\'e}fan J.
            and others},
  journal = {Nature}, volume = {585}, pages = {357--362}, year = {2020},
  doi = {10.1038/s41586-020-2649-2}
}""",
        doi="10.1038/s41586-020-2649-2",
        version_of="numpy",
    ),
    "scipy": _ref(
        "scipy2020",
        "SciPy",
        """
@article{scipy2020,
  title = {SciPy 1.0: fundamental algorithms for scientific computing in Python},
  author = {Virtanen, Pauli and Gommers, Ralf and Oliphant, Travis E. and others},
  journal = {Nature Methods}, volume = {17}, pages = {261--272}, year = {2020},
  doi = {10.1038/s41592-019-0686-2}
}""",
        "fits and interpolation used SciPy",
        doi="10.1038/s41592-019-0686-2",
        version_of="scipy",
    ),
    "matplotlib": _ref(
        "matplotlib2007",
        "Matplotlib",
        """
@article{matplotlib2007,
  title = {Matplotlib: A 2D graphics environment},
  author = {Hunter, John D.},
  journal = {Computing in Science \\& Engineering},
  volume = {9}, number = {3}, pages = {90--95}, year = {2007},
  doi = {10.1109/MCSE.2007.55}
}""",
        "plots were drawn with Matplotlib",
        doi="10.1109/MCSE.2007.55",
        version_of="matplotlib",
    ),
    "mitsuba": _ref(
        "mitsuba3",
        "Mitsuba 3",
        """
@software{mitsuba3,
  title = {Mitsuba 3 renderer},
  author = {Jakob, Wenzel and Speierer, S{\\'e}bastien and Roussel, Nicolas and others},
  year = {2022}, url = {https://mitsuba-renderer.org}
}""",
        "publication figures were path-traced with Mitsuba 3",
        url="https://mitsuba-renderer.org",
        version_of="mitsuba",
    ),
    "vasp": _ref(
        "vasp1996",
        "VASP",
        """
@article{vasp1996,
  title = {Efficient iterative schemes for ab initio total-energy calculations using a
           plane-wave basis set},
  author = {Kresse, G. and Furthm{\\"u}ller, J.},
  journal = {Physical Review B}, volume = {54}, number = {16}, pages = {11169--11186},
  year = {1996}, doi = {10.1103/PhysRevB.54.11169}
}""",
        "inputs were prepared for VASP",
        doi="10.1103/PhysRevB.54.11169",
    ),
    "qe2009": _ref(
        "giannozzi2009",
        "Quantum ESPRESSO",
        """
@article{giannozzi2009,
  title = {{QUANTUM ESPRESSO}: a modular and open-source software project for quantum
           simulations of materials},
  author = {Giannozzi, Paolo and others},
  journal = {Journal of Physics: Condensed Matter}, volume = {21}, pages = {395502},
  year = {2009}, doi = {10.1088/0953-8984/21/39/395502}
}""",
        "inputs were prepared for Quantum ESPRESSO",
        doi="10.1088/0953-8984/21/39/395502",
    ),
    "qe2017": _ref(
        "giannozzi2017",
        "Quantum ESPRESSO (advanced capabilities)",
        """
@article{giannozzi2017,
  title = {Advanced capabilities for materials modelling with {Quantum ESPRESSO}},
  author = {Giannozzi, P. and others},
  journal = {Journal of Physics: Condensed Matter}, volume = {29}, number = {46},
  pages = {465901}, year = {2017}, doi = {10.1088/1361-648X/aa8f79}
}""",
        "inputs were prepared for Quantum ESPRESSO",
        doi="10.1088/1361-648X/aa8f79",
    ),
    "paw": _ref(
        "paw1999",
        "PAW method as implemented in VASP",
        """
@article{paw1999,
  title = {From ultrasoft pseudopotentials to the projector augmented-wave method},
  author = {Kresse, G. and Joubert, D.},
  journal = {Physical Review B}, volume = {59}, number = {3}, pages = {1758--1775},
  year = {1999}, doi = {10.1103/PhysRevB.59.1758}
}""",
        doi="10.1103/PhysRevB.59.1758",
    ),
    "birch": _ref(
        "birch1947",
        "Birch--Murnaghan equation of state",
        """
@article{birch1947,
  title = {Finite elastic strain of cubic crystals},
  author = {Birch, Francis},
  journal = {Physical Review}, volume = {71}, number = {11}, pages = {809--824},
  year = {1947}, doi = {10.1103/PhysRev.71.809}
}""",
        "the equation of state was fitted with the Birch--Murnaghan form",
        doi="10.1103/PhysRev.71.809",
    ),
    "murnaghan": _ref(
        "murnaghan1944",
        "Murnaghan equation of state",
        """
@article{murnaghan1944,
  title = {The compressibility of media under extreme pressures},
  author = {Murnaghan, F. D.},
  journal = {Proceedings of the National Academy of Sciences},
  volume = {30}, number = {9}, pages = {244--247}, year = {1944},
  doi = {10.1073/pnas.30.9.244}
}""",
        doi="10.1073/pnas.30.9.244",
    ),
    "debye": _ref(
        "blanco2004",
        "Quasi-harmonic Debye model",
        """
@article{blanco2004,
  title = {GIBBS: isothermal-isobaric thermodynamics of solids from energy curves using
           a quasi-harmonic Debye model},
  author = {Blanco, M. A. and Francisco, E. and Lua{\\~n}a, V.},
  journal = {Computer Physics Communications}, volume = {158}, number = {1},
  pages = {57--72}, year = {2004}, doi = {10.1016/j.comphy.2003.12.001}
}""",
        "thermodynamic properties came from a quasi-harmonic Debye model",
        doi="10.1016/j.comphy.2003.12.001",
    ),
    "wulff": _ref(
        "wulff1901",
        "Wulff construction",
        """
@article{wulff1901,
  title = {Zur Frage der Geschwindigkeit des Wachstums und der Aufl{\\"o}sung der
           Krystallfl{\\"a}chen},
  author = {Wulff, G.},
  journal = {Zeitschrift f{\\"u}r Krystallographie und Mineralogie},
  volume = {34}, pages = {449--530}, year = {1901}
}""",
        "nanoparticle shapes came from a Wulff construction",
    ),
    "bader": _ref(
        "henkelman2006",
        "Grid-based Bader analysis",
        """
@article{henkelman2006,
  title = {A fast and robust algorithm for Bader decomposition of charge density},
  author = {Henkelman, Graeme and Arnaldsson, Andri and J{\\'o}nsson, Hannes},
  journal = {Computational Materials Science}, volume = {36}, number = {3},
  pages = {354--360}, year = {2006}, doi = {10.1016/j.commatsci.2005.04.010}
}""",
        "charges were partitioned with a grid-based Bader analysis",
        doi="10.1016/j.commatsci.2005.04.010",
    ),
    "robinson": _ref(
        "robinson1971",
        "Quadratic elongation and bond angle variance",
        """
@article{robinson1971,
  title = {Quadratic elongation: a quantitative measure of distortion in coordination
           polyhedra},
  author = {Robinson, Keith and Gibbs, G. V. and Ribbe, P. H.},
  journal = {Science}, volume = {172}, number = {3983}, pages = {567--570},
  year = {1971}, doi = {10.1126/science.172.3983.567}
}""",
        "polyhedral distortion was measured by quadratic elongation and bond angle variance",
        doi="10.1126/science.172.3983.567",
    ),
    "baur": _ref(
        "baur1974",
        "Distortion index",
        """
@article{baur1974,
  title = {The geometry of polyhedral distortions. Predictive relationships for the
           phosphate group},
  author = {Baur, W. H.},
  journal = {Acta Crystallographica Section B}, volume = {30}, number = {6},
  pages = {1195--1215}, year = {1974}, doi = {10.1107/S0567740874004560}
}""",
        "bond-length distortion was measured with Baur's distortion index",
        doi="10.1107/S0567740874004560",
    ),
    "brown": _ref(
        "brown1985",
        "Bond-valence parameters",
        """
@article{brown1985,
  title = {Bond-valence parameters obtained from a systematic analysis of the inorganic
           crystal structure database},
  author = {Brown, I. D. and Altermatt, D.},
  journal = {Acta Crystallographica Section B}, volume = {41}, number = {4},
  pages = {244--247}, year = {1985}, doi = {10.1107/S0108768185002063}
}""",
        "bond-valence sums were computed with b = 0.37 {\\AA}",
        doi="10.1107/S0108768185002063",
    ),
    "okeeffe": _ref(
        "okeeffe1991",
        "Bond-valence radii",
        """
@article{okeeffe1991,
  title = {Atom sizes and bond lengths in molecules and crystals},
  author = {O'Keeffe, M. and Brese, N. E.},
  journal = {Journal of the American Chemical Society}, volume = {113}, number = {9},
  pages = {3226--3229}, year = {1991}, doi = {10.1021/ja00009a002}
}""",
        "bond-valence parameters R0 came from the bond-valence radii of O'Keeffe and Brese",
        doi="10.1021/ja00009a002",
    ),
    "thouless": _ref(
        "thouless1974",
        "Inverse participation ratio",
        """
@article{thouless1974,
  title = {Electrons in disordered systems and the theory of localization},
  author = {Thouless, D. J.},
  journal = {Physics Reports}, volume = {13}, number = {3}, pages = {93--142},
  year = {1974}, doi = {10.1016/0370-1573(74)90029-5}
}""",
        "localisation was measured by the inverse participation ratio",
        doi="10.1016/0370-1573(74)90029-5",
    ),
    "lany": _ref(
        "lany2008",
        "Potential alignment for charged defects",
        """
@article{lany2008,
  title = {Assessment of correction methods for the band-gap problem and for finite-size
           effects in supercell defect calculations},
  author = {Lany, Stephan and Zunger, Alex},
  journal = {Physical Review B}, volume = {78}, number = {23}, pages = {235104},
  year = {2008}, doi = {10.1103/PhysRevB.78.235104}
}""",
        "charged-defect energies were aligned with the potential far from the defect",
        doi="10.1103/PhysRevB.78.235104",
    ),
    "vandewalle": _ref(
        "vandewalle1987",
        "Band offsets from the potential lineup",
        """
@article{vandewalle1987,
  title = {Theoretical calculations of heterojunction discontinuities in the Si/Ge system},
  author = {Van de Walle, Chris G. and Martin, Richard M.},
  journal = {Physical Review B}, volume = {35}, number = {15}, pages = {8154--8165},
  year = {1987}, doi = {10.1103/PhysRevB.35.8154}
}""",
        "band offsets were obtained from the macroscopic potential lineup",
        doi="10.1103/PhysRevB.35.8154",
    ),
    "crystalnn": _ref(
        "pan2021",
        "CrystalNN coordination numbers",
        """
@article{pan2021,
  title = {Benchmarking Coordination Number Prediction Algorithms on Inorganic Crystal
           Structures},
  author = {Pan, Hillary and Ganose, Alex M. and Horton, Matthew and others},
  journal = {Inorganic Chemistry}, volume = {60}, number = {3}, pages = {1590--1603},
  year = {2021}, doi = {10.1021/acs.inorgchem.0c02996}
}""",
        "coordination numbers were assigned with CrystalNN",
        doi="10.1021/acs.inorgchem.0c02996",
    ),
    "tersoff_hamann": _ref(
        "tersoff1985",
        "Theory of the scanning tunneling microscope",
        """
@article{tersoff1985,
  title = {Theory of the scanning tunneling microscope},
  author = {Tersoff, J. and Hamann, D. R.},
  journal = {Physical Review B},
  volume = {31}, number = {2}, pages = {805--813}, year = {1985},
  doi = {10.1103/PhysRevB.31.805}
}""",
        "simulated STM images were formed in the Tersoff-Hamann approximation",
        doi="10.1103/PhysRevB.31.805",
    ),
    "zur_mcgill": _ref(
        "zur1984",
        "Lattice match: an application to heteroepitaxy",
        """
@article{zur1984,
  title = {Lattice match: An application to heteroepitaxy},
  author = {Zur, A. and McGill, T. C.},
  journal = {Journal of Applied Physics},
  volume = {55}, number = {2}, pages = {378--386}, year = {1984},
  doi = {10.1063/1.333084}
}""",
        "interface lattice matches were found by the Zur-McGill construction",
        doi="10.1063/1.333084",
    ),
    "hammer_norskov": _ref(
        "hammer2000",
        "Theoretical surface science and catalysis",
        """
@incollection{hammer2000,
  title = {Theoretical surface science and catalysis---calculations and concepts},
  author = {Hammer, B. and N{\\o}rskov, J. K.},
  booktitle = {Advances in Catalysis},
  volume = {45}, pages = {71--129}, year = {2000},
  doi = {10.1016/S0360-0564(02)45013-4}
}""",
        "the d-band centre was used as a descriptor",
        doi="10.1016/S0360-0564(02)45013-4",
    ),
    "falk_langer": _ref(
        "falk1998",
        "Dynamics of viscoplastic deformation in amorphous solids",
        """
@article{falk1998,
  title = {Dynamics of viscoplastic deformation in amorphous solids},
  author = {Falk, M. L. and Langer, J. S.},
  journal = {Physical Review E},
  volume = {57}, number = {6}, pages = {7192--7205}, year = {1998},
  doi = {10.1103/PhysRevE.57.7192}
}""",
        "the non-affine displacement D2min was computed after Falk and Langer",
        doi="10.1103/PhysRevE.57.7192",
    ),
    "shimizu": _ref(
        "shimizu2007",
        "Theory of shear banding in metallic glasses and molecular dynamics calculations",
        """
@article{shimizu2007,
  title = {Theory of shear banding in metallic glasses and molecular dynamics calculations},
  author = {Shimizu, Futoshi and Ogata, Shigenobu and Li, Ju},
  journal = {Materials Transactions},
  volume = {48}, number = {11}, pages = {2923--2927}, year = {2007},
  doi = {10.2320/matertrans.MJ200769}
}""",
        "local von Mises shear strains were computed as defined by Shimizu, Ogata and Li",
        doi="10.2320/matertrans.MJ200769",
    ),
    "dickey_paskin": _ref(
        "dickey1969",
        "Computer simulation of the lattice dynamics of solids",
        """
@article{dickey1969,
  title = {Computer simulation of the lattice dynamics of solids},
  author = {Dickey, J. M. and Paskin, A.},
  journal = {Physical Review},
  volume = {188}, number = {3}, pages = {1407--1418}, year = {1969},
  doi = {10.1103/PhysRev.188.1407}
}""",
        "the vibrational density of states was obtained from the velocity autocorrelation",
        doi="10.1103/PhysRev.188.1407",
    ),
    "king_rings": _ref(
        "king1967",
        "Ring configurations in a random network model of vitreous silica",
        """
@article{king1967,
  title = {Ring configurations in a random network model of vitreous silica},
  author = {King, Shirley V.},
  journal = {Nature},
  volume = {213}, pages = {1112--1113}, year = {1967},
  doi = {10.1038/2131112a0}
}""",
        "ring statistics follow the shortest-path criterion",
        doi="10.1038/2131112a0",
    ),
    "dxa": _ref(
        "stukowski2010dxa",
        "Extracting dislocations and non-dislocation crystal defects from atomistic "
        "simulation data",
        """
@article{stukowski2010dxa,
  title = {Extracting dislocations and non-dislocation crystal defects from atomistic
           simulation data},
  author = {Stukowski, Alexander and Albe, Karsten},
  journal = {Modelling and Simulation in Materials Science and Engineering},
  volume = {18}, number = {8}, pages = {085001}, year = {2010},
  doi = {10.1088/0965-0393/18/8/085001}
}""",
        "dislocation lines and their Burgers vectors were found by Burgers circuits on a "
        "Delaunay triangulation of the atoms",
        doi="10.1088/0965-0393/18/8/085001",
    ),
    "lobster": _ref(
        "maintz2016",
        "LOBSTER: A tool to extract chemical bonding from plane-wave based DFT",
        """
@article{maintz2016,
  title = {{LOBSTER}: A tool to extract chemical bonding from plane-wave based {DFT}},
  author = {Maintz, Stefan and Deringer, Volker L. and Tchougr{\'e}eff, Andrei L. and
            Dronskowski, Richard},
  journal = {Journal of Computational Chemistry},
  volume = {37}, number = {11}, pages = {1030--1035}, year = {2016},
  doi = {10.1002/jcc.24300}
}""",
        "chemical bonding was analysed with crystal orbital Hamilton populations from LOBSTER",
        doi="10.1002/jcc.24300",
    ),
    "reuter_scheffler": _ref(
        "reuter2001",
        "Composition, structure, and stability of RuO2(110) as a function of oxygen pressure",
        """
@article{reuter2001,
  title = {Composition, structure, and stability of {RuO2}(110) as a function of oxygen
           pressure},
  author = {Reuter, Karsten and Scheffler, Matthias},
  journal = {Physical Review B},
  volume = {65}, pages = {035406}, year = {2001},
  doi = {10.1103/PhysRevB.65.035406}
}""",
        "surface phase stability was evaluated by ab initio atomistic thermodynamics",
        doi="10.1103/PhysRevB.65.035406",
    ),
    "cowley": _ref(
        "cowley1950",
        "An approximate theory of order in alloys",
        """
@article{cowley1950,
  title = {An approximate theory of order in alloys},
  author = {Cowley, J. M.},
  journal = {Physical Review},
  volume = {77}, number = {5}, pages = {669--675}, year = {1950},
  doi = {10.1103/PhysRev.77.669}
}""",
        "chemical short-range order was measured with Warren--Cowley parameters",
        doi="10.1103/PhysRev.77.669",
    ),
    "errington_debenedetti": _ref(
        "errington2001",
        "Relationship between structural order and the anomalies of liquid water",
        """
@article{errington2001,
  title = {Relationship between structural order and the anomalies of liquid water},
  author = {Errington, Jeffrey R. and Debenedetti, Pablo G.},
  journal = {Nature},
  volume = {409}, pages = {318--321}, year = {2001},
  doi = {10.1038/35053024}
}""",
        "tetrahedral order was measured with the orientational order parameter q",
        doi="10.1038/35053024",
    ),
    "norskov2004": _ref(
        "norskov2004",
        "Origin of the overpotential for oxygen reduction at a fuel-cell cathode",
        """
@article{norskov2004,
  title = {Origin of the overpotential for oxygen reduction at a fuel-cell cathode},
  author = {N{\\o}rskov, J. K. and Rossmeisl, J. and Logadottir, A. and Lindqvist, L. and
            Kitchin, J. R. and Bligaard, T. and J{\'o}nsson, H.},
  journal = {The Journal of Physical Chemistry B},
  volume = {108}, number = {46}, pages = {17886--17892}, year = {2004},
  doi = {10.1021/jp047349j}
}""",
        "electrochemical free energies used the computational hydrogen electrode",
        doi="10.1021/jp047349j",
    ),
    "fukui2005": _ref(
        "fukui2005",
        "Chern numbers in discretized Brillouin zone",
        """
@article{fukui2005,
  title = {Chern numbers in discretized {B}rillouin zone: efficient method of computing
           (spin) {H}all conductances},
  author = {Fukui, Takahiro and Hatsugai, Yasuhiro and Suzuki, Hiroshi},
  journal = {Journal of the Physical Society of Japan},
  volume = {74}, number = {6}, pages = {1674--1677}, year = {2005},
  doi = {10.1143/JPSJ.74.1674}
}""",
        "Chern numbers were computed with the link-variable method on a Wannier "
        "tight-binding model",
        doi="10.1143/JPSJ.74.1674",
    ),
    "ilmlip": _ref(
        "ilmlip",
        "ILMlip machine-learned interatomic potentials",
        """
@misc{ilmlip,
  title = {{ILMlip}: fast and universal machine-learning interatomic potentials},
  author = {H{\\"a}nseroth, Jonas and Dre{\\ss}ler, Christian},
  year = {2026},
  eprint = {2611.33538},
  archivePrefix = {arXiv},
  primaryClass = {cond-mat.mtrl-sci}
}""",
        "Energies and forces were computed with a pretrained ILMlip potential",
    ),
    "alpha_shapes": _ref(
        "edelsbrunner1994",
        "Three-dimensional alpha shapes",
        """
@article{edelsbrunner1994,
  title = {Three-dimensional alpha shapes},
  author = {Edelsbrunner, Herbert and M{\\"u}cke, Ernst P.},
  journal = {ACM Transactions on Graphics},
  volume = {13}, number = {1}, pages = {43--72}, year = {1994},
  doi = {10.1145/174462.156635}
}""",
        "surfaces and voids were constructed as alpha shapes",
        doi="10.1145/174462.156635",
    ),
    "togo_qha": _ref(
        "togo2010",
        "First-principles phonon calculations of thermal expansion",
        """
@article{togo2010,
  title = {First-principles phonon calculations of thermal expansion in {Ti3SiC2},
           {Ti3AlC2}, and {Ti3GeC2}},
  author = {Togo, Atsushi and Chaput, Laurent and Tanaka, Isao and Hug, Gilles},
  journal = {Physical Review B},
  volume = {81}, pages = {174301}, year = {2010},
  doi = {10.1103/PhysRevB.81.174301}
}""",
        "thermal expansion, bulk modulus and heat capacity follow from phonons at several "
        "volumes in the quasi-harmonic approximation",
        doi="10.1103/PhysRevB.81.174301",
    ),
    "frolov2013": _ref(
        "frolov2013",
        "Structural phase transformations in metallic grain boundaries",
        """
@article{frolov2013,
  title = {Structural phase transformations in metallic grain boundaries},
  author = {Frolov, Timofey and Olmsted, David L. and Asta, Mark and Mishin, Yuri},
  journal = {Nature Communications},
  volume = {4}, pages = {1899}, year = {2013},
  doi = {10.1038/ncomms2919}
}""",
        "the lowest-energy structure of a grain boundary is searched over sideways shifts and "
        "the number of atoms in the boundary",
        doi="10.1038/ncomms2919",
    ),
    "rice_wang": _ref(
        "rice1989",
        "Embrittlement of interfaces by solute segregation",
        """
@article{rice1989,
  title = {Embrittlement of interfaces by solute segregation},
  author = {Rice, James R. and Wang, Jian-Sheng},
  journal = {Materials Science and Engineering: A},
  volume = {107}, pages = {23--40}, year = {1989},
  doi = {10.1016/0921-5093(89)90372-9}
}""",
        "the embrittling potency is the difference of the segregation energies at the "
        "boundary and the free surface",
        doi="10.1016/0921-5093(89)90372-9",
    ),
    "white_coghlan": _ref(
        "white1977",
        "The spectrum of binding energies approach to grain boundary segregation",
        """
@article{white1977,
  title = {The spectrum of binding energies approach to grain boundary segregation},
  author = {White, C. L. and Coghlan, W. A.},
  journal = {Metallurgical Transactions A},
  volume = {8}, number = {9}, pages = {1403--1412}, year = {1977},
  doi = {10.1007/BF02642853}
}""",
        "the coverage sums McLean's isotherm over the boundary's sites",
        doi="10.1007/BF02642853",
    ),
    "popescu_zunger": _ref(
        "popescu2012",
        "Extracting E versus k effective band structure from supercell calculations",
        """
@article{popescu2012,
  title = {Extracting {$E$} versus {$\\vec{k}$} effective band structure from supercell
           calculations on alloys and impurities},
  author = {Popescu, Voicu and Zunger, Alex},
  journal = {Physical Review B},
  volume = {85}, number = {8}, pages = {085201}, year = {2012},
  doi = {10.1103/PhysRevB.85.085201}
}""",
        "supercell bands were unfolded with the spectral weights of Popescu and Zunger",
        doi="10.1103/PhysRevB.85.085201",
    ),
    "phonopy": _ref(
        "togo2023",
        "Implementation strategies in phonopy and phono3py",
        """
@article{togo2023,
  title = {Implementation strategies in phonopy and phono3py},
  author = {Togo, Atsushi and Chaput, Laurent and Tadano, Terumasa and Tanaka, Isao},
  journal = {Journal of Physics: Condensed Matter},
  volume = {35}, number = {35}, pages = {353001}, year = {2023},
  doi = {10.1088/1361-648X/acd831}
}""",
        "phonons were computed by the finite-displacement method with phonopy",
        doi="10.1088/1361-648X/acd831",
        version_of="phonopy",
    ),
    "latimer_munro": _ref(
        "latimer2021",
        "Evaluation of thermodynamic equations of state across chemistry and structure",
        """
@article{munro2020,
  title = {Implementation of dynamic and high-throughput band structure
           and k-point path generation},
  author = {Munro, Jason M. and Latimer, Katherine and Horton, Matthew K. and
            Dwaraknath, Shyam and Persson, Kristin A.},
  journal = {npj Computational Materials},
  volume = {6}, pages = {112}, year = {2020},
  doi = {10.1038/s41524-020-00383-7}
}""",
        "k-paths were generated by the Latimer-Munro convention",
        doi="10.1038/s41524-020-00383-7",
    ),
    "idpp": _ref(
        "smidstrup2014",
        "Improved initial guess for minimum energy path calculations",
        """
@article{smidstrup2014,
  title = {Improved initial guess for minimum energy path calculations},
  author = {Smidstrup, S{\\o}ren and Pedersen, Andreas and Hedeg{\\aa}rd, Kurt and
            J{\\o}nsson, Hannes},
  journal = {The Journal of Chemical Physics},
  volume = {140}, number = {21}, pages = {214106}, year = {2014},
  doi = {10.1063/1.4878664}
}""",
        "reaction-path images were interpolated with the image-dependent pair potential",
        doi="10.1063/1.4878664",
    ),
    "ranganathan": _ref(
        "ranganathan1966",
        "On the geometry of coincidence-site lattices",
        """
@article{ranganathan1966,
  title = {On the geometry of coincidence-site lattices},
  author = {Ranganathan, S.},
  journal = {Acta Crystallographica},
  volume = {21}, number = {2}, pages = {197--199}, year = {1966},
  doi = {10.1107/S0365110X66002615}
}""",
        "grain boundaries were built on coincidence-site lattices",
        doi="10.1107/S0365110X66002615",
    ),
}

#: Always cite these.
ALWAYS = ("lumacryst", "ase", "numpy")

#: Which references a pipeline step brings in, by its ``type_name``.
BY_STEP: dict[str, tuple[str, ...]] = {
    "add_adsorbate": ("acat",),
    "cleave_slab": ("pymatgen",),
    "point_defect": ("pymatgen",),
    "standard_cell": ("spglib", "pymatgen"),
    "symmetrize": ("spglib", "pymatgen"),
    "orient": ("pymatgen",),
    "resolve_disorder": ("pymatgen",),
    "merge": ("pymatgen",),
    "density_difference": ("pymatgen",),
    "grain_boundary": ("ranganathan", "pymatgen"),
    "build_interface": ("zur_mcgill", "pymatgen"),
}

#: Which references an analysis or tool brings in, by a short name we pass around.
BY_FEATURE: dict[str, tuple[str, ...]] = {
    "symmetry": ("spglib",),
    "space_group": ("spglib",),
    "wulff": ("wulff", "pymatgen"),
    "nanoparticle": ("wulff", "acat"),
    "eos": ("birch", "murnaghan", "scipy"),
    "thermo": ("debye", "scipy"),
    "elastic": ("pymatgen", "scipy"),
    "bader": ("bader",),
    "coordination": ("crystalnn", "pymatgen"),
    "polyhedra": ("robinson", "baur"),
    "bond_valence": ("brown", "okeeffe", "pymatgen"),
    "alignment": ("lany", "vandewalle"),
    "wavefunction": ("thouless", "pymatgen"),
    "figure": ("matplotlib",),
    "molecule": ("ase",),
    "kpath": ("pymatgen", "spglib"),
    "kpath_latimer_munro": ("latimer_munro", "pymatgen"),
    "bands": ("pymatgen",),
    "dos": ("pymatgen",),
    "vasp_inputs": ("vasp", "paw"),
    "qe_inputs": ("qe2009", "qe2017"),
    "pathtrace": ("mitsuba",),
    "plots": ("matplotlib",),
    "volumetric": ("pymatgen",),
    "cif": ("pymatgen",),
    "partial_occupancy": ("pymatgen",),
    "diffraction": ("pymatgen",),
    "stm": ("tersoff_hamann", "pymatgen"),
    "grain_boundary": ("ranganathan", "pymatgen"),
    "interface": ("zur_mcgill", "pymatgen"),
    "idpp": ("idpp", "ase"),
    "optical": ("pymatgen",),
    "dband": ("hammer_norskov", "pymatgen"),
    "md_run": ("ase",),
    "atomic_strain": ("falk_langer", "shimizu"),
    "phonons": ("phonopy",),
    "boundary_search": ("frolov2013", "ase"),
    "quasi_harmonic": ("phonopy", "togo_qha"),
    "segregation": ("rice_wang", "white_coghlan"),
    "vdos": ("dickey_paskin",),
    "rings": ("king_rings",),
    "surface_mesh": ("alpha_shapes",),
    "dislocation_lines": ("dxa",),
    "cohp": ("lobster", "pymatgen"),
    "surface_phases": ("reuter_scheffler", "ase"),
    "sro": ("cowley",),
    "che": ("norskov2004",),
    "berry": ("fukui2005",),
    "ilmlip": ("ilmlip",),
    "angular_order": ("errington_debenedetti",),
    "genetic": ("ase",),
    "unfolding": ("popescu_zunger",),
}


@dataclass(frozen=True)
class Citations:
    """What a session used, ready to paste into a manuscript."""

    keys: tuple[str, ...] = ()
    versions: dict[str, str] = field(default_factory=dict)

    @property
    def references(self) -> list[Reference]:
        return [REFERENCES[k] for k in self.keys if k in REFERENCES]

    def bibtex(self) -> str:
        entries = [r.with_version(self.versions.get(r.version_of, "")) for r in self.references]
        return "\n\n".join(entries) + "\n"

    def methods(self) -> str:
        """A draft Methods paragraph. The numbers are the author's to check."""
        pairs = [(r.note, r.key) for r in self.references if r.note]
        if not pairs:
            return ""
        head = f"{pairs[0][0]} \\cite{{{pairs[0][1]}}}."
        rest = [f"{n[0].upper()}{n[1:]} \\cite{{{k}}}." for n, k in pairs[1:]]
        body = " ".join([head, *rest])
        return (body + "\n\nPlease check this draft against what you actually did, and "
                "cite the codes that produced the data as well.")  # fmt: skip

    def text(self) -> str:
        return f"{self.methods()}\n\n{self.bibtex()}" if self.keys else ""


def _versions(keys) -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for key in keys:
        name = REFERENCES[key].version_of
        if not name:
            continue
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            continue
    return out


def collect(steps=(), features=(), metadata=None) -> Citations:
    """Work out what to cite from the steps applied, the features used and a structure's
    metadata (a CIF with partial occupancy, say). Order follows :data:`REFERENCES`."""
    keys = set(ALWAYS)
    for step in steps:
        name = getattr(step, "type_name", step)
        keys.update(BY_STEP.get(str(name), ()))
    for feature in features:
        keys.update(BY_FEATURE.get(str(feature), ()))
    meta = metadata or {}
    if meta.get("occupancy"):
        keys.update(BY_FEATURE["partial_occupancy"])
    if str(meta.get("format", "")).lower() == "cif":
        keys.update(BY_FEATURE["cif"])
    ordered = tuple(k for k in REFERENCES if k in keys)
    return Citations(ordered, _versions(ordered))
