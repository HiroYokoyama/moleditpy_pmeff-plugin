"""Shapes of hypervalent and linear main-group centers.

RDKit labels these centers SP3D or SP3D2. One 90 degree target for every ligand
pair made the true VSEPR shape a non-minimum: I3- and XeF2 were bent from 180 to
90 degrees and PF6- left the octahedron. Every shape here must come back from a
perturbed start, with the default options of the plugin.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from pmeff_plugin.forcefield import build_topology, optimize_rdkit_mol

X, Y, Z = np.eye(3)
EQ2, EQ3 = -0.5 * X + math.sqrt(0.75) * Y, -0.5 * X - math.sqrt(0.75) * Y

LINEAR = [Z, -Z]
T_SHAPE = [Z, -Z, X]
SEE_SAW = [Z, -Z, X, EQ2]
SQUARE_PLANAR = [X, -X, Y, -Y]
TRIGONAL_BIPYRAMID = [Z, -Z, X, EQ2, EQ3]
SQUARE_PYRAMID = [X, -X, Y, -Y, Z]
OCTAHEDRON = [X, -X, Y, -Y, Z, -Z]

MOLECULES = {
    "I3-": ("[I-](I)I", LINEAR),
    "ICl2-": ("[I-](Cl)Cl", LINEAR),
    "XeF2": ("[Xe](F)F", LINEAR),
    "ClF3": ("Cl(F)(F)F", T_SHAPE),
    "SF4": ("S(F)(F)(F)F", SEE_SAW),
    "XeF4": ("[Xe](F)(F)(F)F", SQUARE_PLANAR),
    "PF5": ("P(F)(F)(F)(F)F", TRIGONAL_BIPYRAMID),
    "IF5": ("I(F)(F)(F)(F)F", SQUARE_PYRAMID),
    "SF6": ("S(F)(F)(F)(F)(F)F", OCTAHEDRON),
    "PF6-": ("[P-](F)(F)(F)(F)(F)F", OCTAHEDRON),
    "AlF6 3-": ("[Al-3](F)(F)(F)(F)(F)F", OCTAHEDRON),
    "SnCl6 2-": ("[Sn-2](Cl)(Cl)(Cl)(Cl)(Cl)Cl", OCTAHEDRON),
}


def _molecule(smiles, vectors, noise, seed=0):
    """Center atom 0 at the origin with its ligands along *vectors*."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    # RDKit has no valence 3 for Cl, so ClF3 fails a full sanitization.
    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol, Chem.SANITIZE_ALL ^ Chem.SANITIZE_PROPERTIES)
    coords = np.vstack([np.zeros(3), 1.9 * np.array(vectors)])
    coords += np.random.default_rng(seed).normal(scale=noise, size=coords.shape)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for idx, xyz in enumerate(coords):
        conf.SetAtomPosition(idx, Point3D(*map(float, xyz)))
    mol.AddConformer(conf)
    return mol


def _angle(coords, a, center, b):
    u, v = coords[a] - coords[center], coords[b] - coords[center]
    cos_t = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_t))))


def _angles(coords, center, ligands):
    return sorted(
        _angle(coords, a, center, b) for a, b in itertools.combinations(ligands, 2)
    )


def _optimize(mol, electronic_effects=True):
    ok, result = optimize_rdkit_mol(
        mol,
        max_iter=1000,
        electronic_effects=electronic_effects,
        use_morse=True,
        use_hbond=True,
    )
    assert ok and result.converged
    return mol.GetConformer().GetPositions()


@pytest.mark.parametrize("electronic_effects", [True, False])
@pytest.mark.parametrize("noise", [0.01, 0.25])
@pytest.mark.parametrize("name", MOLECULES)
def test_vsepr_shape_is_a_minimum(name, noise, electronic_effects):
    smiles, vectors = MOLECULES[name]
    coords = _optimize(_molecule(smiles, vectors, noise), electronic_effects)
    ideal = np.vstack([np.zeros(3), np.array(vectors)])
    ligands = range(1, len(vectors) + 1)
    assert _angles(coords, 0, ligands) == pytest.approx(
        _angles(ideal, 0, ligands), abs=1.5
    )


def test_bent_triiodide_is_straightened():
    """A structure already bent by an earlier version recovers."""
    coords = _optimize(_molecule("[I-](I)I", [X, Y], 0.0))
    assert _angle(coords, 1, 0, 2) > 178.0


TETRAHEDRON = [
    np.array(v) / math.sqrt(3)
    for v in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1])
]


@pytest.mark.parametrize(
    "smiles, vectors, trans",
    [
        # Aryliodine dichloride: both Cl trans, carbon beside them.
        ("[I](C)(Cl)Cl", TETRAHEDRON[:3], {2, 3}),
        # Both C or both O equatorial.
        ("[Se](C)(C)(Br)Br", TETRAHEDRON, {3, 4}),
        ("[Xe](=O)(=O)(F)F", TETRAHEDRON, {3, 4}),
        # The doubly bonded O starts near the axis and still ends equatorial.
        ("S(=O)(F)(F)(F)F", [Z + 0.6 * X, -Z, X, EQ2, EQ3], None),
        # A five-membered chelate cannot span the axis.
        ("[Se]1(C)(C)OCCO1", TETRAHEDRON, "chelate"),
    ],
)
def test_rough_start_gets_the_right_ligands_trans(smiles, vectors, trans):
    """RDKit embeds these nearly tetrahedral, without any trans pair."""
    if trans == "chelate":
        mol = Chem.MolFromSmiles(smiles)
        assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    else:
        mol = _molecule(smiles, vectors, 0.05)
    coords = _optimize(mol)
    ligands = [a.GetIdx() for a in mol.GetAtomWithIdx(0).GetNeighbors()]
    wide = [
        {a, b}
        for a, b in itertools.combinations(ligands, 2)
        if _angle(coords, a, 0, b) > 170.0
    ]
    assert len(wide) == 1
    symbols = sorted(mol.GetAtomWithIdx(a).GetSymbol() for a in wide[0])
    if trans == "chelate":
        assert symbols == ["C", "O"]
    elif trans is None:
        assert symbols == ["F", "F"]
    else:
        assert wide == [trans]


@pytest.mark.parametrize("seed", [1, 7, 8])
def test_tris_chelate_becomes_octahedral(seed):
    """The two ends of one chelate never take trans sites.

    From seeds 7 and 8 RDKit embeds the tris(catecholato)phosphate so rough that
    picking the widest pair first leaves a chelate, or the wrong ligands, last.
    """
    mol = Chem.AddHs(
        Chem.MolFromSmiles("c1ccc2c(c1)O[P-]13(O2)(Oc2ccccc2O1)Oc1ccccc1O3")
    )
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    p = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "P")
    ligands = [a.GetIdx() for a in mol.GetAtomWithIdx(p).GetNeighbors()]
    coords = _optimize(mol)
    assert _angles(coords, p, ligands) == pytest.approx([90] * 12 + [180] * 3, abs=5)


def test_trans_pairs_of_a_distorted_chelate_start():
    """Widest-first would leave the chelate 1-2 (75 degrees apart) as last pair."""
    half = math.radians(37.5)
    vectors = [
        [math.cos(half), math.sin(half), 0],
        [math.cos(half), -math.sin(half), 0],
        [-0.3, 0.95, 0.1],
        [-0.3, -0.95, -0.1],
        Z,
        -Z,
    ]
    topo = build_topology(
        [12, 8, 8, 8, 8, 8, 8, 6],
        [(0, k) for k in range(1, 7)] + [(1, 7), (2, 7)],
        hybridizations=["SP3D2"] + ["SP3"] * 7,
        coords=np.vstack([np.zeros(3), 2.0 * np.array(vectors), [3.2, 0, 0]]),
    )
    trans = {(a, b) for a, j, b, t in topo.angles if j == 0 and t > 3.0}
    assert trans == {(1, 4), (2, 3), (5, 6)}


def test_clear_starting_isomer_is_kept():
    """A drawn T shape with a carbon on the axis is not rearranged."""
    mol = _molecule("[I](Cl)(C)Cl", T_SHAPE, 0.02)
    coords = _optimize(mol)
    assert _angle(coords, 1, 0, 2) > 175.0  # Cl-I-C stays trans


def _targets(numbers, label, vectors, extra_bonds=()):
    n = len(numbers)
    topo = build_topology(
        numbers,
        [(0, k) for k in range(1, n)] + list(extra_bonds),
        hybridizations=[label] + ["SP3"] * (n - 1),
        coords=np.vstack([np.zeros(3), 1.9 * np.array(vectors)]),
        square_planar_metals=True,
    )
    return {round(math.degrees(t)) for _a, j, _b, t in topo.angles if j == 0}


def test_other_centers_keep_their_targets():
    # Halide and sulfide bridges between metals carry the same labels.
    assert _targets([17, 46, 46], "SP3D", [X, Y]) == {90}
    assert _targets([17, 13, 13], "SP3D", [X, Y]) == {90}
    assert _targets([16, 26, 26, 26], "SP3D", [X, Y, Z]) == {90}
    # A two-coordinate metal and a cage boron are not hypervalent.
    assert _targets([79, 15, 17], "SP3D2", [Z, -Z]) == {90}
    assert _targets([5, 6, 6, 6, 6, 1], "SP3D", TRIGONAL_BIPYRAMID) == {90}
    # Ligands bonded to each other: cluster or side-on pi ligand.
    cluster = _targets([50, 6, 6, 6, 6, 6], "SP3D", TRIGONAL_BIPYRAMID, [(1, 2)])
    assert 90 in cluster and not cluster & {120, 180}


def test_override_still_wins():
    topo = build_topology(
        [53, 53, 53],
        [(0, 1), (0, 2)],
        hybridizations=["SP3D", "SP3", "SP3"],
        coords=np.array([[0, 0, 0], [2.7, 0, 0], [0, 2.7, 0]], dtype=float),
        geometry_overrides={0: "tetrahedral"},
    )
    assert [round(math.degrees(t), 1) for *_abc, t in topo.angles] == [109.5]


def test_targets_without_coordinates():
    """The axial pair is read from coordinates; the linear target needs none."""
    linear = build_topology([54, 9, 9], [(0, 1), (0, 2)], ["SP3D", "SP3", "SP3"])
    assert [t for *_abc, t in linear.angles] == [math.pi]
    five = build_topology(
        [15] + [9] * 5, [(0, k) for k in range(1, 6)], ["SP3D"] + ["SP3"] * 5
    )
    assert [t for *_abc, t in five.angles] == [math.pi / 2] * 10
