"""Tests for the plugin entry point (pmeff_plugin.__init__)."""

from __future__ import annotations

import json
import re
from unittest.mock import MagicMock

import pytest

from rdkit import Chem
from rdkit.Chem import AllChem

import pmeff_plugin as plugin
from tests.conftest import make_context


def _embed(smiles: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


def test_metadata_present():
    assert plugin.PLUGIN_NAME == "PMEFF Plugin"
    # Shape only, not a pinned literal: version bumps must not break tests.
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:a\d+)?", plugin.PLUGIN_VERSION)
    assert "numpy" in plugin.PLUGIN_DEPENDENCIES
    assert "rdkit" in plugin.PLUGIN_DEPENDENCIES


def _analysis_tools(ctx):
    return {c.args[0]: c.args[1] for c in ctx.add_analysis_tool.call_args_list}


def test_initialize_registers_method_and_tools():
    ctx = make_context()
    plugin.initialize(ctx)
    ctx.register_optimization_method.assert_called_once()
    name = ctx.register_optimization_method.call_args[0][0]
    assert name == f"PMEFF (v{plugin.PLUGIN_VERSION})"
    assert set(_analysis_tools(ctx)) == {
        "Optimize with PMEFF",
        "PMEFF Single-Point Energy",
        "PMEFF Minimum Check (Vibrational)",
    }


def _menu_paths(ctx):
    return [c.args[0] for c in ctx.add_menu_action.call_args_list]


def test_settings_toggle_lives_under_settings_menu():
    ctx = make_context()
    plugin.initialize(ctx)
    assert "Settings/PMEFF Setting" in _menu_paths(ctx)


def test_geometry_override_menu_registered():
    ctx = make_context()
    plugin.initialize(ctx)
    assert "3D Edit/PMEFF Metal Geometry Override" in _menu_paths(ctx)


def test_registered_optimizer_callback_runs():
    ctx = make_context()
    plugin.initialize(ctx)
    callback = ctx.register_optimization_method.call_args[0][1]
    mol = _embed("CCO")
    assert callback(mol) is True
    ctx.show_status_message.assert_called()


def test_optimizer_callback_reports_failure_without_conformer():
    ctx = make_context()
    plugin.initialize(ctx)
    callback = ctx.register_optimization_method.call_args[0][1]
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))  # no conformer
    assert callback(mol) is False


def test_energy_tool_reports_energy():
    ctx = make_context()
    ctx.current_molecule = _embed("CCO")
    plugin.initialize(ctx)
    _analysis_tools(ctx)["PMEFF Single-Point Energy"]()
    msg = ctx.show_status_message.call_args[0][0]
    assert "energy" in msg.lower()


def test_energy_tool_handles_no_molecule():
    ctx = make_context()
    ctx.current_molecule = None
    plugin.initialize(ctx)
    _analysis_tools(ctx)["PMEFF Single-Point Energy"]()
    msg = ctx.show_status_message.call_args[0][0]
    assert "no molecule" in msg.lower()


def test_minimum_check_tool_reports_verdict():
    ctx = make_context()
    mol = _embed("CO")
    plugin.initialize(ctx)
    callback = ctx.register_optimization_method.call_args[0][1]
    assert callback(mol) is True
    ctx.current_molecule = mol
    _analysis_tools(ctx)["PMEFF Minimum Check (Vibrational)"]()
    msg = ctx.show_status_message.call_args[0][0]
    assert "minimum" in msg.lower()


def test_minimum_check_tool_handles_no_conformer():
    ctx = make_context()
    ctx.current_molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    plugin.initialize(ctx)
    _analysis_tools(ctx)["PMEFF Minimum Check (Vibrational)"]()
    msg = ctx.show_status_message.call_args[0][0]
    assert "no 3d" in msg.lower()


def test_initialize_registers_save_load_and_reset_handlers():
    ctx = make_context()
    plugin.initialize(ctx)
    # Save + load (to persist and restore per-atom geometry overrides) and a
    # document-reset handler are all registered.
    ctx.register_save_handler.assert_called_once()
    ctx.register_load_handler.assert_called_once()
    ctx.register_document_reset_handler.assert_called_once()


def test_save_handler_is_empty_before_any_optimization():
    plugin._last_opt_settings = None
    plugin._geometry_overrides = {}
    ctx = make_context()
    plugin.initialize(ctx)
    save_cb = ctx.register_save_handler.call_args[0][0]
    assert save_cb() == {"last_opt_settings": None, "geometry_overrides": {}}


def test_geometry_overrides_round_trip_through_project():
    plugin._geometry_overrides = {}
    ctx = make_context()
    plugin.initialize(ctx)
    save_cb = ctx.register_save_handler.call_args[0][0]
    load_cb = ctx.register_load_handler.call_args[0][0]
    reset_cb = ctx.register_document_reset_handler.call_args[0][0]

    plugin._geometry_overrides = {0: "square_planar", 3: "octahedral"}
    # JSON keys are strings on the way out.
    assert save_cb()["geometry_overrides"] == {"0": "square_planar", "3": "octahedral"}

    reset_cb()
    assert plugin._geometry_overrides == {}

    # Loading restores integer-keyed overrides from the saved (string-keyed) form.
    load_cb({"geometry_overrides": {"0": "square_planar", "3": "octahedral"}})
    assert plugin._geometry_overrides == {0: "square_planar", 3: "octahedral"}
    reset_cb()


def test_apply_geometry_overrides_updates_module_state():
    plugin._geometry_overrides = {}
    ctx = make_context()
    plugin._apply_geometry_overrides(ctx, {2: "linear", "5": "tetrahedral"})
    assert plugin._geometry_overrides == {2: "linear", 5: "tetrahedral"}
    ctx.show_status_message.assert_called()
    plugin._apply_geometry_overrides(ctx, {})
    assert plugin._geometry_overrides == {}
    plugin._geometry_overrides = {}


def test_apply_and_optimize_geometry_stores_and_optimizes():
    plugin._geometry_overrides = {}
    ctx = make_context()
    ctx.current_molecule = _embed("CCO")
    plugin._apply_and_optimize_geometry(ctx, {0: "tetrahedral"})
    # Overrides are stored...
    assert plugin._geometry_overrides == {0: "tetrahedral"}
    # ...the molecule is optimized (status reported) and the 3D view refreshed.
    ctx.show_status_message.assert_called()
    ctx.refresh_3d_view.assert_called_once()
    plugin._geometry_overrides = {}


def test_apply_and_optimize_geometry_handles_no_molecule():
    plugin._geometry_overrides = {}
    ctx = make_context()
    ctx.current_molecule = None
    plugin._apply_and_optimize_geometry(ctx, {0: "linear"})
    assert plugin._geometry_overrides == {0: "linear"}
    msg = ctx.show_status_message.call_args[0][0]
    assert "no molecule" in msg.lower()
    plugin._geometry_overrides = {}


def test_save_handler_snapshots_last_optimization_settings():
    plugin._last_opt_settings = None
    ctx = make_context()
    plugin.initialize(ctx)
    optimize = ctx.register_optimization_method.call_args[0][1]
    save_cb = ctx.register_save_handler.call_args[0][0]

    assert optimize(_embed("CCO")) is True
    snap = save_cb()["last_opt_settings"]
    # The saved snapshot is the exact kwargs the run used.
    assert snap == plugin._settings_kwargs()
    assert set(snap) == {
        "electronic_effects",
        "use_morse",
        "use_hbond",
        "use_dispersion",
        "use_polar_contraction",
    }


def test_document_reset_forgets_last_optimization():
    ctx = make_context()
    plugin.initialize(ctx)
    optimize = ctx.register_optimization_method.call_args[0][1]
    save_cb = ctx.register_save_handler.call_args[0][0]
    reset_cb = ctx.register_document_reset_handler.call_args[0][0]

    assert optimize(_embed("CCO")) is True
    assert save_cb()["last_opt_settings"] is not None
    reset_cb()
    assert save_cb()["last_opt_settings"] is None


def test_optimizer_callback_survives_engine_exception(monkeypatch):
    ctx = make_context()
    plugin.initialize(ctx)
    callback = ctx.register_optimization_method.call_args[0][1]

    def boom(*_args, **_kwargs):
        raise RuntimeError("engine exploded")

    monkeypatch.setattr(plugin, "_optimize", plugin._optimize)
    monkeypatch.setattr("pmeff_plugin.forcefield.optimize_rdkit_mol", boom)
    assert callback(_embed("CCO")) is False


def test_result_dialog_shown_only_by_minimum_check(monkeypatch):
    """Result dialogs are shown exclusively by _check_minimum.

    _optimize (when converged) and _show_energy write to the status bar only;
    no popup dialog should appear.  _check_minimum still opens its full
    vibrational table and must carry the DFT scope note and the spectral-
    limitation disclaimer.
    """
    plugin._reset_project_state()
    ctx = make_context()
    mol = _embed("CO")
    ctx.current_molecule = mol
    notes = []

    def display(_context, title, summary, headers, rows, note=""):
        notes.append((title, note))
        return True

    monkeypatch.setattr(plugin, "_display_result", display)

    # Converged optimization must NOT open a result dialog.
    assert plugin._optimize(mol, ctx)
    assert len(notes) == 0, "converged _optimize must not open a result dialog"

    # Single-point energy must NOT open a result dialog.
    plugin._show_energy(ctx)
    assert len(notes) == 0, "_show_energy must not open a result dialog"

    # Stationary-point validation MUST open a result dialog with both notes.
    plugin._check_minimum(ctx)
    assert len(notes) == 1, "_check_minimum must open exactly one result dialog"
    _title, note = notes[0]
    assert "initial structure preparation before DFT" in note
    assert "not quantitatively accurate" in note
    assert "not physical wavenumbers" in note
    assert "IR or Raman spectrum" in note


def test_analysis_optimize_relaxes_unsanitized_molecule():
    """The Analysis entry works on a structure that fails RDKit sanitization."""
    mol = _embed("CC")
    rw = Chem.RWMol(mol)
    extra = rw.AddAtom(Chem.Atom(1))
    rw.AddBond(0, extra, Chem.BondType.SINGLE)  # pentavalent carbon
    bad = rw.GetMol()
    conf = bad.GetConformer()
    conf.SetAtomPosition(extra, (0.3, 0.3, 0.3))  # clash: must move
    with pytest.raises(Chem.rdchem.MolSanitizeException):
        Chem.SanitizeMol(Chem.Mol(bad))
    before = bad.GetConformer().GetPositions().copy()

    ctx = make_context()
    ctx.current_molecule = bad
    plugin.initialize(ctx)
    _analysis_tools(ctx)["Optimize with PMEFF"]()

    after = bad.GetConformer().GetPositions()
    assert abs(after - before).max() > 1e-3
    ctx.refresh_3d_view.assert_called_once()
    ctx.push_undo_checkpoint.assert_called_once()


def test_analysis_optimize_without_molecule():
    ctx = make_context()
    ctx.current_molecule = None
    plugin.initialize(ctx)
    _analysis_tools(ctx)["Optimize with PMEFF"]()
    msg = ctx.show_status_message.call_args[0][0]
    assert "no molecule" in msg.lower()
    ctx.push_undo_checkpoint.assert_not_called()


def _complex(symbols, ids):
    """Atom 0 of *symbols* in the middle of the others, with host atom ids."""
    rw = Chem.RWMol()
    for symbol in symbols:
        rw.AddAtom(Chem.Atom(symbol))
    center = symbols.index("Pt")
    for i in range(len(symbols)):
        if i != center:
            rw.AddBond(center, i, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    for atom, atom_id in zip(mol.GetAtoms(), ids):
        if atom_id is not None:
            atom.SetIntProp("_original_atom_id", atom_id)
    return mol


@pytest.fixture()
def clean_state():
    plugin._reset_project_state()
    yield
    plugin._reset_project_state()


def test_override_follows_its_atom_after_an_edit(clean_state):
    ctx = make_context()
    ctx.current_molecule = _complex(["C", "Pt", "Cl", "Cl", "Cl"], [0, 1, 2, 3, 4])
    plugin._apply_geometry_overrides(ctx, {1: "square_planar"})
    # Converted again after redrawing: the metal is now atom 0.
    ctx.current_molecule = _complex(["Pt", "C", "Cl", "Cl", "Cl"], [1, 5, 2, 3, 4])
    assert plugin._current_overrides(ctx) == {0: "square_planar"}
    assert plugin._save_project_state(ctx)["geometry_overrides"] == {
        "0": "square_planar"
    }


@pytest.mark.parametrize(
    "symbols, ids",
    [
        (["C", "Cl", "Pt", "Cl", "Cl"], [0, 2, 7, 3, 4]),  # the metal was replaced
        (["C", "Pt", "Cl", "Cl"], [0, 1, 2, 3]),  # one ligand fewer
        (["C", "Cl", "Pt", "Cl", "Cl"], [None] * 5),  # no ids, another element
    ],
)
def test_override_is_dropped_with_a_message(clean_state, symbols, ids):
    ctx = make_context()
    ctx.current_molecule = _complex(["C", "Pt", "Cl", "Cl", "Cl"], [0, 1, 2, 3, 4])
    plugin._apply_geometry_overrides(ctx, {1: "square_planar"})
    ctx.current_molecule = _complex(symbols, ids)
    assert plugin._current_overrides(ctx) == {}
    message = ctx.show_status_message.call_args[0][0]
    assert "override removed for Pt 1" in message


def test_optimization_uses_the_moved_override(clean_state, monkeypatch):
    ctx = make_context()
    ctx.current_molecule = _complex(["C", "Pt", "Cl", "Cl", "Cl"], [0, 1, 2, 3, 4])
    plugin._apply_geometry_overrides(ctx, {1: "tetrahedral"})
    seen = []

    def engine(_mol, geometry_overrides=None, **_kwargs):
        seen.append(geometry_overrides)
        return True, None

    monkeypatch.setattr("pmeff_plugin.forcefield.optimize_rdkit_mol", engine)
    mol = _complex(["Pt", "C", "Cl", "Cl", "Cl"], [1, 0, 2, 3, 4])
    ctx.current_molecule = mol
    assert plugin._optimize(mol, ctx) is True
    assert seen == [{0: "tetrahedral"}]


def test_override_atoms_round_trip_through_project(clean_state):
    ctx = make_context()
    ctx.current_molecule = _complex(["C", "Pt", "Cl", "Cl", "Cl"], [0, 1, 2, 3, 4])
    plugin._apply_geometry_overrides(ctx, {1: "square_planar"})
    saved = json.loads(json.dumps(plugin._save_project_state(ctx)))
    plugin._reset_project_state()
    plugin._load_project_state(saved)
    ctx.current_molecule = _complex(["Pt", "C", "Cl", "Cl", "Cl"], [1, 0, 2, 3, 4])
    assert plugin._current_overrides(ctx) == {0: "square_planar"}


def test_project_without_atom_records_keeps_its_overrides(clean_state):
    """Projects of 2.0.2 and earlier hold atom indices only."""
    ctx = make_context()
    plugin._load_project_state({"geometry_overrides": {"1": "square_planar"}})
    ctx.current_molecule = _complex(["C", "Pt", "Cl", "Cl", "Cl"], [0, 1, 2, 3, 4])
    assert plugin._current_overrides(ctx) == {1: "square_planar"}


def test_load_and_reset_update_the_open_override_window(clean_state):
    ctx = make_context()
    plugin.initialize(ctx)
    window = ctx.get_window.return_value
    ctx.register_load_handler.call_args[0][0]({"geometry_overrides": {"2": "linear"}})
    window.set_overrides.assert_called_with({2: "linear"})
    ctx.register_document_reset_handler.call_args[0][0]()
    window.set_overrides.assert_called_with({})
    assert window.load_atoms.call_count == 2


def test_last_optimization_settings_are_read_back(clean_state):
    plugin._load_project_state({"last_opt_settings": {"use_hbond": False}})
    assert plugin._save_project_state()["last_opt_settings"] == {"use_hbond": False}
    plugin._load_project_state({})
    assert plugin._save_project_state()["last_opt_settings"] is None
