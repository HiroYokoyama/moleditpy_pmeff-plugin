"""PMEFF — Python Molecular Editor Force Field.

A MoleditPy plugin providing PMEFF, a self-contained universal force field
that covers the entire periodic table (Z = 1..118). PMEFF is a pre-DFT
geometry-cleanup force field: its purpose is *initial structure preparation*
— removing clashes, fixing bond lengths and angles, placing metal centers in
the correct coordination geometry — not high-accuracy thermochemistry. It
registers:

* an **Optimize 3D** method ("PMEFF") that relaxes the current 3D
  geometry with a dependency-free FIRE + L-BFGS optimizer,
* an **Analysis** tool ("Optimize with PMEFF") that runs the same
  optimization even when the host's Optimize 3D button is disabled (e.g. a
  loaded structure that failed RDKit sanitization),
* an **Analysis** tool ("PMEFF Single-Point Energy") that reports the current
  force-field energy (with per-term decomposition) without modifying the
  molecule,
* an **Analysis** tool ("PMEFF Minimum Check (Vibrational)") that verifies
  the current geometry is a true minimum, and
* a **Settings/PMEFF Setting** menu entry that opens a settings dialog.

See ``forcefield.py`` for the physics; this module only wires it into the host
via the stable ``PluginContext`` API.
"""

import json
import logging
import os
import tempfile
from pathlib import Path

PLUGIN_NAME = "PMEFF Plugin"
PLUGIN_VERSION = "2.0.3"
# Must equal the GitHub username (the moleditpy registry enforces this).
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "PMEFF (Python Molecular Editor Force Field) — a self-contained universal "
    "force field covering the entire periodic table (Z=1..118). Adds a "
    "geometry optimizer, a single-point energy tool with per-term "
    "decomposition, and a vibrational minimum check. For initial DFT structure "
    "preparation; geometries, energies and modes are approximate, not quantitatively accurate."
)
PLUGIN_CATEGORY = "Optimization"
PLUGIN_TAGS = ["Optimization"]
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"
PLUGIN_DEPENDENCIES = ["numpy", "rdkit"]

_OPT_METHOD_NAME = f"PMEFF (v{PLUGIN_VERSION})"
_MAX_ITER = 1000
_SCOPE_NOTE = (
    "PMEFF is only for initial structure preparation before DFT. Its geometries, "
    "energies and modes are approximate, not quantitatively accurate substitutes for DFT results. "
)

# Plugin options live in a JSON file next to the plugin package, so they
# travel with the installed plugin and need no host settings API.
_SETTINGS_FILE = Path(__file__).resolve().parent / "settings.json"
_DEFAULT_SETTINGS = {
    "max_iterations": _MAX_ITER,
    # QEq charges + shielded Coulomb + square-planar/octahedral metal targets.
    "electronic_effects": True,
    # Morse bond potential replaces harmonic; no overhead, on by default.
    "morse_bonds": True,
    # D-H...A geometry-dependent attraction (N/O/F/S donors and acceptors).
    "hbond": True,
    # BJ-damped C6/r^6 dispersion on top of LJ. Off by default (can be slow
    # for large molecules with many non-bonded pairs).
    "dispersion": False,
    # Electronegativity-difference shortening of polar bond rest lengths
    # (fixes over-long Si-O, P-O, metal-oxide and C-F bonds; organic bonds
    # are left untouched). On by default.
    "polar_contraction": True,
}

logger = logging.getLogger(__name__)

# The physics options used the last time PMEFF actually optimized the current
# document, or None if it never has. Saved into (and restored from) the project
# file, and cleared on File > New, so a project remembers what it was last
# optimized with. This is a per-document record only; it does not override the
# global settings.json read by _settings_kwargs().
_last_opt_settings = None

# Per-atom coordination-geometry overrides for the current document, mapping
# ``atom_index -> geometry name`` (see forcefield._VALID_GEOMETRIES). Set via
# the Metal Geometry Override table, applied by every PMEFF optimize / energy /
# minimum-check call, persisted into the project file and restored on load,
# and cleared on File > New. Empty means "no overrides" — default behavior.
_geometry_overrides: dict = {}

# What each overridden atom was when the override was set, mapping
# ``atom_index -> (original_atom_id or None, element, degree)``. Atom indices
# shift when the structure is edited; this finds the atom again.
_override_atoms: dict = {}

_OVERRIDE_WINDOW = "pmeff_geometry_override"


def _atom_mark(atom) -> tuple:
    """Return (host atom id or None, element, degree) of an RDKit atom."""
    atom_id = (
        atom.GetIntProp("_original_atom_id")
        if atom.HasProp("_original_atom_id")
        else None
    )
    return atom_id, atom.GetSymbol(), atom.GetDegree()


def _match_overrides(mol) -> str:
    """Move the overrides to the present indices of their atoms.

    An override whose atom is gone or has another element or number of
    neighbors is dropped. Returns a message about dropped ones, or "".
    """
    global _geometry_overrides, _override_atoms
    from rdkit import Chem

    if not _geometry_overrides or not isinstance(mol, Chem.Mol):  # pylint: disable=no-member
        return ""
    marks = [_atom_mark(atom) for atom in mol.GetAtoms()]
    index_of = {mark[0]: i for i, mark in enumerate(marks) if mark[0] is not None}
    overrides, atoms, dropped = {}, {}, []
    for idx, name in _geometry_overrides.items():
        old = _override_atoms.get(idx)
        new_idx = idx
        if old is not None and old[0] is not None and index_of:
            new_idx = index_of.get(old[0], -1)
        found = marks[new_idx] if 0 <= new_idx < len(marks) else None
        if found is None or (old is not None and found[1:] != old[1:]):
            dropped.append(f"{old[1] if old else 'atom'} {idx}")
            continue
        overrides[new_idx], atoms[new_idx] = name, found
    _geometry_overrides, _override_atoms = overrides, atoms
    if not dropped:
        return ""
    return (
        f"Geometry override removed for {', '.join(dropped)}: "
        "the atom or its neighbors changed."
    )


def _current_overrides(context) -> dict:
    """Return the overrides for the host's current molecule, reporting dropped ones."""
    message = _match_overrides(getattr(context, "current_molecule", None))
    if message:
        _status(context, f"PMEFF: {message}", 8000)
    return dict(_geometry_overrides)


def _refresh_override_window(context) -> None:
    """Show the current overrides in the geometry window if it exists."""
    get_window = getattr(context, "get_window", None)
    window = get_window(_OVERRIDE_WINDOW) if callable(get_window) else None
    if window is not None:
        window.set_overrides(dict(_geometry_overrides))
        window.load_atoms()


def load_settings() -> dict:
    """Read settings.json, falling back to defaults on any problem."""
    settings = dict(_DEFAULT_SETTINGS)
    try:
        with open(_SETTINGS_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            settings.update(data)
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        logger.warning("PMEFF: could not read %s; using defaults.", _SETTINGS_FILE)
    return settings


def save_settings(settings: dict) -> None:
    """Write settings.json atomically (temp file + replace)."""
    try:
        fd, tmp = tempfile.mkstemp(dir=str(_SETTINGS_FILE.parent), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(settings, fh, indent=2)
        os.replace(tmp, _SETTINGS_FILE)
    except OSError:
        logger.exception("PMEFF: failed to write %s", _SETTINGS_FILE)


def electronic_effects_enabled() -> bool:
    """Whether the optional electronic-effects terms are switched on."""
    return bool(load_settings().get("electronic_effects", False))


def _settings_kwargs() -> dict:
    """Return forcefield keyword arguments derived from the current settings."""
    s = load_settings()
    return {
        "electronic_effects": bool(s.get("electronic_effects", True)),
        "use_morse": bool(s.get("morse_bonds", True)),
        "use_hbond": bool(s.get("hbond", True)),
        "use_dispersion": bool(s.get("dispersion", False)),
        "use_polar_contraction": bool(s.get("polar_contraction", True)),
    }


def _iteration_budget() -> int:
    """Bound the persisted iteration setting; malformed settings use the default."""
    try:
        return max(
            1, min(100000, int(load_settings().get("max_iterations", _MAX_ITER)))
        )
    except (TypeError, ValueError, OverflowError):
        logger.warning("PMEFF: invalid maximum iterations; using %d.", _MAX_ITER)
        return _MAX_ITER


def initialize(context):
    """Register PMEFF's optimization method, energy tool and settings."""
    context.register_optimization_method(
        _OPT_METHOD_NAME, lambda mol: _optimize(mol, context)
    )
    # The host disables its Optimize 3D button for structures that failed
    # sanitization; this entry optimizes the loaded 3D geometry regardless.
    context.add_analysis_tool("Optimize with PMEFF", lambda: _optimize_current(context))
    context.add_analysis_tool(
        "PMEFF Single-Point Energy", lambda: _show_energy(context)
    )
    context.add_analysis_tool(
        "PMEFF Minimum Check (Vibrational)", lambda: _check_minimum(context)
    )
    context.add_menu_action(
        "Settings/PMEFF Setting",
        lambda: _open_settings_dialog(context),
        text="PMEFF Settings…",
    )
    # One menu entry under 3D Edit; also reachable from a button in PMEFF
    # Settings. Both open the same modeless override table.
    context.add_menu_action(
        "3D Edit/PMEFF Metal Geometry Override",
        lambda: _open_geometry_override_window(context),
        text="PMEFF Metal Geometry Override…",
    )
    # Persist the last-used optimization options and the per-atom geometry
    # overrides with the project; restore the overrides on load; forget both on
    # File > New.
    context.register_save_handler(lambda: _save_project_state(context))
    context.register_load_handler(lambda data: _load_project_state(data, context))
    context.register_document_reset_handler(lambda: _reset_project_state(context))


def _save_project_state(context=None) -> dict:
    """Return the PMEFF state to persist in the project (``.pmeprj``) file.

    ``last_opt_settings`` is the physics options of the last optimization (None
    when PMEFF has not optimized this document yet); ``geometry_overrides`` is
    the per-atom coordination-geometry override table (keyed by atom index as a
    string, since JSON object keys are strings). ``geometry_override_atoms``
    records which atoms they belong to; 2.0.2 and earlier ignore it.
    """
    _current_overrides(context)
    state = {
        "last_opt_settings": _last_opt_settings,
        "geometry_overrides": {
            str(idx): name for idx, name in _geometry_overrides.items()
        },
    }
    if _override_atoms:
        state["geometry_override_atoms"] = {
            str(idx): list(mark) for idx, mark in _override_atoms.items()
        }
    return state


def _load_project_state(data: object, context=None) -> None:
    """Restore the geometry overrides and last-used options of the project."""
    global _geometry_overrides, _override_atoms, _last_opt_settings
    restored: dict = {}
    atoms: dict = {}
    _last_opt_settings = None
    if isinstance(data, dict):
        settings = data.get("last_opt_settings")
        if isinstance(settings, dict):
            _last_opt_settings = dict(settings)
        raw = data.get("geometry_overrides")
        if isinstance(raw, dict):
            for key, name in raw.items():
                try:
                    restored[int(key)] = str(name)
                except (TypeError, ValueError):
                    continue
        raw = data.get("geometry_override_atoms")
        if isinstance(raw, dict):
            for key, mark in raw.items():
                try:
                    atom_id, element, degree = mark
                    atoms[int(key)] = (
                        None if atom_id is None else int(atom_id),
                        str(element),
                        int(degree),
                    )
                except (TypeError, ValueError):
                    logger.warning("PMEFF: ignoring a malformed override atom record.")
    _geometry_overrides = restored
    _override_atoms = atoms
    _refresh_override_window(context)


def _reset_project_state(context=None) -> None:
    """Forget the last-optimization snapshot and geometry overrides on File > New."""
    global _last_opt_settings, _geometry_overrides, _override_atoms
    _last_opt_settings = None
    _geometry_overrides = {}
    _override_atoms = {}
    _refresh_override_window(context)


def _store_geometry_overrides(overrides: dict, mol=None) -> int:
    """Replace the document's geometry overrides; return how many are set."""
    global _geometry_overrides, _override_atoms
    cleaned: dict = {}
    for idx, name in (overrides or {}).items():
        try:
            cleaned[int(idx)] = str(name)
        except (TypeError, ValueError):
            continue
    _geometry_overrides = cleaned
    _override_atoms = {}
    _match_overrides(mol)  # records what each overridden atom is
    return len(_geometry_overrides)


def _apply_geometry_overrides(context, overrides: dict) -> None:
    """Store the geometry-override table (Apply — does not re-optimize)."""
    n = _store_geometry_overrides(
        overrides, getattr(context, "current_molecule", None)
    )
    if n:
        _status(
            context,
            f"PMEFF: {n} atom geometry override(s) set — run "
            "Optimize 3D (PMEFF) to apply them.",
            6000,
        )
    else:
        _status(context, "PMEFF: geometry overrides cleared.", 4000)


def _apply_and_optimize_geometry(context, overrides: dict) -> None:
    """Store the overrides and immediately re-optimize the current molecule."""
    _store_geometry_overrides(overrides, getattr(context, "current_molecule", None))
    _optimize_current(context)


def _optimize_current(context) -> bool:
    """Optimize the host's current molecule in place, outside Optimize 3D.

    Mirrors the host's post-optimization steps: redraw the 3D view and record
    an undo checkpoint so the relaxation can be undone.
    """
    mol = getattr(context, "current_molecule", None)
    if mol is None:
        _status(context, "PMEFF: no molecule loaded to optimize.", 3000)
        return False
    if not _confirm_without_chemistry(mol, context):
        return False
    if not _optimize(mol, context):
        return False
    for name in ("refresh_3d_view", "push_undo_checkpoint"):
        hook = getattr(context, name, None)
        if callable(hook):
            hook()
    return True


def _confirm_without_chemistry(mol, context) -> bool:
    """Ask before optimizing a molecule without bond orders and hybridization.

    The host loads an XYZ file whose chemistry RDKit cannot read with single
    bonds only. Bond lengths and angles then get wrong targets.
    """
    from rdkit import Chem

    if (
        not isinstance(mol, Chem.Mol)  # pylint: disable=no-member
        or mol.GetNumAtoms() < 2
        or any(
            atom.GetHybridization() != Chem.HybridizationType.UNSPECIFIED
            for atom in mol.GetAtoms()
        )
    ):
        return True
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox, QWidget
    except ImportError:
        return True
    if QApplication.instance() is None:
        return True
    parent = _host_window(context)
    answer = QMessageBox.question(
        parent if isinstance(parent, QWidget) else None,
        "PMEFF Optimization",
        "This structure has no bond orders or hybridization, as after loading "
        "an XYZ file without chemistry checks. PMEFF treats every bond as a "
        "single bond, so C=O, C≡O and aromatic bonds become too long and "
        "angles can be wrong.\n\nOptimize anyway?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    if answer == QMessageBox.StandardButton.Yes:
        return True
    _status(context, "PMEFF: optimization cancelled.", 3000)
    return False


def _open_geometry_override_window(context) -> None:
    """Open (or re-show) the modeless Metal Geometry Override table."""
    from .geometry_override_dialog import open_override_window

    open_override_window(
        context,
        _current_overrides(context),
        lambda ov: _apply_geometry_overrides(context, ov),
        lambda ov: _apply_and_optimize_geometry(context, ov),
        lambda: _current_overrides(context),
    )


def _host_window(context):
    """Return the host main window, tolerating either PluginContext API.

    The stable ``PluginContext`` exposes ``get_main_window()`` (there is no
    ``main_window`` attribute); ``getattr`` fallback keeps a minimal mock happy.
    """
    getter = getattr(context, "get_main_window", None)
    if callable(getter):
        return getter()
    return getattr(context, "main_window", None)


def _open_settings_dialog(context) -> None:
    """Open the PMEFF settings dialog and save any changes."""
    from .settings_dialog import open_settings_dialog

    parent = _host_window(context)
    current = load_settings()
    updated = open_settings_dialog(
        parent,
        current,
        defaults=_DEFAULT_SETTINGS,
        on_open_geometry=lambda: _open_geometry_override_window(context),
    )
    if updated is None:
        return  # cancelled or headless
    # Merge: preserve unknown keys the dialog doesn't know about.
    current.update(updated)
    save_settings(current)
    _status(context, "PMEFF settings saved.", 3000)


def _optimize(mol, context) -> bool:
    """Relax *mol* in place with PMEFF. Returns True on success."""
    from .forcefield import OptimizationCancelled, optimize_rdkit_mol

    kwargs = _settings_kwargs()
    dropped = _match_overrides(mol)
    overrides = dict(_geometry_overrides) or None
    max_iter = _iteration_budget()
    try:
        working, output = _calculate(
            context,
            "PMEFF Optimization",
            mol,
            lambda copy, report, cancel: optimize_rdkit_mol(
                copy,
                max_iter=max_iter,
                geometry_overrides=overrides,
                progress_callback=report,
                cancel_callback=cancel,
                **kwargs,
            ),
        )
        success, result = output
    except OptimizationCancelled:
        _status(context, "PMEFF: cancelled; original geometry preserved.", 5000)
        return False
    except Exception as exc:  # pragma: no cover - defensive GUI guard
        logger.exception("PMEFF optimization failed")
        _status(context, f"PMEFF optimization failed: {exc}", 5000)
        return False

    if not success:
        _status(context, "PMEFF: no 3D geometry to optimize.", 4000)
        return False

    # Unconverged: geometry is applied regardless; status bar reports the outcome.

    # Only the GUI thread writes the host's molecule, after worker completion.
    from rdkit import Chem

    current = getattr(context, "current_molecule", None)
    if isinstance(current, Chem.Mol) and current is not mol:  # pylint: disable=no-member
        _status(
            context,
            "PMEFF: molecule changed during calculation; result discarded.",
            5000,
        )
        return False
    if mol is not None and working.GetNumConformers():
        target = mol.GetConformer()
        source = working.GetConformer()
        for i in range(mol.GetNumAtoms()):
            target.SetAtomPosition(i, source.GetAtomPosition(i))

    # Record the options this successful run used, for project persistence.
    global _last_opt_settings
    _last_opt_settings = kwargs

    if result is not None:
        state = (
            "converged" if result.converged else "NOT converged, stopped (max iterations)"
        )
        message = (
            f"PMEFF {state} in {result.steps} steps "
            f"(E = {result.energy:.2f}, |F|max = {result.max_force:.4f})."
        )
        if dropped:
            message += f" {dropped}"
        _status(context, message, 5000)
        if dropped or not result.converged:
            _status_after_host(context, message, 15000)
    else:
        _status(context, "PMEFF: nothing to optimize (single atom).", 3000)
    return True


def _show_energy(context) -> None:
    """Report the PMEFF single-point energy of the current molecule."""
    from .forcefield import OptimizationCancelled, compute_energy_components

    mol = context.current_molecule
    if mol is None:
        _status(context, "PMEFF: no molecule loaded.", 3000)
        return

    try:
        kwargs = _settings_kwargs()
        dropped = _match_overrides(mol)
        overrides = dict(_geometry_overrides) or None
        _working, comp = _calculate(
            context,
            "PMEFF Single-Point Energy",
            mol,
            lambda copy, _report, _cancel: compute_energy_components(
                copy, geometry_overrides=overrides, **kwargs
            ),
        )
    except OptimizationCancelled:
        _status(context, "PMEFF energy calculation cancelled.", 5000)
        return
    except Exception as exc:  # pragma: no cover - defensive GUI guard
        logger.exception("PMEFF energy evaluation failed")
        _status(context, f"PMEFF energy failed: {exc}", 5000)
        return

    if comp is None:
        _status(context, "PMEFF: molecule has no 3D coordinates.", 4000)
        return

    base = (
        f"bond {comp['bond']:.2f}, angle {comp['angle']:.2f}, "
        f"torsion {comp['torsion']:.2f}, oop {comp['oop']:.2f}, "
        f"vdW {comp['vdw']:.2f}, elec {comp['elec']:.2f}"
    )
    extras = "".join(
        f", {k} {comp[k]:.2f}"
        for k in ("hbond", "disp")
        if abs(comp.get(k, 0.0)) > 1e-6
    )
    _status(
        context,
        f"PMEFF single-point energy: {comp['total']:.4f} ({base}{extras})"
        + (f" {dropped}" if dropped else ""),
        8000,
    )


def _check_minimum(context) -> None:
    """Report whether the current geometry is a true PMEFF minimum."""
    from .forcefield import OptimizationCancelled, check_minimum

    mol = context.current_molecule
    if mol is None:
        _status(context, "PMEFF: no molecule loaded.", 3000)
        return

    try:
        kwargs = _settings_kwargs()
        dropped = _match_overrides(mol)
        overrides = dict(_geometry_overrides) or None
        _working, result = _calculate(
            context,
            "PMEFF Minimum Check (Vibrational)",
            mol,
            lambda copy, report, cancel: check_minimum(
                copy,
                geometry_overrides=overrides,
                progress_callback=report,
                cancel_callback=cancel,
                **kwargs,
            ),
        )
    except OptimizationCancelled:
        _status(context, "PMEFF vibrational check cancelled.", 5000)
        return
    except Exception as exc:  # pragma: no cover - defensive GUI guard
        logger.exception("PMEFF vibrational analysis failed")
        _status(context, f"PMEFF vibrational analysis failed: {exc}", 5000)
        return

    if result is None:
        _status(context, "PMEFF: molecule has no 3D coordinates.", 4000)
        return

    stationary = result["max_force"] < 1e-3
    if result["is_minimum"] and stationary:
        _status(
            context,
            "PMEFF vibrational check: true minimum "
            f"({result['num_zero']} near-zero modes, 0 imaginary).",
            8000,
        )
    elif not result["is_minimum"]:
        lowest = float(result["frequencies"][0])
        _status(
            context,
            f"PMEFF vibrational check: NOT a minimum — "
            f"{result['num_imaginary']} imaginary mode(s), lowest "
            f"{lowest:.3f}. Re-optimize from a perturbed geometry.",
            8000,
        )
    else:
        _status(
            context,
            "PMEFF minimum check: no imaginary modes, but geometry is not stationary.",
            8000,
        )

    if dropped:
        _status(context, f"PMEFF: {dropped}", 8000)
    verdict = (
        "Imaginary modes detected: geometry is not a minimum."
        if result["num_imaginary"]
        else "No imaginary modes; stationary within the optimizer force tolerance."
        if stationary
        else "No imaginary modes, but residual forces are too large to confirm a minimum."
    )
    tol = result["zero_tol"]
    rows = []
    for i, (frequency, eigenvalue) in enumerate(
        zip(result["frequencies"], result["eigenvalues"]), 1
    ):
        kind = (
            "Imaginary"
            if eigenvalue < -tol
            else "Near-zero"
            if abs(eigenvalue) <= tol
            else "Real"
        )
        rows.append([str(i), f"{frequency:.6f}", f"{eigenvalue:.6f}", kind])
    _display_result(
        context,
        "PMEFF Minimum Check (Vibrational)",
        f"{verdict}\nImaginary: {result['num_imaginary']}   Near-zero: {result['num_zero']}\n"
        f"Maximum force: {result['max_force']:.6f}",
        ["Mode", "Signed sqrt(λ)", "Eigenvalue λ", "Classification"],
        rows,
        _SCOPE_NOTE
        + f"Unit-mass modes in internal units, not cm⁻¹. Classification uses |λ| ≤ {tol:g}. "
        "These values are not physical wavenumbers and do not form an accurate IR or Raman spectrum. "
        "Near-zero modes include translations, rotations and possibly soft internal modes. "
        "A zero-force saddle can require a perturbed starting geometry before re-optimization.",
    )


def _calculate(context, title, mol, operation):
    """Snapshot molecular data; worker operations never access the live host."""
    from rdkit import Chem

    working = Chem.Mol(mol) if mol is not None else None  # pylint: disable=no-member

    def job(report, cancel):
        return operation(working, report, cancel)

    try:
        from .calculation_dialog import run_job
    except ImportError:  # standalone/headless installations need no Qt
        output = job(lambda *_args: None, lambda: False)
    else:
        output = run_job(title, job, _host_window(context))
    return working, output


def _display_result(context, title, summary, headers, rows, note=""):
    """Keep headless use working while showing persistent GUI result tables."""
    try:
        from .result_dialog import show_result
    except ImportError:
        return True
    return show_result(title, summary, headers, rows, note, _host_window(context))


def _status(context, message: str, timeout: int = 3000) -> None:
    """Show a status-bar message, tolerating a minimal/mock context."""
    show = getattr(context, "show_status_message", None)
    if callable(show):
        show(message, timeout)
    else:  # pragma: no cover - only hit with a bare context
        logger.info(message)


def _status_after_host(context, message: str, timeout: int) -> None:
    """Show *message* again once the host has written its own completion message."""
    try:
        from PySide6.QtCore import QCoreApplication, QTimer
    except ImportError:
        return
    if QCoreApplication.instance() is not None:
        QTimer.singleShot(0, lambda: _status(context, message, timeout))
