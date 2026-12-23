# Changelog

Compiled from the GitHub release notes, pull requests and git history. Dates
are those of the GitHub releases.

Bugs that produced wrong results without a visible error are marked
**Wrong results**, with the versions affected and what to redo.

## 2.1.0 — 2026-12-24

- **Wrong results**, hydrogen was more electronegative than carbon and nitrogen (4.25 on the Allred-Rochow scale; the published value, now used, is 2.20). With Electronic effects on (the default), the hydrogens of N–H and C–H carried a negative charge and N–H···O contacts were pushed apart. They are positive now, and hydrogen bonds come out 0.02–0.03 Å shorter and more alike from different starting positions (formamide dimer N···O 3.14 instead of 3.17 Å, reference 2.87 Å). Affected versions: 2.0.3 and earlier. Repeat optimizations in which hydrogen bonds matter.
- **Wrong results**, bonds between a metal and hydrogen were too short, because the correction for polar bonds was applied to them: Li–H 1.45 instead of 1.65 Å (measured 1.60), Na–H 1.67 instead of 1.87 Å (measured 1.89). Bonds to hydrogen are no longer shortened. Affected versions: 2.0.3 and earlier. Re-optimize metal hydrides.
- O–H, N–H and C–H lengths and the angles at O and N are unchanged. Eight aqua and ammine complexes, each optimized from 48 distorted starting structures, keep their geometry as before.

## 2.0.3 — 2026-12-23

- **Wrong results**, two-coordinate metals were bent when no Linear override was set. Phosphine–Au–Cl and [Ag(NH₃)₂]⁺ ended at 90°, [AuCl₂]⁻, [CuCl₂]⁻ and [Au(CN)₂]⁻ at about 110°. Two-coordinate d-block metals are now linear, except in small rings and with side-on ligands. Affected versions: 2.0.2 and earlier. Re-optimize such complexes before using them as DFT input.
- **Wrong results**, a geometry override stayed on the old atom number when the structure was edited, so it could move to another atom, flatten a carbon and leave the metal without its geometry. The wrong table was also saved in the project. An override now follows its atom, and is removed with a message when the atom is gone or its element or number of neighbors changed. Affected versions: 2.0.2 and earlier. Check structures and projects that were edited after an override was set.
- **Wrong results**, hydrogen bonds that formed during an optimization were ignored, and a second run moved the structure again (by up to 1.9 Å for two molecules placed apart). The contacts are now updated during the run. Single molecules whose contacts are there from the start are unchanged. Affected versions: 2.0.2 and earlier. Repeat optimizations of complexes and flexible molecules in which a hydrogen bond formed.
- An optimization that did not converge says so in the status bar after the host's "Process completed" message.
- Analysis > Optimize with PMEFF asks first when the molecule has no bond orders and hybridization, as after loading an XYZ file without chemistry checks. PMEFF treats all bonds as single there, which makes C≡O and aromatic bonds too long.
- The open override window follows the current document. Clicking an atom in 3D selects its row again after the window was closed and reopened.
- The last-used optimization settings are read back from the project.

## 2.0.2 — 2026-12-23

- **Wrong results**, hypervalent and linear main-group centers were driven away from their real shape because every ligand pair got a 90° target, and the run still reported "converged". I₃⁻, XeF₂ and ICl₂⁻ were bent from 180° to 90°, SF₄ and XeF₄ went towards a tetrahedron and ClF₃ towards a pyramid, and PF₆⁻, SF₆, PF₅ and IF₅ were not kept in their shape. The same applied to aryl-λ³- and λ⁵-iodanes, R₃SbX₂, R₂SeX₂ and similar compounds, and to six-coordinate Al, Ga, In, Sn, Mg and Ca. These centers now get their VSEPR geometry. Affected versions: 2.0.1 and earlier. Re-optimize affected structures, including salts with PF₆⁻ or SbF₆⁻, before using them as DFT input.

## 2.0.1 — 2026-12-04

- A new Analysis > Optimize with PMEFF entry runs a PMEFF optimization on the loaded 3D structure. It works when the host's Optimize 3D button is disabled, such as for a structure that failed RDKit sanitization; the result is redrawn and can be undone.
- Zenodo archiving of releases was made more robust: existing draft metadata is preserved and interrupted archives resume instead of starting over or being lost.

## 2.0.0 — 2026-10-19

- The plugin was migrated to PySide6 for MoleditPy 5, and now declares support for MoleditPy 5.0.0 through 5.x.
- The first-party code was relicensed under LGPL-3.0-or-later.

## 1.5.2 — 2026-10-12

- The unconverged-geometry review dialog left over from earlier versions was removed, along with the dead code behind it.

## 1.5.1 — 2026-10-12

- Result dialogs are no longer shown outside stationary-point validation, where they appeared without a meaningful result to report.

## 1.5.0 — 2026-10-12

- Optimization, single-point energy and imaginary-mode (minimum) checks now run on a worker thread with a progress and cancellation dialog. Cancelling an optimization preserves the original geometry; calculations run on a snapshot and the GUI thread applies only accepted results.
- Result dialogs are compact summaries with a Details… button for the full calculation data and a copy button. An unconverged optimization requires an explicit choice to apply the geometry; keeping the original is the default.
- The maximum number of optimization steps is configurable in PMEFF Settings (default 1,000), and the standalone `pmeff` API exposes progress and cancellation callbacks for optimization and the vibrational Hessian.
- Result dialogs state the intended scope: PMEFF is only for initial structure preparation before DFT, and the imaginary-mode checker's unit-mass mode values are curvature diagnostics, not physical wavenumbers in cm⁻¹ or an IR/Raman spectrum.
- **Wrong results**, the hydrogen-bond angular term attracted donor and acceptor at acute, reverse-facing angles instead of favouring the linear 180° geometry, distorting optimized structures that contain hydrogen bonds. Affected versions: 0.3.0–1.4.1. Re-optimize affected structures with 1.5.0 or later.
- **Wrong results**, an optimization could be reported as converged against stale QEq charges, so the reported minimum did not match the final coordinates. Charges are now refreshed at the final coordinates before convergence is accepted. Affected versions: 1.4.1 and earlier. Treat minima accepted by earlier versions as unverified and re-run the check.

## 1.4.1 — 2026-09-24

- Plugin metadata was aligned with the MoleditPy plugin registry. Releases are now archived to Zenodo automatically when a release tag is pushed. No changes to the force field.

## 1.4.0 — 2026-07-29

- The softened sp bending constant from 1.3.0 was audited against experimental cycloalkyne C–C≡C angles (cyclooctyne, cyclononyne, cyclodecyne and acyclic references) and confirmed unchanged; the analytic gradients were also verified against finite differences across every energy term. No behaviour change.

## 1.3.1 — 2026-07-16

- Fixed a picking offset in the geometry override dialog on Retina/HiDPI displays, where clicks landed shifted from the displayed atom positions on scaled screens.

## 1.3.0 — 2026-07-12

- **Wrong results**, genuinely sp-hybridized linear centres (alkynes, nitriles, cumulenes) were bent with the same stiffness as sp2/sp3 angles, so in a strained ring the triple-bond unit stayed pinned at ~180° and the ring strain was forced into the surrounding framework, giving an unphysically straight C–C≡C. Linear sp centres now use a separate, much softer bending constant; metal trans/axial 180° targets keep the full stiffness. Affected versions: 0.1.0–1.2.0. Re-optimize strained-ring alkynes with 1.3.0 or later.

## 1.2.0 — 2026-07-05

- The per-atom geometry override was extended to five-coordinate centres, and a coordination-geometry benchmark for metal complexes was added.

## 1.1.0 — 2026-07-05

- A per-atom coordination-geometry override dialog was added under the 3D Edit menu: the target geometry of individual atoms (for example a metal centre) can be set and applied with Apply-and-Optimize. Unsaved changes are tinted blue and applied ones green, and closing the dialog discards unapplied changes instead of saving them silently.
- The PMEFF Settings dialog is now correctly parented to the host main window, and the override window opens reliably from the modal settings dialog.

## 1.0.5 — 2026-07-04

- The release package now includes the README and LICENSE files, and corrupted (mojibake) characters in the README were fixed. No changes to the plugin itself.

## 1.0.4 — 2026-07-04

- The last-used optimization settings are persisted to the project, with a reset button to return to the defaults.

## 1.0.3 — 2026-07-04

- **Wrong results**, in the standalone `pmeff` package, `compute_energy` silently ignored the physics switches and evaluated the bare harmonic default even when Morse bonds, hydrogen bonds, dispersion or the polar contraction had been requested, so single-point energies did not match the force field used for optimization. It now accepts and forwards the same options as `compute_energy_components` and `check_minimum`. Affected versions: 1.0.0–1.0.2. Recompute single-point energies from those versions.
- A USAGE.md guide for the standalone package was added, and the GitHub Release now carries the package sdist and wheel.

## 1.0.2 — 2026-07-04

- The plugin author metadata was corrected to the GitHub username so the plugin matches its registry entry. No changes to the plugin itself.

## 1.0.1 — 2026-07-04

- The standalone package's licence classifier was corrected to GPLv3 (it said MIT) and the author name was set. No changes to the plugin itself.

## 1.0.0 — 2026-07-04

- First stable release. The engine is also published on PyPI as the standalone `pmeff` package, kept in sync with the plugin, alongside geometry-accuracy benchmark and edge-case robustness test suites.

## 0.4.0 — 2026-07-04

- VSEPR lone-pair angle compression for sp3 heteroatoms: lone pairs narrow the bond angles at oxygen and nitrogen centres, with the angle opened back up for heavy substituents so ethers are not over-compressed.
- Polar bonds contract according to the electronegativity difference of the two atoms; the contraction can be switched off.

## 0.3.1 — 2026-07-03

- **Wrong results**, the radial gradient of the hydrogen-bond term was missing a cos² factor, so forces from hydrogen bonds pointed with the wrong strength and optimizations involving hydrogen bonds relaxed to wrong geometries. Affected version: 0.3.0. Re-optimize affected structures with 0.3.1 or later.

## 0.3.0 — 2026-07-03

- Morse bond potentials, a hydrogen-bond term, dispersion and octahedral metal geometries were added to the energy model, together with a settings dialog for the plugin.

## 0.2.0 — 2026-07-03

- Vibrational analysis and a minimum-check tool were added, the optimizer gained an L-BFGS finisher, and the cutoff pair search now uses cell lists.
- The electronic-effects toggle moved under Setting > PMEFF Setting, and the registered optimization method was renamed from "PMEFF (Universal)" to "PMEFF".
- **Wrong results**, square-planar d8 metal complexes stalled in their starting tetrahedral geometry: all six L–M–L angles were assigned 90° targets, and the symmetric gradient could never decide which two should open to 180°. Trans and cis targets are now assigned from the initial coordinates. Affected version: 0.1.0. Re-optimize square-planar complexes with 0.2.0 or later.
- **Wrong results**, QEq charges were solved once at the starting geometry and held fixed during optimization, and bare electronegativity equalization over-polarized electropositive centres enough to deform the bonded skeleton. Charges are now re-solved as the geometry relaxes and hardness is scaled to damp the polarization. Affected version: 0.1.0.
- **Wrong results**, the Coulomb energy used a different Ohno kernel (mean covalent radius) from the one used to solve the QEq charges (hardness-derived), making charges and energies internally inconsistent. Both now use the hardness-derived kernel, and sp2/sp electronegativities are scaled for their higher s-character (Bent's rule). Affected version: 0.1.0.

## 0.1.0 — 2026-07-03

- First release: the PMEFF force-field engine and MoleditPy plugin. The five-term energy model (bonds, angles, torsions, out-of-plane bends and non-bonded terms) derives bond stiffness, torsion barriers and Lennard-Jones depths from bond orders and atomic size, with π-scaled torsions, 1-4 scaling, a smoothly switched van der Waals cutoff, Verlet neighbour lists and a FIRE 2.0 optimizer with energy decomposition.
- Optional electronic effects, on by default and toggleable in settings: QEq charge equilibration and square-planar targets for d8 metal centres.
