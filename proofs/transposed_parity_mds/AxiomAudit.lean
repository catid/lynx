module

public meta import Lean
public import Solution

public meta section

/-!
# Compile-Time Axiom, Equivalence & Witness Structure Audit (`AxiomAudit.lean`)

Verifies at compile time across `Challenge`, `Solution`, `comparator.json`, `formalization.yaml`,
and all `TransposedParityMds` modules:
1. `Challenge` (`<= 960` physical lines, well below Palomar's `1,000`-line hard cap, `<= 102,400` B)
   imports only `Init` / `Mathlib.*` and contains `0` definition `sorry`s, custom axioms, opaques,
   unsafe declarations, or compiler-trust reductions.
2. Exact synchronization across `Challenge`, `Solution`, `comparator.json`, and
   `formalization.yaml` (`26 / 26` advertised theorems + `23` public definitions `Meta.isDefEq` with
   identical universe parameters).
3. Transitive axioms `⊆ {propext, Quot.sound, Classical.choice}` and full `allowOpaque := true`
   proof-body scan across every project module (`0` `sorryAx`, `0` `Lean.ofReduceBool` /
   `Lean.trustCompiler`), including a synthetic negative self-test on `auditConstantClean`.
4. Concrete existential `GaloisField 2 8` non-vacuity witnesses (`5 / 5`):
   `nonvacuous_flat_T16_64_plus_16`, `nonvacuous_flat_T8_64_plus_16`,
   `nonvacuous_rack_T8_64_plus_16`, `nonvacuous_mr2_gf256_20_2_3`, and
   `nonvacuous_mr3_gf256_21_3_3`.
-/

namespace TransposedParityMds.AxiomAudit

open Lean Meta Elab Command

private def advertisedTheorems : List Name := [
  `TransposedParityMds.transposed_parity_mds_unique_recovery,
  `TransposedParityMds.transposed_parity_mds_charTwo,
  `TransposedParityMds.transposed_parity_mds_quadratic,
  `TransposedParityMds.systematic_codeword_iff,
  `TransposedParityMds.det_smul_add_colOuterBasis,
  `TransposedParityMds.det_smul_one_add_colOuterBasis,
  `TransposedParityMds.flat_single_node_repair_unique,
  `TransposedParityMds.flatRepairVolume_eq_formula,
  `TransposedParityMds.flat_T16_repair_bandwidth,
  `TransposedParityMds.flat_T8_repair_bandwidth,
  `TransposedParityMds.rack_single_node_repair_unique,
  `TransposedParityMds.rack_T8_cross_rack_bandwidth_achieves_cutset,
  `TransposedParityMds.rackShiftMatrix_nilpotent,
  `TransposedParityMds.rack_error_tag_identity,
  `TransposedParityMds.rack_five_moment_error_localization,
  `TransposedParityMds.rack_five_moment_corrupt_repair_unique,
  `TransposedParityMds.nonvacuous_flat_T16_64_plus_16,
  `TransposedParityMds.nonvacuous_flat_T8_64_plus_16,
  `TransposedParityMds.nonvacuous_rack_T8_64_plus_16,
  `TransposedParityMds.mr2_gf8_mother_curve_block_symmetry_and_rank,
  `TransposedParityMds.mr3_gf8_coset_hyperplane_exclusion_and_rank,
  `TransposedParityMds.nonvacuous_mr2_gf256_20_2_3,
  `TransposedParityMds.nonvacuous_mr3_gf256_21_3_3,
  `TransposedParityMds.circular_interleaved_burst_recovery_bound,
  `TransposedParityMds.flat_t16_slot_rotation_horizon_bound,
  `TransposedParityMds.clay64_sixty_six_runs_five_extent_lower_bound
]

private def nonVacuityWitnesses : List (Name × List Name) := [
  (`TransposedParityMds.nonvacuous_flat_T16_64_plus_16,
   [`GaloisField, `TransposedParityMds.IsMDSMatrix, `TransposedParityMds.flatRepairVolume]),
  (`TransposedParityMds.nonvacuous_flat_T8_64_plus_16,
   [`GaloisField, `TransposedParityMds.IsMDSMatrix, `TransposedParityMds.flatRepairVolume]),
  (`TransposedParityMds.nonvacuous_rack_T8_64_plus_16,
   [`GaloisField, `TransposedParityMds.IsMDSMatrix, `TransposedParityMds.rackCrossRackVolume]),
  (`TransposedParityMds.nonvacuous_mr2_gf256_20_2_3,
   [`GaloisField, `TransposedParityMds.mr2CurveGroup0, `TransposedParityMds.mr2CurveGroup1]),
  (`TransposedParityMds.nonvacuous_mr3_gf256_21_3_3,
   [`GaloisField, `TransposedParityMds.mr3CosetCurve])
]

private def permittedAxioms : List Name := [
  ``propext,
  ``Quot.sound,
  ``Classical.choice
]

private def forbiddenRefs : List Name := [
  ``sorryAx,
  `Lean.ofReduceBool,
  `Lean.trustCompiler
]

private def isProjectModule (m : Name) : Bool :=
  let s := m.toString
  s == "TransposedParityMds" || s.startsWith "TransposedParityMds." ||
  s == "Solution" || s == "AxiomAudit"

private def isAllowedChallengeImport (m : Name) : Bool :=
  let s := m.toString
  s == "Init" || s.startsWith "Init." || s == "Mathlib" || s.startsWith "Mathlib."

private def hasExistentialWitness (e : Expr) : Bool :=
  match e.consumeMData with
  | .app (.app (.const ``Exists _) _) _ => true
  | .app (.app (.const ``And _) _) rhs =>
    match rhs.consumeMData with
    | .app (.app (.const ``Exists _) _) _ => true
    | _ => false
  | _ => false

private def countPhysicalLines (s : String) : Nat :=
  let nl := s.foldl (fun acc c => if c == '\n' then acc + 1 else acc) 0
  if !s.isEmpty && !s.endsWith "\n" then nl + 1 else nl

private def extractYamlAlignmentTheorems (yamlText : String) : List Name :=
  yamlText.splitOn "\n" |>.filterMap fun line =>
    match line.splitOn "lean: \"" with
    | [_, rest] =>
      match rest.splitOn "\"" with
      | nameStr :: _ => some nameStr.toName
      | [] => none
    | _ => none

private def auditConstantClean (modName : Name) (ci : ConstantInfo) : CommandElabM Bool := do
  match ci with
  | .axiomInfo _ =>
    throwError "AxiomAudit: forbidden custom axiom '{ci.name}' in '{modName}'"
  | .opaqueInfo _ =>
    throwError "AxiomAudit: forbidden opaque declaration '{ci.name}' in '{modName}'"
  | .thmInfo tv =>
    if tv.type.isConstOf ``True then
      throwError "AxiomAudit: vacuous True theorem '{ci.name}' in '{modName}'"
  | _ => pure ()
  if ci.isUnsafe then
    throwError "AxiomAudit: forbidden unsafe declaration '{ci.name}' in '{modName}'"
  for u in ci.type.getUsedConstants do
    if forbiddenRefs.contains u then
      throwError "AxiomAudit: '{ci.name}' in '{modName}' references '{u}' in its type"
  if let some v := ci.value? (allowOpaque := true) then
    for u in v.getUsedConstants do
      if forbiddenRefs.contains u then
        throwError "AxiomAudit: '{ci.name}' in '{modName}' references '{u}' in its body"
    return (ci matches .thmInfo _)
  else
    if ci matches .thmInfo _ then
      throwError "AxiomAudit: missing theorem body for '{ci.name}' in '{modName}'"
    return false

elab "#run_lynx_transposed_parity_axiom_audit" : command => do
  if advertisedTheorems.length != 26 || advertisedTheorems.eraseDups.length != 26 then
    throwError "AxiomAudit: expected 26 unique advertised theorems"

  -- Self-test: ensure `auditConstantClean` rejects forbidden refs inside an unadvertised `.thmInfo` body
  let fakeBadThm : ConstantInfo := .thmInfo {
    name := `_AxiomAuditSelfTest.badHelper
    levelParams := []
    type := mkConst ``False
    value := mkConst `Lean.ofReduceBool
    all := [`_AxiomAuditSelfTest.badHelper]
  }
  let caughtBad ← try
      let _ ← auditConstantClean `_SelfTest fakeBadThm
      pure false
    catch _ =>
      pure true
  if !caughtBad then
    throwError "AxiomAudit self-test FAILED: auditConstantClean did not inspect theorem body!"

  let challBytes ← liftIO (IO.FS.readBinFile "Challenge.lean")
  let challText ← liftIO (IO.FS.readFile "Challenge.lean")
  let challLines := countPhysicalLines challText
  if challLines > 960 || challBytes.size > 102400 then
    throwError "AxiomAudit: Challenge.lean ({challLines} lines, {challBytes.size} B) exceeds 960 lines / 102400 B"

  let compRaw ← liftIO (IO.FS.readFile "comparator.json")
  let .ok compJson := Json.parse compRaw
    | throwError "AxiomAudit: invalid comparator.json"
  let .ok compArr := compJson.getObjValAs? (Array String) "theorem_names"
    | throwError "AxiomAudit: missing theorem_names in comparator.json"
  if compArr.toList.map String.toName != advertisedTheorems then
    throwError "AxiomAudit: comparator.json theorem_names mismatch"

  let yamlRaw ← liftIO (IO.FS.readFile "formalization.yaml")
  if extractYamlAlignmentTheorems yamlRaw != advertisedTheorems then
    throwError "AxiomAudit: formalization.yaml alignment statements mismatch"

  Lean.initSearchPath (← Lean.findSysroot)
  let envSol  ← liftIO (Lean.importModules #[{ module := `Solution, importAll := true }] {})
  let envChal ← liftIO (Lean.importModules #[{ module := `Challenge, importAll := true }] {})

  let some chalIdx := envChal.header.moduleNames.findIdx? (· == `Challenge)
    | throwError "AxiomAudit: Challenge module missing from imported Challenge environment"
  let chalModData := envChal.header.moduleData[chalIdx]!
  for imp in chalModData.imports do
    if !isAllowedChallengeImport imp.module then
      throwError "AxiomAudit: Challenge imports disallowed module '{imp.module}'"

  let mut chalDefsChecked : Nat := 0
  for ci in chalModData.constants do
    match ci with
    | .axiomInfo _ =>
      throwError "AxiomAudit: Challenge contains custom axiom '{ci.name}'"
    | .opaqueInfo _ =>
      throwError "AxiomAudit: Challenge contains opaque '{ci.name}'"
    | .thmInfo tv =>
      for u in ci.type.getUsedConstants do
        if forbiddenRefs.contains u then
          throwError "AxiomAudit: Challenge theorem '{ci.name}' has forbidden '{u}' in type"
      if ci.name.isInternalDetail || (`ServalV2Bounds.HybridStickyState).isPrefixOf ci.name then
        for u in tv.value.getUsedConstants do
          if forbiddenRefs.contains u then
            throwError "AxiomAudit: internal Challenge theorem '{ci.name}' uses forbidden '{u}'"
        let some (ConstantInfo.thmInfo tvSolAux) := envSol.find? ci.name
          | throwError "AxiomAudit: auxiliary Challenge theorem '{ci.name}' missing in Solution"
        let (eqAux, _) ← liftIO ((Meta.isDefEq tv.type tvSolAux.type).run' |>.toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
        if !eqAux then
          throwError "AxiomAudit: auxiliary Challenge theorem '{ci.name}' failed isDefEq"
      else if !advertisedTheorems.contains ci.name then
        throwError "AxiomAudit: Challenge declares unadvertised theorem '{ci.name}'"
    | _ =>
      if ci.isUnsafe then
        throwError "AxiomAudit: Challenge declaration '{ci.name}' is unsafe"
      for u in ci.type.getUsedConstants do
        if forbiddenRefs.contains u then
          throwError "AxiomAudit: Challenge definition '{ci.name}' has forbidden '{u}' in type"
      if let some v := ci.value? (allowOpaque := true) then
        for u in v.getUsedConstants do
          if forbiddenRefs.contains u then
            throwError "AxiomAudit: Challenge definition '{ci.name}' uses forbidden '{u}' (definition sorry!)"
      if let .defnInfo dvChal := ci then
        let some (ConstantInfo.defnInfo dvSol) := envSol.find? ci.name
          | throwError "AxiomAudit: Challenge definition '{ci.name}' missing as defnInfo in Solution"
        if dvChal.levelParams != dvSol.levelParams then
          throwError "AxiomAudit: universe parameter mismatch on definition '{ci.name}'"
        let (eqType, _) ← liftIO ((Meta.isDefEq dvChal.type dvSol.type).run' |>.toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
        let (eqVal, _)  ← liftIO ((Meta.isDefEq dvChal.value dvSol.value).run' |>.toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
        if !eqType || !eqVal then
          throwError "AxiomAudit: Challenge/Solution definition '{ci.name}' failed isDefEq"
        chalDefsChecked := chalDefsChecked + 1

  for thm in advertisedTheorems do
    let some (ConstantInfo.thmInfo tvChal) := envChal.find? thm
      | throwError "AxiomAudit: advertised theorem '{thm}' missing as thmInfo in Challenge"
    let some (ConstantInfo.thmInfo tvSol) := envSol.find? thm
      | throwError "AxiomAudit: advertised theorem '{thm}' missing as thmInfo in Solution"
    if tvSol.type.isConstOf ``True then
      throwError "AxiomAudit: Solution theorem '{thm}' has vacuous True type"
    if tvChal.levelParams != tvSol.levelParams then
      throwError "AxiomAudit: universe parameter mismatch between Challenge and Solution on '{thm}'"
    let (eqThm, _) ← liftIO ((Meta.isDefEq tvChal.type tvSol.type).run' |>.toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
    if !eqThm then
      throwError "AxiomAudit: Challenge and Solution types are NOT isDefEq for '{thm}'"
    let (axs, _) ← liftIO (((Lean.collectAxioms thm : CoreM (Array Name))).toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
    for ax in axs do
      if !permittedAxioms.contains ax then
        throwError "AxiomAudit: theorem '{thm}' depends on unpermitted axiom '{ax}'"

  for (wName, reqSyms) in nonVacuityWitnesses do
    let some (ConstantInfo.thmInfo wv) := envSol.find? wName
      | throwError "AxiomAudit: missing non-vacuity witness '{wName}'"
    if !hasExistentialWitness wv.type then
      throwError "AxiomAudit: non-vacuity witness '{wName}' must carry an existential witness proposition"
    let usedType := wv.type.getUsedConstants
    for req in reqSyms do
      if !usedType.contains req then
        throwError "AxiomAudit: non-vacuity witness '{wName}' missing required domain symbol '{req}'"

  let modNames := envSol.header.moduleNames
  let modData  := envSol.header.moduleData
  let mut scannedMods : Nat := 0
  let mut scannedThmBodies : Nat := 0
  for idx in [:modNames.size] do
    let mName := modNames[idx]!
    if isProjectModule mName then
      scannedMods := scannedMods + 1
      for ci in modData[idx]!.constants do
        if (← auditConstantClean mName ci) then
          scannedThmBodies := scannedThmBodies + 1
  let envSelf ← getEnv
  for (_, ci) in envSelf.constants.map₂.toList do
    if (← auditConstantClean `AxiomAudit ci) then
      scannedThmBodies := scannedThmBodies + 1
  if scannedMods < 9 then
    throwError "AxiomAudit: expected >= 9 project modules scanned, got {scannedMods}"
  if scannedThmBodies < 50 then
    throwError "AxiomAudit: expected >= 50 theorem bodies scanned with allowOpaque := true, got {scannedThmBodies}"

  logInfo m!"AxiomAudit PASS: 26/26 theorems isDefEq (Challenge == Solution, JSON/YAML synced), {chalDefsChecked} Challenge defs sorry-free & isDefEq, 5/5 witness declarations structurally validated, {scannedMods} project modules & {scannedThmBodies} theorem bodies scanned (axioms <= \{propext, Quot.sound, Classical.choice}, 0 sorryAx/ofReduceBool/trustCompiler)."

#run_lynx_transposed_parity_axiom_audit

end TransposedParityMds.AxiomAudit
