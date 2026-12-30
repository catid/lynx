# Working on the Lynx proofs

To simplify `flat_T16_repair_bandwidth`, start with its type in [Challenge.lean](Challenge.lean). Then find `prove_flat_T16_repair_bandwidth` in [FlatRepair.lean](TransposedParityMds/FlatRepair.lean) and the call in [Solution.lean](Solution.lean). A change to the proof alone can leave the other two files untouched.

The [theorem guide](README.md) maps all 26 declarations to the mathematics. Run the commands below from `proofs/transposed_parity_mds`.

## How do I build just the part I am editing?

Use the toolchain in [lean-toolchain](lean-toolchain) and the dependencies in [lake-manifest.json](lake-manifest.json). With Elan on your path, check the source tree and build the module you changed.

```bash
python3 -B scripts/check-lean-sources.py
lake build TransposedParityMds.FlatRepair
```

Replace `FlatRepair` with your module name. For a new public module, add its `public import` to [TransposedParityMds.lean](TransposedParityMds.lean).

Keep shared definitions in [Defs.lean](TransposedParityMds/Defs.lean). The [Lake configuration](lakefile.toml) treats warnings as errors in the proof library, solution and audit.

## What if a statement or definition changes?

A hypothesis is part of the result. For example, omitting eight foreign nodes in the Flat-T8 theorem requires a projection that cancels their columns. Keep that requirement visible in the statement and in any example that uses it.

| File | Keep in sync |
| --- | --- |
| [Challenge.lean](Challenge.lean) | Independent public statements and complete definitions. Imports are limited to `Init`, `Mathlib` and their submodules. Only the advertised theorem proofs use `sorry`. |
| [Proof modules](TransposedParityMds/) | Definitions and proofs, including assumptions for every existence claim. |
| [Solution.lean](Solution.lean) | The same fully qualified theorem names, universe parameters and types, with proofs. |
| [comparator.json](comparator.json) | Ordered `theorem_names` and the permitted axioms. There are no definition holes. |
| [formalization.yaml](formalization.yaml) | Matching `alignment.statements` in order, with quoted `lean` names, assumptions, scope and sources. |
| [AxiomAudit.lean](AxiomAudit.lean) | Ordered `advertisedTheorems`, any affected witness checks and their expected symbols. |

Update the [proof guide](README.md) and [corresponding math chapter](../../math_details.md) if the reader-facing claim changes. Identify what is proved for symbolic parameters, what has a concrete witness and what is tested on the library.

### Which limits are checked locally?

The [source check](scripts/check-lean-sources.py) walks the project outside `.git` and `.lake`. It requires regular UTF-8 Lean files, rejects symbolic links to Lean files and counts blank lines and comments toward the **10,000 physical lines** per file. Each file starts with `module` after any ordinary comments, except that `lakefile.lean` is exempt from the header rule.

The [audit](AxiomAudit.lean) also limits `Challenge.lean` to **960 lines and 102,400 bytes**. Keep the statement file independent of the proofs. The audit rejects custom axioms, opaque declarations and unsafe definitions there.

## How do I check the full result?

```bash
python3 -B scripts/check-lean-sources.py
lake build
lake env lean AxiomAudit.lean
```

The last command reruns the audit directly. It is useful after changing just JSON or YAML, since those files are read during elaboration. Expect `AxiomAudit PASS` with all advertised types definitionally equal and all five witness declarations checked.

There are 23 explicit definitions in the statement file. Lean also generates `gf256ByteMul0x11D.match_1`, which brings the definition count in the audit to 24. The separate theorem-body count includes auxiliary lemmas.

The audit checks transitive axiom dependencies against `propext`, `Quot.sound` and `Classical.choice`. The proof bodies must be free of `sorryAx`, `Lean.ofReduceBool` and `Lean.trustCompiler`. Keep computations inside the proof kernel.

### How do I verify metadata?

With Ruby and Minitest installed, run the [metadata validator](scripts/validate-formalization.rb) and its [tests](test/validate_formalization_test.rb).

```bash
ruby scripts/validate-formalization.rb formalization.yaml
ruby test/validate_formalization_test.rb
```

The validator checks the document structure, metadata version, project description, placeholder values and `Apache-2.0` license. The Lean audit checks theorem alignment. The proof package's [license](LICENSE) applies in this directory.

### How do I replay the proofs with independent kernels?

On a Linux host with Bubblewrap, permission to create the required namespaces and the pinned Lean tools, run

```bash
bash scripts/verify-comparator.sh
```

The [wrapper](scripts/verify-comparator.sh) checks for the bundled tools, writes a temporary comparator configuration, retrieves the Mathlib cache and runs `lake comparator`. It registers NanoDa and con-ron from the active Lean toolchain. Keep external kernel paths out of `comparator.json`.

A Bubblewrap namespace error means the comparison could not run. Track the result of this command separately from `lake build`.

### Where does the API reference build?

The [documentation project](docbuild/lakefile.toml) pins [DocGen4](https://github.com/leanprover/doc-gen4) and points to the parent library. From the proof directory, build the HTML for the library with

```bash
cd docbuild
lake build TransposedParityMds:docs
```

The documentation project has its own [manifest](docbuild/lake-manifest.json) and shares the parent's package directory. If you change a dependency, check both manifests and rebuild the affected targets.
