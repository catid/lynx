# Agent Instructions (`catid/lynx`)

## 1. Documentation, Benchmarks & Math Update Policy

### When to Update Docs
Update `README.md`, `docs/BENCHMARKS.md`, `docs/benchmark_tables.md`, `docs/charts/*.png`, `math.md`, `math_details.md`, and `docs/math/*.md` **together** before landing any milestone or performance/algorithm wave on `main`:
- Re-run quiet pinned benchmarks, then run `python3 -B scripts/plot_benchmarks.py --self-test` and `python3 -B scripts/plot_benchmarks.py --results-dir results --verify-only`. Follow the [six-chart recipe](bench/README.md#how-do-i-verify-the-published-data-and-plot-the-six-charts) for `scripts/plot_lynx_benchmarks.py` with the summary and all three six-parity CSVs. Inspect the PNGs in `build-bench/charts` for overlap and clipping. Update the published charts and the tables in `README.md`, `docs/BENCHMARKS.md` and `docs/benchmark_tables.md` from verified CSVs.
- Reserve `--require-all-29` for archival runs covering the script's full list of geometry and adapter pairs. Use `--out-charts build-bench/diagnostics --out-tables build-bench/generated.md` to keep those outputs separate from the published figures and hand-edited tables.
- When documenting upgrades from 1.x, require recomputing full-stripe digests with `lynx_digest` over trusted data. The 64-byte descriptor and range leaves stay at v1. The shard and stripe domains are `LYNX-SHARD-V2` and `LYNX-STRIPE-V2`.
- **Algorithm / proof changes:** Update `math.md` (short ~5-minute human overview, keep `< 16 KiB`), `math_details.md` (chapter index & contender registry), and the relevant split chapter under `docs/math/` (keep each chapter `< 22 KiB` so GitHub MathJax never times out on giant pages). Keep Lean theorem scope accurate with `proofs/transposed_parity_mds/` (26 advertised theorems across Transposed-Parity MDS, `GF(256)` MR-LRC mother curves `311`/`312`, and physical storage layout bounds; distinguish `Flat T8` Lean repair proof vs `Flat T16` C++ profile `230`).
- **README tone:** Keep `README.md` crisp and product-facing. Never leak internal workflow jargon (`"Wave 2"`, `"Cycle 1"`, `"Phase 3"`, internal ticket IDs) into `README.md`.

### README Editorial Standard (Chris's Policy)
- **95% of visitors only read `README.md`:** Keep it welcoming, fun, educational, and immediately clear to an engineer discovering the project for the first time, showcasing the full breadth of what the library does and *why* the core idea works.
- **Short paragraphs & clean tables:** Use 2–3 sentence paragraphs, generous whitespace, compact scannable tables, and a working Quick Start — never walls of text, number-blasts, or nested parentheticals (move exhaustive benchmarks and API knobs to `BENCHMARKS.md` / `docs/USAGE.md` / `math.md`).
- **Zero math-decorator `$` tokens in `README.md` and `docs/USAGE.md`:** Never use LaTeX math delimiters or `math` code blocks in `README.md` or `docs/USAGE.md`; use plain Unicode and inline code (`k`, `K`, `→`, `GF(2⁶⁴)`, `2⁻¹²⁶`, `A △ B`, `O(N·d)`) so GitHub Mobile, editors, package registries, and terminals render cleanly (reserve MathJax for `math.md`, `docs/math/*.md`, and `BENCHMARKS.md`).
- **Zero internal workflow jargon:** Never leak internal wave/phase/cycle labels, ticket IDs, or invariant tags (`Wave 4`, `Phase 3`, `Cycle 1`, `INV-*`) into `README.md` or `docs/USAGE.md`.

### Mandatory GitHub GFM + MathJax v3 Formatting Rules
GitHub runs `cmark-gfm` **before** MathJax. Plain `$...$` and `$$...$$` repeatedly break on GitHub even when regex linters pass. Follow these rules on **every** `.md` file in this repo:

1. **Inline math MUST use GitHub's backtick-protected syntax `` $`...`$ ``** (never plain `$...$`).
   - Plain `$...$` allows `cmark-gfm` to eat matching `_` subscripts (e.g., `$\mathbb{F}_{2^8}$ to $\mathbb{F}_{2^{16}}$` -> broken `<em>`), `*` superscripts (`i^*`), escaped braces `\{` / `\}`, and hyphen-prefixed math (`base-$q$`).
2. **Never place a single italic `*` directly touching `` $` `` or `` `$ ``.**
   - The adjacent single-asterisk patterns below break into literal `$<code>x</code>$` on GitHub:

```text
BAD: *$`x`$*   and   1. *$`x`$ ...*
```

   - Bold `` **$`x`$** `` is safe, and punctuation between `` `$ `` and `*` (e.g. `` ... $`x`$.* ``) is safe. When starting an italicized sentence/item with math, start `*` after the leading expression.
3. **Display math MUST use flush-left (column-0) fenced ` ```math ` blocks** (never raw `$$ ... $$`, and **never indent ` ```math ` inside a list item**!).
   - Inside `$$ ... $$`, `cmark-gfm` strips `\\` -> `\` (breaking `\begin{aligned}`, `\begin{pmatrix}`, `\begin{cases}`) and strips `\&` -> `&` (causing MathJax `Misplaced &` errors on `\mathbin{\&}`). Indented ` ```math ` inside list items fails to convert to `<math-renderer>` on GitHub and renders as a raw `<pre lang="math">` code block.
4. **Never put raw `<` or `>` inside `` $`...`$ `` inline math — ALWAYS use `\lt` and `\gt`!**
   - `cmark-gfm` double-escapes `<`/`>` in backtick inline math to `&amp;lt;`/`&amp;gt;`, which browser DOM `textContent` unescapes once to literal `&lt;`/`&gt;`, causing MathJax `Misplaced &` errors on GitHub.
5. **Strict MathJax v3 TeX hygiene:**
   - Never use `\[...\]` or `\(...\)` delimiters (unsupported on GitHub).
   - Keep `\backslash` in math mode. To show the stripe domain with its terminating zero, write `\texttt{"LYNX-STRIPE-V2}\backslash\texttt{0"}`.
   - Always escape bitwise AND as `\mathbin{\&}` (never bare `&` outside matrix/alignment environments).
   - Stick strictly to GitHub's supported MathJax v3 packages (`base`, `ams`, `newcommand`, `boldsymbol`, `braket`, `cancel`, `color`, `enclose`, `extpfeil`, `html`, `mhchem`, `unicode`, `verb`, `mathtools`, `cases` — never `physics`).
   - Inside GFM tables, avoid raw `|` inside math (use `\mid`, `\lvert`/`\rvert`, `\lVert`/`\rVert`).

### Mandatory Verification Gate Before Every Push (No Exceptions)
Before committing or pushing **any** edit to `README.md`, `docs/BENCHMARKS.md`, `math.md`, `math_details.md`, or `docs/math/*.md`, run the 3-stage live-GitHub + real-MathJax-v3 verifier and require **0 errors across all 3 stages**:

```bash
python3 -B scripts/verify_github_math.py \
  README.md docs/BENCHMARKS.md math.md math_details.md docs/math
```

This checks:
1. **Stage 1 (Live GitHub GFM API `POST https://api.github.com/markdown`):** `0` unrendered `$`, `0` broken `$<code>...</code>$`, `0` HTML tags leaked inside `<math-renderer>`.
2. **Stage 2 (Real MathJax v3 `mathjax-full` TeX-to-SVG compiler, strict GitHub packages with `noerrors`/`noundefined` OFF):** `0` TeX compile errors across every extracted equation.
3. **Stage 3 (Local syntax & links):** `0` raw `$$` fences, `0` single-`*` touching `` $`...`$ ``, `0` broken local links/images.

Do **not** declare a documentation update complete until this command exits `0` with `local_errs=0, gfm_errs=0, mathjax_tex_errs=0`.

## 2. Build, ISA Isolation & Push Hygiene
- **Non-interactive shell commands:** Always pass `-f` / `-rf` for `cp`/`mv`/`rm` and `-o BatchMode=yes` for `ssh`/`scp`.
- **Strict ISA & ABI audit:** After code edits, run `ctest --test-dir build --output-on-failure` and `python3 -B tests/audit_isa.py --build-dir build --hooks-off --require-shared --check-linked-elfs` (`0` baseline SIMD leaks, `40` C11 ABI exports, `0` hot-path heap/mmap calls). Keep PGO OFF by default (`-fno-lto`).
- **Forwarded SSH agent for GitHub push:** If the inherited `SSH_AUTH_SOCK` is stale, locate the live agent under `/tmp/ssh-*/agent.*`, validate with `ssh-add -l` and `ssh -o BatchMode=yes -T git@github.com`, and export it only for the push command.

## 3. Spec Fidelity, Performance Non-Regression & Release Gates

### Repo Spec Anchor (Compaction-Proof — Edit Only on Explicit User Instruction)
- **Core Invariants:** Distributed storage repair-I/O & local-reconstruction codecs (`Clay101 Shared16`, `Clay-R6 Shared16/Flat64`, `Wide Flat-T16`, `MR-LRC` active Profiles `101, 105, 106, 230, 300, 311, 312`) over `0x11D`-aligned fields across 8 public ISAs (`10` SIMD/Scalar kernel tables + crypto/SHA leaves), exact caller-sized arenas (`0` hot-path heap/mmap).
- **Banned Regressions:** Zero `%zmm` or NEON Q-register hot-loop spills across GCC/Clang `-O2`/`-O3`, zero `> 12,288 B` call-chain stack frames across all `63T` worker threads and audited hot `1T`/`MT` encode/decode/repair/EC chains (one-time cold plan/table setup is excluded by this Spec Anchor scope; `4 KiB` L1D-strip SIMD leaf accumulators are preserved to avoid throughput regression under Rules 3 & 5), zero silent `LYNX_UNCORRECTABLE` regressions on advertised `(s, e)` PMDS/MK radii.
- **Primary Floors:** All active canonical benchmark scenarios (`9/9` summary contenders + `10+6` shootout) `>=` pinned `results/summary/*.csv` `main` floors (and pinned `cheetah_rs_ec@2fd6eab`); exact `40`-symbol `LYNX_2.0` C11 ABI (`audit_isa.py --hooks-off --require-shared --check-linked-elfs` `exit == 0`).

### Mandatory Anti-Regression Rules (No Exceptions)
1. **Machine-Checked Spec Anchor:** Keep the `Repo Spec Anchor` above synchronized in `AGENTS.md`. From the repository root run `python3 -B scripts/verify_perf_gates.py --check-source .` (`0` banned symbols, `0` dead kernel-table slots, `>= 1` non-test production caller for every documented algorithm or fastpath). Never document an algorithm without verifying it is called in the compiled binary.
2. **Fail-Closed Pre-Push Gates (`exit != 0` Blocks Push) + Post-Push SHA Check:**
   - **Performance Gate (`scripts/verify_perf_gates.py`):** Must exit `0` on idle pinned-core CSVs across the **full** `(K, payload, loss/erasure, 1T & MT, cold & warm)` matrix before any `main`/`master` push (if missing for a touched engine, add it first — never skip). Requires `>= 1.00x` `max(incumbents)` on new-engine primary cells, `<= 5%` noise band strictly vs the pinned `main`/`master` CSV (never cumulative commit-to-commit drift), and no tail/loss cliff (`L99 >= 0.70x L10`).
   - **Math & Live GitHub HTML Gate:** Require `verify_github_math.py` `exit 0` (`local_errs=0, gfm_errs=0, mathjax_tex_errs=0`) **before** push, then fetch `https://github.com/catid/<repo>/blob/<pushed-sha>/README.md` (and touched math pages) immediately post-push to confirm `0` `<pre lang="math">` blocks and `0` unrendered math tokens (hotfix/revert immediately if non-zero).
3. **No Zero-Payload Pivots or Extreme-Scale Bleed:** Never replace a working engine or freeze a wire format from `0`-payload symbolic simulations. Win a real-payload shootout at core operating points first, and never let extreme-scale regimes (e.g., `K > 60K` / `1M+`) degrade core-regime algorithms, strip widths (`>= 64 B` on AVX-512), or support caches (`100%` `L99` cached).
4. **Separation of Powers & Self-Activating Pillar 0 Review:**
   - **Ratchet-Only Harness:** Engine authors may run — **never loosen floors, delete grid rows, or re-pair `warm` vs `cold` metrics in** — `bench/*` or `scripts/verify_perf_gates.py`; harness/floor edits belong to independent QA/reviewers and require explicit user approval to loosen.
   - **Pillar 0 First (Even If Omitted From Brief):** Every review (`Astra` / `Carbon` / `#613`) must enforce **Pillar 0 (Spec Anchor Fidelity in Hot-Path Code + Full-Matrix `verify_perf_gates.py` `exit == 0`)** even if the review prompt omitted it. Any unapproved spec drift or red cell is an automatic **`P0 HOLD`**.
5. **Hard Stop-and-Ask on Tradeoffs (Overrides Any "Push to Finish" Rule):** Secondary goals (RAM caps, wider `K`, new ISAs, stack limits) must **never** regress primary `1T` or `MT` throughput below incumbent or `> 5%` below pinned `main`. If a tradeoff seems unavoidable, **STOP unpushed and ask the user with the exact before/after table** — never rationalize a slowdown as an "honest tradeoff" in docs or push without explicit user sign-off (`User-Approved-Tradeoff: <delta>` in commit message).
