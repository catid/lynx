# Lynx — Matrix & Plane Walkthrough (`code_details.md`)

Classical Reed–Solomon (`α = 1`) treats an `(n = k + r)`-drive stripe as **one flat row**: healing `1` lost drive reads `k` full drives (`16 S` on `16+4`; `64 S` on `64+16`). Lynx instead arranges each stripe as an **`α × n` 2D sub-packet plane grid** (`CLAY`, `Shared16`, `Flat64`, `Flat-T16` — `100%` MDS fault tolerance from partial helper slices) or a **block-diagonal local-XOR + global-parity matrix** (`MR-LRC` — `0` cross-rack bytes on single losses).

> **Shading legend:** `·` untouched / zero (`0%` I/O) · `:` sparse XOR (`GF(2)`) · `▓` `2×2` coupled cell or read slice · `█` dense field MDS block or target unknown

---

## 1. The Matrix & Plane Structures (Sizes & Density)

```text
A. COUPLED-LAYER MDS (Profiles 101, 105) — 16 Planes × (k + r) Drives, Grouped in 4s
   Each cell is L = S / 16 bytes (64 KiB = 16 physical 4 KiB sectors at S = 1 MiB).

              Group 0 (4 drives)     Group 1 (4 drives)         Last Group (Parities)
             d0   d1   d2   d3      d4   d5   d6   d7          p0   p1   p2   p3
  Plane 0  [ █    ▓▓   ▓▓   ▓▓ ]  [ █    ▓▓   ▓▓   ▓▓ ]  ... [ █    ▓▓   ▓▓   ▓▓ ] -> MDS 0
  Plane 1  [ ▓▓   █    ▓▓   ▓▓ ]  [ ·    ·    ·    ·  ]  ... [ ▓▓   █    ▓▓   ▓▓ ] -> MDS 1
  Plane 2  [ ▓▓   ▓▓   █    ▓▓ ]  [ ·    ·    ·    ·  ]  ... [ ▓▓   ▓▓   █    ▓▓ ] -> MDS 2
  ...        (off-diagonal pairs (drive i, plane v) <-> (drive j, plane u) coupled 2×2!)
  Plane 15 [ ▓▓   ▓▓   ▓▓   █  ]  [ ▓▓   ▓▓   ▓▓   █  ]  ... [ ▓▓   ▓▓   ▓▓   █  ] -> MDS 15
             \_______  _______/                                \_______  _______/
                     \/  2×2 self-inverse transform (T_0x07 or T_z)    \/
   After 2×2 uncoupling, EVERY plane z = 0..15 obeys an independent r × n MDS check:
     [████████████████████  G (r × k dense GF(2^8))  █████████████ | : I_r : ] · U[z]^T = 0


B. WIDE TRANSPOSED-PARITY MDS (Profile 230: 64+16 Flat-T16) — 16 Planes × 80 Drives (E_16)
   Data 0..63 -> cols 16..79; Parity 64..79 -> cols 0..15 (16 groups of 5 drives).
   Codeword matrix X (80 × 16 over 16-byte E_16) obeys:   V · X  ⊕  γ · (U · X)^T  =  0

   V (16 × 80 Cauchy):  [ : I_16 : | █████████ 16 × 64 unit-sum GF(2^8) Cauchy █████████ ]
   U (16 × 80 Groups):  [ : I_16 : | : I_16 : | : I_16 : | : I_16 : | : I_16 : ] (5 taps)
                                     \__ (U · X)^T transposes group sums across planes! __/


C. MAXIMALLY RECOVERABLE LRC (Profiles 300, 311, 312) — (l + r) × (k + l + r) Check Matrix

                <------ k Data ------> <- l Local -> <- r Global ->
                Rack 0  Rack 1  Rack 2  L0  L1  L2    G0  G1  G2
  Local  (l)  [ ::::::  ······  ······   :   ·   ·  |  ·   ·   ·  ]  pure XOR inside Rack 0
  XOR rows    [ ······  ::::::  ······   ·   :   ·  |  ·   ·   ·  ]  pure XOR inside Rack 1
              [ ······  ······  ::::::   ·   ·   :  |  ·   ·   ·  ]  pure XOR inside Rack 2
              +-------------------------------------+-------------+
  Global (r)  [ ██████████████████████   ·   ·   ·  |  :   ·   ·  ]  dense GF(2^8)/GF(2^16)
  MR rows     [ ██████████████████████   ·   ·   ·  |  ·   :   ·  ]  exact-MR / Moore rows
              [ ██████████████████████   ·   ·   ·  |  ·   ·   :  ]
```

| Profile (`(k, r, l)`) | 2D Grid (`1 MiB`) | Check Matrix & Density | Field | 1-Drive Read |
| :--- | :---: | :--- | :---: | :--- |
| **`101` `CLAY_SHARED16`** (`{6..20}+4`) | `16 × 20` (`64K`) | `16` × `[4×16 Vand \| I₄]` (`█` `100%`) | `GF(2⁸)` | **`5.95 S`** (`≤2` ext) |
| **`105` `SHARED16_R6`** (`(6..18)+6`) | `16 × 16` (`64K`) | `16` × `[6×10 Vand/ASR \| I₆]` (`█` `100%`) | `E₂` (`2 B`) | **`3.50 S`** (all drives) |
| **`106` `FLAT64_R6`** (`(6..24)+6`) | `(6+4) × 22` | `10` × `[6×16 ASR \| I₆]` + `θ·Yᵀ` (`:`) | `E₂` / `E₄` | **`3.19 S`** (`10+6` data) |
| **`230` `FLAT_T16`** (`64+16`) | `16 × 80` (`64K`) | `16×64` Cauchy `V` (`█`) + `5`-tap `U` (`:`) | `E₁₆` (`16 B`) | **`8.6875 S`** (`7.37×`, `1` ext) |
| **`311/312` `LRC_GF8`** (`k≤21, l=2/3`) | `1 × 25` (`α = 1`) | `l` XOR (`:`) + `r×k` mother (`█`, `≤63 B`) | `GF(2⁸)` | **`⌈k/l⌉ S`** (`0` x-rack) |
| **`300` `LRC_SUMRANK`** (`n≤256, r≤4`) | `1 × 24` (`α = 1`) | `l` XOR (`:`) + `r×k` Moore (`█`) | `GF(2⁸/2¹⁶)` | **`⌈k/l⌉ S`** (`0` x-rack) |

---

## 2. How Encoding Walks Through the Matrix (By Regime)

All encoders sweep horizontal L1/L2 byte strips across the matrix in **one `1.0×` DRAM pass**, sharding byte offsets across `1..256` workers with zero heap allocations.

### 2.1 `CLAY 101`, `Shared16` (`105`) & `Flat64` (`106`) — Fiber-Fused Strip Walk

Instead of a `k × S` scratch stripe in DRAM, Lynx loads **one `64 B..4 KiB` strip from all `16` planes** into registers/L1 and runs all three stages in place:

```text
For each strip offset [off .. off + W_strip) across all 16 planes (1.0× DRAM read):

  Stored Data Strip A[:,0..k-1]     Uncoupled Strip U[:,0..k-1]     Stored Parity P[:,0..r-1]
  +------------------------+        +-------------------------+     +----------------------+
  | Pl 0:  █   ▓▓  ▓▓  ▓▓  |        | Pl 0:  u00 u01 u02 ...  | G·U | p00' p01' p02' p03'  |
  | Pl 1:  ▓▓  █   ▓▓  ▓▓  | =====> | Pl 1:  u10 u11 u12 ...  | ==> | p10' p11' p12' p13'  |
  |  ...   (paired in 4s)  | Step 1 |  ...   (16 independent  | Stp |  ...  Step 3: apply  |
  | Pl 15: ▓▓  ▓▓  ▓▓  █   |  2×2   | Pl 15: uF0 uF1 uF2 ...  |  2  | pF0'  inverse 2×2    |
  +------------------------+        +-------------------------+     +----------------------+

  Step 1 — In-Register 2×2 Pairwise Coupling (within each 4-drive group g, axis = g mod 2):
    • Diagonal cells (drive_pos == plane_digit): pass through unchanged (U = A, 0 muls).
    • Off-diagonal pairs (a, b) = (A[plane v, drive i], A[plane u, drive j]):
        - Profile 101 (GF(2^8)):  t = 0x07 · (a ⊕ b)  -->  (a ⊕ t, b ⊕ t)   [self-inverse!]
        - Profile 105 (E_2, 2 B): t = z · (a ⊕ b)     -->  (a ⊕ t, b ⊕ t)   [1 mul / 2 B!]

  Step 2 — Independent Row-Wise Outer MDS Multiply on Each Plane z = 0..15:
    • Profile 101 (r = 4): U_par[z, 0..3] = G_vand(4 × k) · U_data[z, 0..k-1].
    • Profiles 105 & 106 (r = 6):
        - k ≤ 10: bit-0 symmetric Vandermonde (20 base-field multiplies on 10+6).
        - k > 10: Jeff Reid's palindromic ASR-RS LFSR modulo
                  g_5(x) = x^5 ⊕ CE x^4 ⊕ E6 x^3 ⊕ E6 x^2 ⊕ CE x ⊕ 1  for P_0..P_4,
                  plus Horner P_5 = C_5(0x08) — cutting 6k multiplies to (3k + 4)!

  Step 3 — Uncouple Parity Pairs & Store:
    • On 101/105, apply the same self-inverse 2×2 transform to parity pairs (SHARED_ROTATE).
      On 106 Flat64 (S = 6·L_6 + 4·L_4), data stays uncoupled and rows p < a add θ·GroupSum^T.
```

### 2.2 `Flat-T16` (`Profile 230`, `64+16`) — Closed-Form `16 × 16` Transposed Solve

`Flat-T16` streams `1,408 B` (`88`-symbol) tiles across `64` data drives to solve the `16 × 16` parity matrix (`drives 64..79 × planes 0..15`) with **zero runtime matrix inversion**:

```text
  Step 1 — Accumulate 16×16 Data Syndromes across 64 Data Drives (cols 16..79):
    Cp[p, t] = ⊕_{d=0..63} V[p, 16+d] · Data[d, t]     (█ 16×64 unit-col-sum GF(2^8) Cauchy)
    Y0[g, t] = Cp[g, t] ⊕ (⊕_{d mod 16 == g} Data[d, t]) (: 4-drive group XOR added to Cp)

  Step 2 — Closed-Form Solve on the 16×16 Parity Matrix Parity[p, t] (γ = 1 + z):
             t=0   t=1   t=2  ...  t=15
      p=0  [  █    ▓▓1   ▓▓2  ...  ▓▓15 ]   • 16 Diagonal cells (p == t): solved via z^-1.
      p=1  [ ▓▓1    █    ▓▓16 ...  ▓▓29 ]   • 120 Mirror pairs (p < t) across transpose:
      p=2  [ ▓▓2  ▓▓16    █   ...  ▓▓42 ]       Y_pt = (Y0[t, p] ⊕ γ·Y0[p, t]) · (1 ⊕ γ^2)^-1
      ...                                       Since 1 ⊕ γ^2 = z^2, dividing by (1 ⊕ γ^2) is
      p=15 [ ▓▓15 ▓▓29  ▓▓42  ...   █   ]       a pure shift/XOR multiply by z^-2!
                                                Then Parity[p, t] = Cp[p, t] ⊕ γ · Y_pt.
```

### 2.3 `MR-LRC` (`Profiles 300, 311, 312`) — Single-Pass Fused Rack-XOR + Global Sweep

```text
  Sweep strip [off .. off + W_tile) once across Data[0 .. k-1] (256 KiB L2 tiles on GF(2^16)):
    For each rack g = 0 .. l-1 and each drive d in Rack g:
      Local[k + g]      ^= Data[d]                       (: 1 pure SIMD XOR into rack parity)
      Global[k + l + p] ^= C[p, d] · Data[d]  (p=0..r-1) (█ fused VGF2P8AFFINEQB / LUT mul)
```

---

## 3. How Decoding & Repair Walk Through the Matrix (By Regime)

### 3.1 Single-Drive Sub-Shard Repair (`> 98%` of Cluster Failures)

#### Walk A — `Shared16 R6` (`10+6`, `3.50 S`) & `CLAY 101` (`16+4`, `5.95 S`)

When **Drive `0` fails** in `10+6` `Shared16 R6`, instead of reading `10` full drives (`160` cells), `lynx_prepare_repair` reads **only `56` cells (`56/16 = 3.50 S`, `-65%` I/O)** — omitting `p0, p1` (`0 B`):

```text
         Group 0 (failed)     Group 1 (orth)      Group 2 (partner)     Group 3 (parities)
         d0  d1  d2  d3      d4  d5  d6  d7      d8  d9  p0  p1        p2  p3  p4  p5
Pl  0  [ ██  ▓▓  ▓▓  ▓▓   |  ▓▓  ▓▓  ▓▓  ▓▓   |  ▓▓  ▓▓  ··  ··     |  ▓▓  ▓▓  ▓▓  ▓▓ ] <-s0
Pl  1  [ ??  ··  ··  ··   |  ··  ··  ··  ··   |  ▓▓  ··  ··  ··     |  ··  ··  ··  ·· ]
Pl  2  [ ??  ··  ··  ··   |  ··  ··  ··  ··   |  ··  ··  ··  ··     |  ··  ··  ··  ·· ]
Pl  3  [ ??  ··  ··  ··   |  ··  ··  ··  ··   |  ··  ··  ··  ··     |  ··  ··  ··  ·· ]
Pl  4  [ ██  ▓▓  ▓▓  ▓▓   |  ▓▓  ▓▓  ▓▓  ▓▓   |  ▓▓  ▓▓  ··  ··     |  ▓▓  ▓▓  ▓▓  ▓▓ ] <-s1
Pl  5  [ ??  ··  ··  ··   |  ··  ··  ··  ··   |  ▓▓  ··  ··  ··     |  ··  ··  ··  ·· ]
  ...    (repeats on Planes 8..11 [s2] and 12..15 [s3]: slice = {0, 4, 8, 12}, z mod 4 == 0)
        \__/ \_________/     \_____________/     \/  \/  \____/        \_____________/
        LOST  3×(4/16)S         4×(4/16)S       8/16 4/16  0 B!           4×(4/16)S
         d0   siblings         orth group       hub buddy OMITTED       parity helpers
                              Total Read = 0.50 S + 12 × 0.25 S + 2 × 0 = 3.50 S!

  Step 1 (Uncouple helpers on slice {0, 4, 8, 12}): Orthogonal groups (1 & 3) couple
    within {0, 4, 8, 12}; partner hub d8's 8 planes close its pair with buddy d9.
  Step 2 (Invert 6×6 outer MDS on slice rows for {d0, d1, d2, d3, p0, p1}): Yields d0's
    4 diagonal cells ██ AND uncoupled MDS values U[z, d1..d3] of d0's Group-0 siblings!
  Step 3 (Peel d0's 12 off-slice cells ?? from stored siblings d1..d3): XORing U[0, d1]
    with stored A[0, d1] (▓▓) gives z·Δ -> d0's Plane 1 (and d2 -> Pl 2, d3 -> Pl 3)!
```

- **2-Byte Hex Check (`T_0x07`):** With `d0=[01,02], d1=[03,08]`, coupling `(02,03)` adds `u = 07·(02⊕03) = 07` → stored `d0=[01,05], d1=[04,08]`. Lose `d0` and **read Plane `0` only** (`d1[0]=04` + parities): Step 2 solves `d0[0]=01, d1[0]_unc=03`; Step 3 gets `u = 03⊕04 = 07 → a⊕b = 01 → d0[1] = 04⊕01 = 05` (`0` Plane-`1` I/O!). `SHARED_ROTATE` + `coalesce_io_ranges` pack each helper's `4` `▓` planes into **`≤ 2` `4 KiB` extents**.

#### Walk B — `Flat-T16` (`64+16`, `8.6875 S`) — `4` Vertical Columns + `1` Horizontal Row

When **Drive `f` (Group `3`)** fails in `80`-drive `Flat-T16`, the scheduled read pattern on the `16 × 80` matrix is a **crosshair** (`1` contiguous extent per helper drive):

```text
          Lost   4 Group-3 Peers         75 Foreign-Group Drives (all cols with grp != 3)
           f      (full shard)      d0  d1  d2  d4  ...  p0  p1  p2  p4  ...  p15
  Pl  0  [ ??  |  ▓▓  ▓▓  ▓▓  ▓▓  | ··  ··  ··  ··  ...  ··  ··  ··  ··  ...  ·· ]
  Pl  1  [ ??  |  ▓▓  ▓▓  ▓▓  ▓▓  | ··  ··  ··  ··  ...  ··  ··  ··  ··  ...  ·· ]
  Pl  2  [ ??  |  ▓▓  ▓▓  ▓▓  ▓▓  | ··  ··  ··  ··  ...  ··  ··  ··  ··  ...  ·· ]
  Pl  3  [ ██  |  ▓▓  ▓▓  ▓▓  ▓▓  | ▓▓  ▓▓  ▓▓  ▓▓  ...  ▓▓  ▓▓  ▓▓  ▓▓  ...  ▓▓ ] <- row 3!
  Pl  4  [ ??  |  ▓▓  ▓▓  ▓▓  ▓▓  | ··  ··  ··  ··  ...  ··  ··  ··  ··  ...  ·· ]
  ...      (1,125 foreign cells ·· are NEVER read from disk!)
  Pl 15  [ ??  |  ▓▓  ▓▓  ▓▓  ▓▓  | ··  ··  ··  ··  ...  ··  ··  ··  ··  ...  ·· ]
                  \_____  _____/    \_____________________  ____________________/
                        \/                                \/
               4 × 16 = 64 planes                75 × 1 = 75 planes  ==>  139/16 = 8.6875 S!

  Step 1 (Diagonal ██ at Plane 3): Check row 3 of V·X ⊕ γ·(U·X)^T = 0 touches ONLY Plane 3!
    Canceling the 79 read cells gives X[f, 3] = RHS_3 · (V[3, f] ⊕ γ)^-1 in E_16.
  Step 2 (Remaining 15 cells ?? at Planes p != 3): In row p, V[p, :]·X[:, 3] uses Plane 3
    (now known!), while γ·(U·X)^T[p, 3] sums ONLY Group 3 on Plane p (Drive f + 4 peers),
    yielding X[f, p] = (RHS_p ⊕ V[p, f]·X[f, 3]) · γ^-1.
```

### 3.2 Multi-Drive Rebuild (`2..R` Losses), `MR-LRC` Peeling & `VTC` Verification

```text
  MR-LRC Multi-Rack Decode (1 loss in Rack 0 + 3 losses {d_a, d_b, d_c} in Rack 1, r = 3):
    Step 1 (Singleton Peel): Rack 0 peels in pure XOR (:) -> d_rk0 = r_L0 (0 globals used).
    Step 2 (Local Pivot):    Rack 1 local row gives d_a = r_L1 ⊕ d_b ⊕ d_c. Substituting
                             d_a into Global rows shrinks 4 erasures to a 2×2 core (Δ <= r):

      [ :  ·  ·  · ] [ d_rk0 ]   [ r_L0 ]      d_rk0 = r_L0                (pure XOR)
      [ ·  :  :  : ] [  d_a  ] = [ r_L1 ]  =>  [ ██  ██ ] [ d_b ] = [ G0' ] (2×2 GF(2^8) or
      [ █  █  █  █ ] [  d_b  ]   [ r_G0 ]      [ ██  ██ ] [ d_c ]   [ G1' ]  GF(2^16) inv!)
      [ █  █  █  █ ] [  d_c  ]   [ r_G1 ]      d_a   = r_L1 ⊕ d_b ⊕ d_c    (back-XOR!)
```

- **2..R MDS & Silent Bit-Rot:** `2`-loss plans read `6.00 S` (`10+6` `105`), `-40%..-44%` (`106`), or `16.75 S` (`230` x-group; `GF(16)` rotation caps worst pairs at `19.49 S`). `3..R` losses solve coupled `SCC`s (`101/105`) or a `(16·e)×64` inverse (`230`). `lynx_correct_errors` heals `e ≤ 3` bad drives on `105/106` via a `300`-set `6×6` cover (`e = 1` on `230`), staging outputs in `workspace` (`Verify-Then-Commit`, `0` caller bytes mutated on failure).

---

## 4. Regime Cheatsheet & Where to Read the Code

| Matrix / Pipeline Stage | Auto / Profile Rule | Source Files |
| :--- | :--- | :--- |
| **Profile auto-pick & `64 B` wire** | `lynx_recommend_profile` (`OBJECT`/`MUTABLE`/`ARCHIVE`) | `include/lynx/lynx.h`, `src/wire/lynx_wire.cpp`, `src/api/lynx_api.cpp` |
| **`CLAY 101` `T_0x07` & `SHARED_ROTATE`** | `r = 4, l = 0` → `101` (`k ∈ {6,10,12,16,20}`) | `src/profiles/clay/clay_engine.cpp`, `clay_layouts.cpp`, `clay_reference.cpp` |
| **`Shared16` `T_z` & `Flat64` `ASR-RS`** | `r = 6, l = 0` → `105` (`OBJECT`) / `106` (`MUTABLE`) | `src/profiles/clay_r6/clay_r6_engine.cpp`, `clay_r6_kernels_*.cpp` |
| **`Flat-T16` `z⁻²` & `8.6875 S` crosshair** | `k = 64, r = 16, l = 0` → `230` (`E₁₆` over `0x11D`) | `src/profiles/cyclic/transpose_flat_t16.cpp`, `cyclic_simd_t16.cpp` |
| **`MR-LRC` peel & `Δ × Δ` global core** | `l > 0` → `311` (`l=2`), `312` (`l=3`), `300` (`r≤4`) | `src/profiles/lrc/lrc_active.cpp`, `lrc_arena.cpp`, `lrc_ec.cpp` |
| **`4 KiB` I/O coalescer & `VTC` `SHA-256`** | `lynx_prepare_repair` → `lynx_repair_from_slices` | `src/io/lynx_io_coalescer.cpp`, `src/integrity/lynx_sha256.cpp` |
