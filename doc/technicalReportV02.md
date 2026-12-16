# GRAIL v0.2 Technical Parity & Hardening Report

- **Date (KST)**: `2026-12-15`
- **Scope**: Parity alignment of the sanitized public `GRAIL` fork (`v0.2` Strict 2-Body BT + calibrated routing + `TD-01`/`TD-02` hardening) with private evaluation calibrations, using 100% synthetic domain-agnostic fixtures (`Zero-User-Data`, `EVAL_MODE=false`).

---

## 1. `GRAIL v0.2` Strict 2-Body Binary Tree (`V2-01` ~ `V2-09`)

1. **`V2-01` (`topology.py`)**: Strict `k = 2` tournament tree (`N = 2..8` leaves) with canonical pair keys, Bye-Node odd promotion, and cycle/self-pair rejection (`15/15` unit tests).
2. **`V2-02` (`midlandPointer.py`)**: Pure semantic pointer roots (`mu_c`, `log(1 + N_c)`, `anchorLeafPtr` resolved to immutable leaf records) forbidding parent vector re-blending (`24/24` unit tests).
3. **`V2-03` (`bridgeIndex.py`)**: Read-only sparse top-K 2-body bridge (`READ_ONLY_BRIDGE_ERROR` guards) with SHA-256 base pinning (`5/5` unit tests).
4. **`V2-04` (`gravityAstar.py`)**: Admissible (`h = 0`) deterministic A* over diagonal ellipsoids (`diagSigma` floored at $\max(1/\sqrt{D}, \sigma_{\min})$) and heading cones (`maxHops <= 3`), normalized cosine gravity, pre-enqueue pruning hook, and `< 250 MB` `VmHWM` peak RSS (`4/4` unit tests).
5. **`V2-05` (`hardGatePruning.py`)**: Pre-enqueue fail-closed hard-gate pruning (`False`/`0`/`None`/`UNKNOWN`/`NaN`/error dict/exception -> `BLOCK`/`UNKNOWN`/`ERROR`), append-only cycle-free provenance chains requiring `rootId` + prior-hop parents, and Stage-A/C fail-closed propagation (`5/5` unit tests).
6. **`V2-06` (`oddBtPilot.py`)**: Odd-$N$ (`N = 3`) pilot isolating flammable `R'_2` swaps at root while keeping frozen `(R'_1 + R'_3) -> MidLand_13` at `m13Rebuilds == 0` with epoch-consistent concurrent readers (`4/4` unit tests).
7. **`V2-07` (`balancedTree.py`)**: Balanced `N = 4` expansion `(M_13 + M_24) -> Root` with branch-scoped cache isolation and staging rollback on failed publish (`4/4` unit tests).
8. **`V2-08` (`benchmarkV2.py`)**: Per-$N$ (`N = 3, 4, 5, 7`) `D = 4096 float32` benchmark vs independent DFS brute-force oracle (`Recall@3 = 1.0`, `invalid@3 = 0`, `m13Rebuilds = 0`, `failOpen = 0`, fresh subprocess `VmHWM ~ 36.5 MiB < 250 MB`, `4/4` unit tests).
9. **`V2-09` (`oddBtRouter.py`, Calibrated 3-Leaf Router)**: Ports empirical multi-leaf findings cleanly into domain-agnostic runtime logic (`5/5` unit tests):
   - **`thetaOod = 0.36`**: Prevents lexical overlap with generic pricing tokens from bypassing OOD rejection when domain items reside in `R'_3`.
   - **Grant-Intent Gate (`thetaS2 = 0.24` + `domainRules.grantIntentHints`)**: Prevents descriptive overlap with notice text from misrouting purely product+pricing queries to `CROSS_3LEAF`.
   - **Budget Hard-Gate + Branch-Balanced Top-K**: Filters `PriceCatalogItem` records deterministically by `priceAmount <= budgetMax` (`R3_BUDGET_GATE` / `R3_BUDGET_EMPTY`) and guarantees top-1 representation per active branch in `topK` before global score fill.

---

## 2. Persistence Hardening & Ablation Specs (`TD-01` & `TD-02`)

- **`TD-01` Swap-Before-DB-Commit + `.bak.npz` Rollback (`middleSpaceEngine.py`, `tests/testTd01AtomicRollback.py`)**:
  - `buildAndSaveMidLandSnapshot` backs up any existing `.npz` artifact to `.<stem>.bak.npz`, executes `os.replace(stagingPath, midlandArtifactPath)` **prior** to SQLite `midland_edges` + `activateAndBurnOldSnapshots`, rolls back `.bak.npz` (or unlinks newly created uncommitted files) if DB activation fails, and deletes `.staging.npz`/`.bak.npz` deterministically (`3/3` fault-injection tests).
- **`TD-02` `merged_rag` Negative-Control Baseline Specification**:
  - `merged_rag` evaluates uncentered cosine $s_{\text{merged}}(q, d) = \max(0, \mathrm{clip}(v_{2,d} \cdot q_{\text{raw}}, -1, 1))$ intentionally omitting `centerQueryVector`. In 5-way ablations, it serves strictly as an uncalibrated negative control sharing `MidLand` thresholds (`\theta_{\text{cross}} = 0.30`, `\theta_{S2} = 0.24`, `\theta_{\text{noise}} = 0.25`) and must not be deployed standalone without explicit re-centering/re-calibration.
