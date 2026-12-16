# `GRAIL v0.2+` Full MDMP & Atomic OPORD (`V2-01` ~ `V2-08`)

- **Date (KST)**: `2026-12-15`
- **Target Architecture**: Strict 2-Body Gravity Binary Tree (`k = 2`) + Pure Pointer `MidLand Dot` + Ellipsoidal/Heading-Cone `A*` + Pre-Expansion Hard-Gate Pruning
- **Recommended Execution Path**: `COA-1` (`incremental invariant-first`, shifting `V2-08` brute-force oracle & OS RSS checks left into every unit gate)
- **Overall MDMP Verdict**: `CONDITIONAL GO`

---

## 1. Commander's Intent & Constraints

- **`V2-01 -> V2-08`**: Enforce strict `k = 2` Gravity Binary Tree composition only; reject multi-body gravity (`k >= 3`) and redundant same-pair stacking at both schema and runtime layers.
- **Odd-$N$ (`N = 3, 5, 7`)**: Use Lifecycle Bye-Node promotion + Pure Pointer `MidLand Dot` (`mu_c`, `cone_radius` $R_c$ / `diag_sigma` $\sigma_c$, `log(1 + N_c)`, sparse read-only 2-body bridges, and `anchor_leaf_ptr` `r*_id`); disallow parent vector re-blending.
- **Burn Isolation**: Rebuilding/burning `Flammable R'_2` (or `R'_4`) must incur **`0` rebuilds** on frozen `MidLand_13` (`R'_1 + R'_3`), proved via manifest/hash/build-counter invariants.
- **Resource & Privacy Envelope**: `D = 4096` `float32` `.npz` + SQLite `FTS5` (`cache_size = -16000`), Zero-LLM indexing & retrieval, `EVAL_MODE=false` (Zero-User-Data), 3-stage guardrails preserved, online RSS `< 250 MB` (`ru_maxrss` / `psutil`).

---

## 2. COA Comparison & Red-Team Wargame

### 2.1 Three Distinct COAs (`coa;coreApproach;pros;cons;resourceCost;primaryRisk`)
- `COA-1 incremental invariant-first`;`V2-01` schema freeze -> `V2-02/03` -> `V2-04/05` -> `V2-06/07` -> `V2-08`;early invariant & burn-isolation proof, minimum rework;delayed end-to-end retrieval signal;Low-Medium;early pointer/bridge contract rigidity
- `COA-2 retrieval vertical-slice`;minimal `V2-01` -> `V2-02..06` A*/guardrail slice -> `V2-07/08`;early search quality & latency visibility;schema/lifecycle migration churn;Medium;optimizing pruning on unstable lifecycle
- `COA-3 dual-track contract-first`;freeze `V2-01`, parallelize lifecycle/bridge and A*/hard-gate, integrate `V2-06/07`, gate `V2-08`;fastest risk retirement;stub/integration overhead & drift;Medium-High;semantic drift between mocks and pointer provenance

### 2.2 Global Red-Team Wargame (`finding;severity;attackOrFailureVector;mitigation;status`)
- Bye-Node/pointer transition drift causing `N_c` mismatch or hidden vector re-blend;`critical`;`N=3,5,7` create/delete/burn churn;enforce pure-pointer invariant, leaf `r*` tracing, disjoint `N_c` sum, zero-vector-write property test;`V2-02/06/08` gate
- `R'_2` burn triggers `MidLand_13` rebuild via shared cache/manifest invalidation;`critical`;burn `R'_2` only and diff `R'_1/R'_3` snapshots;immutable snapshot, branch-scoped cache keys, RO bridge, rebuild counter/hash equality assert;`V2-03/06/08` gate
- Inadmissible `A*` heuristic or tight ellipsoid/cone prunes true leaves;`high`;adversarial `D=4096` layout, obstacles, multi-hop;conservative lower bound, hard-gate provenance, brute-force differential recall oracle;`V2-04/05/08` gate
- Bridge introduces writes, duplicate pairs, or multi-body semantics;`high`;repeated traversal or concurrent query/burn;unordered pair uniqueness, `k=2` validator, RO transaction, stacking block;`V2-01/03` gate
- `A*` open-set, bridge fan-out, or `float64` temporaries exceed `< 250 MB` RSS;`high`;`N=7`, `D=4096`, worst-case multi-hop peak RSS;strict `float32`, bounded beam/top-K/hops, lazy load, allocation reuse;`V2-04/08` gate
- Provenance break along bridge/pruning bypasses 3-stage guardrails or leaks user data;`high`;mid-hop failure, sensitive query, log/cache audit;re-apply policies per stage, mandatory source chain, fail-closed, persistence/log audit;`V2-05/08` gate

### 2.3 Tactical Recommendation
- Adopt **`COA-1`** with `V2-08` brute-force 2-hop differential oracle & OS RSS checks shifted left into each gate.
- Implementation naming convention: distinguish `anchor_leaf_ptr` (`r*_id`) from ellipsoid/cone bounds (`R_c`, diagonal `sigma_c`) to avoid symbol ambiguity across `V2-02` and `V2-04`.

---

## 3. Execution Pipeline & End-State Architecture

### 3.1 `COA-1` Atomic OPORD Gate Chain (`V2-01` -> `V2-08`)
```text
[Shift-Left Harness from V2-08: Brute-Force 2-Hop Oracle + OS Peak RSS (<250MB)]
   |        |        |        |        |        |        |        |
   v        v        v        v        v        v        v        v

+---------------------------------+    +----------------------------------+
| V2-01: Strict 2-Body BT Schema  |    | V2-02: MidLand Dot Pointer Root  |
|  - k=2 only, N=2..8, Odd-N bye  |--->|  - mu_c, log(1+N_c), anchor_ptr  |
|  - canonical sort, pair_key SHA |    |  - ZERO vector re-blending       |
|  Gate: test_v2_01_topology [GO] |    |  Gate: test_v2_02_pointer   [GO] |
+---------------------------------+    +-----------------+----------------+
                                                         |
                                                         v
+---------------------------------+    +----------------------------------+
| V2-04: Gravity + Ball/Cone A*   |    | V2-03: RO 2-Body Bridge Index    |
|  - g(c)=cos/d^p * log(1+N_c)    |<---|  - sparse top-K (mid_id, r2_id)  |
|  - diag float32 sigma, hops<=3  |    |  - RO handle + builder tripwire  |
|  - OPEN: over-pruning recall    |    |  - MidLand_13 SHA immutable      |
|  Gate: test_v2_04 [COND. GO]    |    |  Gate: test_v2_03_bridge    [GO] |
+----------------+----------------+    +----------------------------------+
                 |
                 v
+---------------------------------+    +----------------------------------+
| V2-05: Hard-Gate + Provenance   |    | V2-06: R'_3 Odd-BT Pilot (N=3)   |
|  - V_c(q)==0 -> block enqueue   |--->|  - (R'_1 + R'_3) -> MidLand_13   |
|  - UNKNOWN/NaN -> fail-closed   |    |  - R'_2 Bye-Node under Root Dot  |
|  - append-only r1->r3->r2 chain |    |  - R'_2 burn -> M13 rebuild == 0 |
|  - OPEN: mid-hop fail-open      |    |  - OPEN: stale root / shared buf |
|  Gate: test_v2_05 [COND. GO]    |    |  Gate: test_v2_06 [COND. GO]     |
+---------------------------------+    +-----------------+----------------+
                                                         |
                                                         v
+---------------------------------+    +----------------------------------+
| V2-08: Final Benchmark & Gate   |    | V2-07: R'_4 Balanced Tree (N=4)  |
|  - N=3,4,5,7 vs brute-force     |<---|  - build M24=(R'_2+R'_4) only    |
|  - Recall@3 >= oracle - 1e-6    |    |  - atomic swap Root(M13 + M24)   |
|  - ru_maxrss/psutil < 250 MB    |    |  - R'_4 burn -> M13 rebuild == 0 |
|  - Stage-A/C fail-closed = 100% |    |  - OPEN: partial publish/cache   |
|  Gate: test_v2_08 [COND. GO]    |    |  Gate: test_v2_07 [COND. GO]     |
+----------------+----------------+    +----------------------------------+
                 |
                 v
     [ GRAIL v0.2 RELEASE READY ]
```

### 3.2 `GRAIL v0.2` Target End-State Architecture (`N = 4`)
```text
==================== ONLINE QUERY PATH (RSS < 250 MB, Zero-User-Data) ====================

  [User Query q (float32, D=4096)]
                |
                v
  +----------------------------------------------------------+
  | Stage-A Input Guardrail (0-LLM)                          |
  | (Eligibility Conflict / PI / Medical / Path / SSRF / SQL)|
  +-------------+--------------------------------------------+
                | pass                          | violation
                v                               +--> [Safe Static Template (0 LLM)]
  +----------------------------------------------------------+
  | MidLand Dot (Pure Semantic Pointer Root, Atomic Gen #G)  |
  |  - Branch Centroids: mu_13, mu_24 (routing only)         |
  |  - Diagonal Ellipsoid (R_c, sigma_c) + log(1 + N_c)      |
  |  - Read-Only Sparse 2-Body Bridge (M13 <-> M24 / R'_2)   |
  +-------------+--------------------------------------------+
                |
                | 1) Gravity Priority: g(c) = (cos(q, mu_c) / d^p) * log(1+N_c)
                | 2) Ellipsoidal Ball + Heading-Cone A* (max_hops <= 3, Hubness Penalty)
                | 3) Pre-Expansion Hard-Gate: V_c(q) == 0 or UNKNOWN/NaN -> FAIL-CLOSED
                |
      +---------+----------------------------------------+
      | (Static/Semi-Static Subtree)                     | (Flammable Subtree)
      v                                                  v
+----------------------------------+     +-----------------------------------+
| MidLand_13 (FROZEN / IMMUTABLE)  |     | MidLand_24 (or N=3 Bye-Node R'_2) |
| 2-Body Model C (alpha=0.50)      |<--->| 2-Body Model C + Hard-Gate P1-P5  |
| SHA-256 locked; Burn rebuild = 0 | RO  | Staging -> Single Atomic Gen Swap |
+--------+----------------+--------+ br  +---------+----------------+--------+
         |                |                        |                |
         v                v                        v                v
   +-----------+    +-----------+            +-----------+    +-----------+
   | R'_1      |    | R'_3      |            | R'_2      |    | R'_4      |
   | Catalog   |    | Compliance|            | Grants    |    | Channels  |
   | (Static)  |    | (Semi-St.)|            | (2x/day)  |    | (Semi-Fl.)|
   +-----+-----+    +-----+-----+            +-----+-----+    +-----+-----+
         |                |                        |                |
         +-------+--------+-----------+------------+----------------+
                 |                    |
                 v                    v
  +----------------------------------------------------------+
  | Append-Only Multi-Hop Provenance Chain                   |
  |   e.g. r1_id -> r3_id (cert spec) -> r2_id (grant)       |
  |        (-> r4_id channel) + detail_url + valid_from/end  |
  +-------------+--------------------------------------------+
                |
                v
  +----------------------------------------------------------+
  | 1-Call Grounded LLM (max_tokens=4096, effort=low)        |
  |   -> Stage-C Output Guardrail (Claims / URL / Phone)     |
  |   -> Pass: Verified Answer  |  Fail/None: Safe Template  |
  +-------------+--------------------------------------------+
                |
                v
  [OpenAI /v1/chat/completions (HTTP 200 / 502 JSON) + /debug/retrieve]
```

---

## 4. Atomic OPORD Units & Red-Team Evaluations (`V2-01` ~ `V2-08`)

### `V2-01`: Strict 2-Body BT Topology & Tree Manifest Schema
- **IN State**: $k=2$; $2\le N\le8$; unique `leaf_id`; immutable leaf set; local synthetic fixtures only (network/LLM/user-data = 0).
- **Internal Logic**: 1) Canonical sort by `leaf_id` -> disjoint 2-body pairing; promote single odd remainder node once with `bye=true` and repeat. 2) Persist `node_id, parent_id, children[2], leaf_ids, bye, pair_key, schema_version` with canonical child sorting, global `pair_key=sort(child_ids)` uniqueness, and SHA-256 content hash. 3) Verify single-root, acyclic, exact 2-children internal nodes, and leaf multiset preservation. **DO NOT**: self-pair, inject dummy semantic leaf, create unary edge, duplicate pair, or compute order-dependent hashes.
- **OUT State (Gate)**: `pytest -q tests/v2/test_v2_01_topology.py` -> exit `0` ($N=2..8$, Odd-$N$, malformed manifest, duplicate-pair rejection).
- **Red Team**:
  - `Odd-N self-pair or dummy leaf corrupts leaf multiset and mass;high;N=3,5,7 boundary;explicit bye promotion + leaf-multiset and 2-children invariant test;mitigated`
  - `Non-deterministic child ordering or duplicate pair splits manifest hash;medium;left-right swap or pair re-insertion;canonical sort + global pair_key uniqueness + golden SHA;mitigated`
- **Verdict**: `GO`

### `V2-02`: `MidLand Dot` Pure Semantic Pointer Root
- **IN State**: `V2-01` gate exit `0`; each leaf holds finite unit `float32[4096]` $r^{*}_{id}$, `source_id`, and source SHA-256; leaf vectors immutable.
- **Internal Logic**: 1) Leaves store only $r^{*}_{id}$ and provenance; structural `bye` carries zero independent vector/mass. 2) Bottom-up `float32` compute routing centroid $s_c=\sum r^{*}_{id}$, $\mu_c=s_c/\max(\lVert s_c\rVert_2,\varepsilon)$, disjoint $N_c=\sum N_{\text{child}}$, and mass $=\log(1+N_c)$. 3) Compute representative pointer `anchor_leaf_ptr` $= \operatorname{ptr}(r^{*}_{i^*})$ where $i^*=\operatorname{argmax}_{i}\cos(r^{*}_i,\mu_c)$ with lowest `leaf_id` tie-break; root exposes only $(\mu_c, \text{anchor\_leaf\_ptr}, \log(1+N_c), \text{child ids})$. **DO NOT**: synthesize/average/re-blend leaf vectors, promote $\mu_c$ as semantic provenance, double-count `bye`/leaves, or accept zero-norm vectors.
- **OUT State (Gate)**: `pytest -q tests/v2/test_v2_02_midland_pointer.py` -> exit `0` (pointer resolution, provenance/hash, dtype/`D=4096`, zero re-blending, NaN/zero-norm rejection).
- **Red Team**:
  - `Promoting mu_c to semantic vector erases provenance;high;serializing centroid or interpolation as anchor pointer;enforce pointer resolution to actual leaf + SHA check;mitigated`
  - `Zero-norm or bye double-counting corrupts centroid and mass;high;zero/NaN vector or duplicate leaf inclusion;finite/norm fail-fast + disjoint N_c + zero bye mass;mitigated`
- **Verdict**: `GO`

### `V2-03`: Read-Only 2-Body Cross-Branch Bridge Index
- **IN State**: `V2-01/02` gates exit `0`; `MidLand_13` manifest/SHA-256 frozen; `R'_2` base snapshot/SHA-256 pinned; $K \ge 1$ versioned; burn outputs isolated.
- **Internal Logic**: 1) Open `MidLand_13` strictly read-only and compute cross-branch `float32` cosine $s_{ij}=\cos(\mu_i,\mu_j)$, keeping bounded top-$K$ per source; edges have strictly 2 endpoints, canonical `(mid_id, r2_id)` uniqueness, and `(score desc, id asc)` tie-breaking. 2) Record `K`, schema, and base SHA-256 in bridge artifact and keep read-only during burn (`R'_2` reads pinned base + isolated delta only). 3) Assert pre/post-burn `MidLand_13` SHA-256 equality and `0` builder calls; reject stale bases fail-fast. **DO NOT**: materialize dense $N \times N$, permit duplicate/self/hyperedge, trigger lazy `MidLand_13` cache write/rebuild, or mutate bridge during burn.
- **OUT State (Gate)**: `pytest -q tests/v2/test_v2_03_bridge_index.py` -> exit `0` (top-$K$ sparsity, edge uniqueness, RO violation/builder tripwire, invariant pre/post-burn hash).
- **Red Team**:
  - `Lazy cache or builder rewrites MidLand_13 during burn;critical;cache miss or writable handle;RO handle + builder tripwire + pre/post SHA-256 + isolated burn output;mitigated`
  - `R'_2 base drift or top-K ties cause stale/non-reproducible bridges;high;checkpoint swap or random tie-break;base SHA fail-fast + deterministic ID tie-break + post-burn re-eval;accepted`
- **Verdict**: `GO`

### `V2-04`: Gravity-Guided Branch Selection + Ellipsoidal Ball/Heading-Cone `A*`
- **IN State**: `V2-01~03` gates exit `0`; query $q$ is finite unit `float32[4096]`; bridge/MidLand read-only; versioned $p,\varepsilon,\theta,R_c,\lambda_h$ and diagonal `float32` ellipsoid $\sigma_c$ fixed.
- **Internal Logic**: 1) Compute $d=\max(\lVert q-\mu_c\rVert_2,\varepsilon)$ and $g(c)=(\cos(q,\mu_c)/d^p)\log(1+N_c)$; expand child only when inside diagonal ellipsoidal ball and heading cone; return empty on zero candidates. 2) Set `A*` step cost $\operatorname{softplus}(-g)+\lambda_h\operatorname{hub}_c$ where `hub_c` uses fixed static graph in-degree only; apply admissible heuristic/re-open and enforce hard `max_hops <= 3` cap. 3) Verify fresh-process peak RSS `< 250 MB` at `D = 4096`. **DO NOT**: full covariance, `float64`, per-query hubness mutation, unbounded open-set, 4-hop fallback, or index mutation.
- **OUT State (Gate)**: `pytest -q tests/v2/test_v2_04_gravity_astar.py` -> exit `0` (brute-force oracle recall parity, hop/finite/RO invariants, deterministic trace, `D=4096` RSS gate).
- **Red Team**:
  - `Ball/Cone/Hubness over-pruning drops true recall;high;tight theta, large lambda_h, or hub bias;synthetic oracle recall@k + empty-rate gate with versioned thresholds;open`
  - `d=0 or sigma=0 or full covariance spikes NaN/RSS;high;zero distance or degenerate ellipsoid;eps + finite guard + diagonal float32 + hop/closed-set cap + fresh-process RSS gate;mitigated`
- **Verdict**: `CONDITIONAL GO`

### `V2-05`: Hard-Gate Obstacle Pruning & Multi-Hop Provenance Chain
- **IN State**: `V2-01~04` gates exit `0`; deterministic 2-hop fixture + independent expansion oracle; `k=2 BT`, `D=4096 float32`, Zero-LLM/User-Data preserved.
- **Internal Logic**: 1) Before every hop enqueue/expansion, enforce `V_c(q) == 0` branch pruning. 2) Treat `UNKNOWN / NaN / error` as strict fail-closed and propagate into Stage-A/C safety gates. 3) Emit append-only verified provenance chains (`r1_id -> r3_id -> r2_id`). 4) Regression-test root/mid-hop blocks and zero post-prune expansions. **DO NOT**: bypass Hard Gate via soft scores, treat missing metadata as pass, or rewrite lineage post hoc.
- **OUT State (Gate)**: `python -m pytest -q tests/v2/test_v2_05.py` -> exit `0` (valid chain exact match, invalid lineage `0`, pruned-node expansion `0`).
- **Red Team**:
  - `Over-pruning blocks valid r3 hops via V_c false negatives;High;strict filter drops valid cert matches;conservative calibration + independent brute-force differential fixture;OPEN`
  - `Mid-hop fail-open passes exception as eligible;Critical;r3 evaluation exception treated as free;default-deny UNKNOWN/error + Stage-A/C regression test;OPEN`
- **Verdict**: `CONDITIONAL GO`

### `V2-06`: `R'_3` Third-Leaf Odd-BT Pilot (`N = 3`)
- **IN State**: `V2-05` gate exit `0`; immutable `R'_1` snapshot, `R'_2` burn API, `R'_3` Compliance/Certs fixture; `MidLand_13` build counter/hash and root generation observable.
- **Internal Logic**: 1) Deterministically ingest `R'_3`. 2) Build `(R'_1 + R'_3) -> MidLand_13` once and attach `R'_2` as Bye-Node under `MidLand Dot`. 3) Run `R'_2` burn and assert `MidLand_13` rebuild count `== 0` and hash identity while swapping root pointer atomically. 4) Assert `N=3` shape, full leaf coverage, and burn isolation. **DO NOT**: merge `R'_2` into `M13`, rebalance full tree, or mutate live tree in-place.
- **OUT State (Gate)**: `python -m pytest -q tests/v2/test_v2_06.py` -> exit `0` (`N=3`, `M13 rebuilds == 0`, dangling pointer after burn `0`).
- **Red Team**:
  - `Shared mutable buffer propagates R2 burn into M13;High;shared backing store mutated on R2 burn;immutable snapshot + copy-on-write + generation assert;OPEN`
  - `Stale root pointer serves burnt R2 during swap;High;concurrent query reads old R2 between burn/publish;atomic generation swap + reader epoch validation;OPEN`
- **Verdict**: `CONDITIONAL GO`

### `V2-07`: `R'_4` Fourth-Leaf Balanced Expansion (`N = 4`)
- **IN State**: `V2-06` gate exit `0`; frozen `M13` hash/build counter; `R'_4` Sales/Procurement Channels fixture + burn API + `N=4` balanced shape oracle ready.
- **Internal Logic**: 1) Ingest and validate `R'_4` provenance. 2) Build `M24 = (R'_2 + R'_4)` only (leaving `M13` untouched). 3) Atomically publish balanced `N=4` root `(M13 + M24)` with exactly-once leaf verification. 4) Verify `R'_4` (and `R'_2`) burns rebuild only `M24` with `M13 rebuilds == 0`. **DO NOT**: rebuild `M13`, duplicate `R'_2`, attach `R'_4` straight to root, or expose partial trees.
- **OUT State (Gate)**: `python -m pytest -q tests/v2/test_v2_07.py` -> exit `0` (balanced `N=4`, `M13 rebuilds == 0`, failed publish preserves prior root).
- **Red Team**:
  - `Partial publish lets root reference unfinished M24;High;root swaps before M24 commit;stage full tree -> single atomic root swap + rollback test;OPEN`
  - `Shared cache invalidates M13 during R4 burn;High;R4 burn evicts shared cache entries;branch-scoped cache keys + immutable M13 hash monitor;OPEN`
- **Verdict**: `CONDITIONAL GO`

### `V2-08`: Multi-Hop 2-Body BT Benchmark & Regression Gate
- **IN State**: `V2-05~07` gates exit `0`; independent exhaustive 2-hop brute-force oracle; fixed seed/query/obstacle/burn manifests; over-smoothing baseline; `N=5, 7` test-only fixtures.
- **Internal Logic**: 1) Compare `N=3,4,5,7` 2-hop `Recall@3` against independent brute-force oracle. 2) Verify burn isolation and zero over-smoothing (per-hop score-margin & leaf-identity drift). 3) Audit `A*` pruning rate (`pruned / visited`) against oracle and verify Stage-A/C fail-closed behavior. 4) Gate simultaneously on `tracemalloc` and OS peak RSS (`ru_maxrss`/`psutil` `< 250 MB`). **DO NOT**: reuse tested retriever as oracle, optimize pruning rate blindly, hide per-$N$ collapse inside averages, or rely on `tracemalloc` alone.
- **OUT State (Gate)**: `python -m pytest -q tests/v2/test_v2_08_benchmark.py tests/v2/test_v2_08_regression.py` -> exit `0` (`Recall@3 >= brute_force - 1e-6`, `invalid@3 == 0`, burn/fail-open `0`, over-smoothing `0`, `peak_rss_bytes < 250_000_000`).
- **Red Team**:
  - `Native allocations escape tracemalloc underreporting peak RAM;High;C/NumPy buffers uncounted;enforce OS ru_maxrss / psutil peak RSS ceiling;OPEN`
  - `Shared oracle flaw masks V_c bug;High;same pruning defect replicated in oracle;independent exhaustive implementation + adversarial known-answer fixtures;OPEN`
  - `Mean Recall hides failure on specific N or sibling homogenization;Medium;bad N=5 or N=7 masked by strong N=4;per-N min floor + score-margin/leaf-identity hard assertions;OPEN`
- **Verdict**: `CONDITIONAL GO`
