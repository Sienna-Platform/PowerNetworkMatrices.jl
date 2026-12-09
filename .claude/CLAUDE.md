# PowerNetworkMatrices.jl (PNM) — psy6 branch

The linear-algebra layer of the psy6 stack: Ybus, Incidence/Adjacency, BA/ABA, PTDF, LODF, lazy Virtual{PTDF,LODF,MODF}, contingency machinery (`ContingencySpec`, Woodbury updates), and **network reductions, which PNM owns exclusively**. Purely computational — the data model is PSY's. Layer 2; consumed by PowerFlows and PowerOperationsModels.

The shared Sienna rules load from the import below; the `sienna-dev` skill holds the cross-package
context; the `sienna-dev` and `sienna-reviewer` subagents implement and review.

@Sienna.md

## The ownership contract (defining psy6 fact)

**PNM owns network reductions.** Parallel branches between one bus pair are merged into an equivalent branch *before* PF/POM ever see them — never add dedupe bookkeeping downstream, and never let a consumer rebuild reduction state. Consumers get reduction state via:

  - `get_network_reduction_data(ybus)` → `NetworkReductionData`
  - map getters: `get_direct_branch_map`, `get_series_branch_map`, `get_bus_reduction_map`, …
  - reduced arcs source equivalent admittance/ratings from the `BranchesSeries`/`BranchesParallel`/`EquivalentBranch` aggregators; **aggregators return per-unit values on the system base** (`u"SU"`); consumers do not convert them.

**Aggregates dispatch on `AbstractReductionAggregate`** (`definitions.jl`), whose only subtypes are `AbstractBranchesParallel` (→ `BranchesParallel{T}`, `MixedBranchesParallel`) and `BranchesSeries`. It exists because aggregates subtype `PSY.ACTransmission`: without the intermediate layer they match blanket `::PSY.ACTransmission` methods written for a single physical branch — silently, whenever the blanket method returns a value instead of erroring (`common.jl` `_segment_has_single_pi` answering `true` unconditionally was exactly this). Rules:

  - Any method needing the reduction-aware `(segment, nr)` form dispatches on `AbstractReductionAggregate`, never on a `Union{...}` of the concrete types and never on an untyped parameter.
  - Adding a blanket `::PSY.ACTransmission` method? Check whether aggregates falling into it is correct. If not, add the `AbstractReductionAggregate` arm in the same commit.
  - Genuinely different algorithms stay per-type — parallel sums admittances, series sums impedances. Only collapse a pair whose bodies agree.
  - Unexported, like the concrete types; downstream uses `PNM.AbstractReductionAggregate`.

Degree-two chains are ordinary aggregates, not a separate structure:

  - Chains that resolve to the same *unordered* endpoint pair combine into one `BranchesParallel{BranchesSeries}` routed to `parallel_branch_map`, so traversal direction cannot split a sibling group across two arcs.
    A chain's endpoint pair is an ordered tuple and which way it is traversed depends on interior bus numbering, so siblings can present as `(A,B)` and `(B,A)`; keying them by the ordered pair either overwrote one sibling or let both reach the branch maps, and the old chain Ybus code assigned off-diagonals with `=` while accumulating diagonals with `+=`, so the second sibling silently replaced the first's `Y12`.
  - `BranchesSeries` carries its own `arc_key`, giving it an arc identity so it can either stand alone in `series_branch_map` or sit as a member of a `BranchesParallel`.
    Every method that reads that identity dispatches on `AbstractReductionAggregate`, and `_subset_two_port` resolves members with `nr`. `ybus_branch_entries` takes `nr` in every signature — the `nr`-less single-branch overload was deleted because it returned an impedance-correction-free π-model, silently disagreeing with the stamped Ybus.
  - A grouped chain is **not** in `series_branch_map`, so a series-map membership test is false for it and `BA_Matrix` takes its susceptance from the general `Y_ft`/`Y_tf` path rather than from components. Downstream code keyed on series-map membership misses these chains.
  - `_apply_reduction` writes every composite arc into `adjacency_data`.
    Without that, `AdjacencyMatrix(ybus)` reflected the pre-reduction graph — missing every arc the reduction created — while `IncidenceMatrix(ybus)` was correct, because it builds from `get_arc_axis(nr)`.
  - `arc_subnetwork_axis` is not patched incrementally. `_apply_reduction` rebuilds it from the final branch maps with `_make_arc_subnetwork_axis`, as the unreduced build does, so composite arcs reach it only through that rebuild.
    The old incremental patch kept pre-merge arc labels after a bus merge and stale arcs after a Ward reduction.
    `_validate_arc_subnetwork_axis` checks the island lists against `get_arc_axis(nr)`, and `_validate_arc_admittance_axis` checks that the arc axis of `arc_admittance_from_to` equals it too: `BA_Matrix` takes its columns from the arc-admittance matrices but its island arc lists from `arc_subnetwork_axis`.
  - `_apply_reduction` ends by calling `_validate_surviving_arc_keys(nr, bus_ax)`: every arc the reduction still exposes must have both endpoints on the reduced bus axis.
    An arc key stranded on an eliminated bus is invisible at the point of use — the arc axis and the branch maps stay internally consistent, so the reduction reports success and the failure surfaces later as a bare `KeyError` from whichever consumer first resolves arc endpoints (`IncidenceMatrix` is usually first), possibly several reductions downstream of the one that caused it.
    Keep this assertion at the end of any new apply path.

`RadialReduction` peels on a **live** degree, so one pass reaches the graph's 2-core.
A parent whose degree drops to one as its stubs are removed is re-enqueued and peeled in turn; peeling on the *static* degree left every such bus behind (a hub with three stubs and one core link survived as a radial leaf).
Two consequences: `final_arc_map` is built in a pass *after* the peel, keyed off `removed`, because under cascade a hub can absorb a stub and then be eliminated itself — and an arc losing both endpoints correctly gets no diagonal correction at all.
`_surviving_root!` resolves each removed bus to its surviving root with path compression; the per-step reduction-set merge it replaced was O(chain²) in time *and* memory (3.6 GB on a 20k path).

Known weak spots — do not extend them:

  - Reduction invariants (forward/reverse map sync) are never checked; islanding during radial reduction only `@warn`s (`radial_reduction.jl`, the `iszero(parent)` arm). New reduction code should validate loudly.
  - PF and POM currently iterate `NetworkReductionData` internal maps directly; prefer adding accessor API here over widening that reach.

## Transformers are circuits, not types

PSY replaced five concrete transformer types with two, and moved all series electrical data one level down. `Transformer2W`, `TapTransformer`, `PhaseShiftingTransformer` → **`TwoWindingTransformer`**; `Transformer3W`, `PhaseShiftingTransformer3W` → **`ThreeWindingTransformer`**. Those two names used to be abstract supertypes and are now concrete structs — old `<: TwoWindingTransformer` dispatch silently changes meaning rather than erroring.

Series data lives on **`PSY.TransformerCircuit <: DeviceParameter`** (not a `Component`): `available, arc, tap, α, r, x, control_objective, regulated_bus_number, control_limits, controlled_quantity_limits, number_of_tap_positions, rating, rating_b, rating_c, active_power_flow, reactive_power_flow, base_power, base_voltage_primary, base_voltage_secondary, base_value`. `winding_group_number` was removed — it duplicated `α`, which is the sole source of connection-group phase shift now.

  - 2W has one circuit (`PSY.get_circuit`); 3W has three (`get_primary_circuit`/`_secondary_`/`_tertiary_`) joining each terminal bus to `star_bus`. `PSY.get_circuits(t)` returns the tuple for either — **prefer it** over per-arity accessors so code works for both.
  - The transformer keeps only `name, magnetizing_shunt::Complex, shunt_location, services, ext, internal`. Shunt placement is an enum, not a convention: `TwoWindingTransformerShuntLocation` (`PRIMARY`/`SECONDARY`/`SPLIT` — SPLIT applies the **full** value on both sides, it does not halve it) and `ThreeWindingTransformerShuntLocation` (`PRIMARY`/`STAR`).
  - **Availability is derived**, not stored: `get_available(t) = any(get_available, get_circuits(t))`, and `set_available!(t, val)` cascades to every circuit — including ones that were individually out beforehand (PSS/E STAT semantics). Reading a transformer's availability and writing it back is therefore lossy.
  - `get_arc` exists for `TwoWindingTransformer` (delegating to its circuit) but **not** for `ThreeWindingTransformer` — it has three arcs. `get_from_bus`/`get_to_bus` inherit that limitation.
  - No `nothing`-sentinel confusion: 3W pairwise PSS/E fields (`r_12`,`x_12`,`r_23`,`x_23`,`r_31`,`x_31`,`base_power_12/23/31`) are legitimately `Union{Nothing,Float64}` and validated **all-or-none**. `base_power_13` was renamed `base_power_31`.

**PNM owns the series-impedance API; PSY has none.** `get_series_susceptance` has two public methods here: the blanket `ACTransmission` one (which also covers `TwoWindingTransformer`, `BranchesParallel`, and `BranchesSeries`) and the `ThreeWindingTransformerCircuit` arm. The per-type arithmetic lives in `_series_susceptance_raw` (`BranchAdmittance.jl`): the `ACTransmission` `1/x`, the tap-dividing `TransformerCircuit` leaf, delegating arms (`TwoWindingTransformer`, `ThreeWindingTransformerCircuit`), and the two aggregate reductions (`BranchesParallel.jl` sums, `BranchesSeries.jl` reciprocal-sums). There is no PSY fallback to defer to; a missing method is PNM's bug. The winding-group `get_α` derivations also went away — `get_α(circuit)` is now a plain stored field.

The `ThreeWindingTransformerCircuit` arm is load-bearing: the wrapper subtypes `PSY.ACTransmission`, not `PSY.TransformerCircuit`, so deleting it silently falls through to the **tap-free** blanket method rather than erroring.

`TransformerCircuit` carries its own units anchor in `base_value` (populated on `add_component!` via `set_units_setting!`, never serialized) and has hand-written `IS.serialize`/`IS.deserialize` that encode `arc` as a UUID. A circuit obtained from a detached transformer has `base_value === nothing` and its explicit-units getters will misbehave — build systems through `add_component!` before reading impedances.

**Orientation:** arc tuples are (from, to); `_subset_two_port` (`src/common.jl`) swaps the two-port of a member whose arc disagrees with the group frame. POM applies `get_ptdf_orientation_sign` in `area_interchange.jl` and `security_constrained_injectors.jl`. Orientation knowledge is scattered; when you change signs, check all three sites.

**Units in assembly:** Ybus assembly reads `u"SU"`. One exception: `get_equivalent_rating(::PSY.GenericArcImpedance)` (`src/BranchesSeries.jl`) reads `u"CU"`, because a detached Ward equivalent has no system base. Never change a unit argument here without a numeric regression test.

## Source layout

The PNM files below are in `PowerNetworkMatrices.jl/src/`, its tests in `PowerNetworkMatrices.jl/test/`, its manual in `PowerNetworkMatrices.jl/docs/`.

  - Core: `PowerNetworkMatrix.jl` (abstract `PowerNetworkMatrix{T} <: AbstractArray{T,2}`), `definitions.jl` (`ZERO_IMPEDANCE_X_EPSILON = 1e-6`, `MAX_CACHE_SIZE_MiB = 100`, `abstract type AbstractReductionAggregate`)
  - Matrices: `Ybus.jl`, `YbusACBranches.jl`, `ArcAdmittanceMatrix.jl`, `IncidenceMatrix.jl`, `AdjacencyMatrix.jl`, `BA_ABA_matrices.jl`, `ptdf_calculations.jl` (N_arcs×N_buses, transposed storage), `lodf_calculations.jl` (diagonal = −1.0), `virtual_{ptdf,lodf,modf}_calculations.jl`
  - Modification/contingency: `network_modification.jl`, `woodbury_kernel.jl` — **mainline in psy6**; POM's branch-side N-1 builds on `VirtualMODF`/`ContingencySpec`
  - Reductions: `NetworkReduction.jl`, `NetworkReductionData.jl`, `ReductionContainer.jl`, `reduction_helpers.jl`, `radial_reduction.jl`, `degree_two_reduction.jl`, `ward_reduction.jl`, `zero_impedance_branch_reduction.jl` (the spec) + `apply_zero_impedance_reduction.jl` (the merge), `BranchesParallel.jl`, `BranchesSeries.jl`, `ThreeWindingTransformerCircuit.jl`, `EquivalentBranch.jl`
  - Connectivity: `connectivity_checks.jl`, `subnetworks.jl`
  - PowerMatricesCore (`PowerMatricesCore.jl/src/`): `definitions.jl` (`AUTO_TOLERANCE_BUS_LIMIT = 2000`), `linalg_settings.jl`, `row_cache.jl` (LRU), `modf_definitions.jl` (`ArcModification`, `ShuntModification`, `ContingencySpec`, `WoodburyFactors`), `factor_core.jl`, `factor_file.jl`, `branch_map.jl`, `branch_reduction.jl`, `outage_tables.jl`, `woodbury_kernel.jl`, `virtual_workers.jl`, `KLUWrapper/` (internal), `AccelerateWrapper/` (macOS built-in), `../ext/MKLPardisoExt.jl` (x86_64 weakdep)

Exports live only in the main module file.

## Hard rules

  - **Never export or re-export any `KLUWrapper` symbol** (`KLULinSolveCache`, `solve!`, `klu_factorize`, …). Downstream reaches them qualified: `PowerNetworkMatrices.KLUWrapper.foo`.
  - **Per-arc PTDF/MODF KLU solve cost is inherent** — do not propose RHS batching; Sienna queries rows incrementally.
  - **Parallel KLU solves need one factorization per thread.** `worker_core` (`PowerMatricesCore.jl/src/virtual_workers.jl`) gives each worker its own KLU factorization, scratch and lock, so workers solve concurrently and match the parent bit for bit. One shared KLU cache is not safe for concurrent solves: its `solver_lock` serializes them. Apple Accelerate workers share the parent's factorization and lock and serialize, because concurrent AA calls have segfaulted.
  - Only Int64 KLU caches are built internally; the Int32 variants exist solely for PowerFlows' `J_INDEX_TYPE`. Any downstream cache-type Union must list both.
  - Contingency fixtures: to make a contingency merely *exist*, use `PSY.FixedForcedOutage(; outage_status=1.0)` + `add_supplemental_attribute!` — never fabricate `GeometricDistributionForcedOutage` stochastic parameters.

## Numerics gotchas (keep the regression tests green)

  - **AutoTolerance:** relative per-row drop `|x| < α·max|row|` with `α = clamp(safety·δ, 1e-6, 1e-2)`; the condition number κ is diagnostic only — never multiplied into the cutoff (κ-as-absolute-droptol was a real densification bug). The bus-count gate (`AUTO_TOLERANCE_BUS_LIMIT`) keeps small PSB cases exact; the dense path never sparsifies under AutoTolerance (an explicit Float64 `tol` still does).
  - **`min_x_eps` applies to every branch type, transformers included.** `equivalent_branch` substitutes it for `x` when `r == x == 0`; the value comes from `ZeroImpedanceBranchReduction`'s `minimum_retained_impedance` (`Ybus.jl` `_minimum_retained_impedance`), falling back to `ZERO_IMPEDANCE_X_EPSILON`. The transformer arms used to accept the kwarg and drop it, which mattered because `PSY.TransformerCircuit` **defaults `r = x = 0.0`** and validates zero silently (range `(-2, 4)`, action `warn`): the result was `1/(0+0im)` → NaN admittance, surfacing as Ybus assembly's `isfinite` guard throwing "non-finite Ybus entry". Do not reintroduce that by adding a transformer path that bypasses `_circuit_equivalent_branch`. ZIR **excludes transformer arcs**, so unlike a line — whose endpoints get merged — a transformer keeps the substituted reactance permanently; the warning text is dispatched on `_is_transformer` for that reason.
  - **Zero-impedance merge rule:** the merged bus is chosen by bus type only (REF > PV > PQ, the from-bus on a tie).
    Irreducible (pinned) buses and the buses of closed switches play no part in the choice.
    A branch included in `irreducible_components` and a switch passed as `Ybus(sys; closed_switches)` each keep their arc: the two ends never merge into one bus, and the merged ends are irreducible for the radial and degree-two reductions (`exempt_buses`, resolved through the merge map, as the Ward study-area checks also resolve them).
    A branch keeps its arc only when the build stamps it (`_in_ybus` with the build's `closed_switches`): an unavailable branch, or an open switch not passed as `closed_switches`, keeps nothing, so a jumper beside it merges as in a plain `Ybus(sys)`.
    `_build_ybus` takes the kept branches as components and applies that filter once, for the branches `irreducible_components` includes, the closed switches and VirtualMODF's outaged and monitored branches alike.
    `ReductionContainer` stores the kept arcs (`get_user_kept_arcs`, unexported: nothing outside PNM reads them), which also hold the terminal pairs of the HVDC lines `irreducible_components` includes, and the kept branch ids (`get_user_kept_branches`, exported for POM), VirtualMODF's protected branches included; the closed switches stay distinguishable through `get_closed_switches`.
    The merge visits zero-impedance arcs in sorted order, so which arc of a blocked ring or chain keeps its arc is reproducible.
    Every zero-impedance arc the merge skips stays an arc, whatever kept it (an included branch, a closed switch, an outaged or monitored branch, a switch closed by its status, or a jumper beside one of them).
    The ComplexF32 diagonal of each bus its ends merge into is summed in Float64 and narrowed once, after the merge (`_narrow_diagonal_once!`), and the build warns once with their number and the first ten arcs (`_warn_kept_zero_impedance_arcs`), so a large system gets one warning per build, not one per arc.
    A skip is logged at debug, naming the kept arc that blocks it, or the HVDC line when the blocking pair is an HVDC terminal pair.
    A two-terminal HVDC line included in `irreducible_components` keeps its two terminals apart the same way: its terminal pair is one of the kept arcs, so the jumper that would join them keeps its arc.
    A zero-impedance path joining the terminals of an available HVDC line that `irreducible_components` does not include throws `IS.DataFormatError`, as upstream psy6 does, naming the line and telling the user to include it in `irreducible_components` or fix the data; including both terminal buses does not include the line, and unavailable HVDC lines play no part.
    One `_MergeGuard` holds both kinds of pair, kept pairs first, and the lowest blocking index wins, so a kept pair that blocks the same join skips it instead of throwing.
    `VirtualMODF(sys)` keeps the arcs of outaged and monitored branches and adds their buses to the exempt buses after the merge, because the merge map decides which of them a Ward study area keeps; a branch the build does not stamp protects neither its arc nor its buses.
    `VirtualMODF(sys)` does not take `closed_switches`: switches enter its network by their own status, and passing the keyword throws an `ArgumentError` rather than reaching `Ybus` through `kwargs...`.
    A matrix restored from a factor file has an empty `ReductionContainer` configuration; consumers check `holds_components(core)` before reading it.
    `Ybus(sys, core)` rebuilds the Ybus a core was factorized from, with its recorded configuration and `get_applied_reductions`, and throws for a restored core, another system's core, an unknown closed switch or a different rebuilt bus set; POM rebuilds a prebuilt source's Ybus through it instead of reconstructing the configuration.
  - **Susceptance vs admittance islands:** branches with r>0, x=0 have b=0 and vanish from BA — the susceptance graph fragments more than the admittance graph → singular ABA.
    Zero-impedance reduction must resolve *both* endpoints to union-find roots before merging.
  - **Ybus asymmetry is legitimate** for phase-shifting circuits (`Y[i,j] = −y/t*`, `Y[j,i] = −y/t`) — don't "fix" it. Test with `PSY.is_phase_shifting(circuit)`, never a type check: the predicate is true when `α ≠ 0` **or** the control objective is one of the four active-power objectives, so a circuit with `α = 0` under active-power control is phase-shifting even though nothing about its angle says so. But ZIR column-merge asymmetry was a real DC-PF NaN bug; both directions have regression tests.
  - **Parallel groups mixing α with impedance angles have no single π** — recovery needs `|Y12| = |Y21|`, so `get_equivalent_physical_branch_parameters` throws by construction on e.g. a lossy PST beside a lossless line. Such a group is still *exactly* representable as several parallel π branches: `equivalent_partitions` / `arc_equivalent_branches` return one π per impedance-angle bucket, and the invariant is that their π-models sum back to `ybus_branch_entries(bp, nr)` (residuals land at ~1e-16). Uniform α — even with mixed R/X — still collapses to a single π, so the whole-group representability check must run *before* partitioning. A *series* chain containing such a group has no π representation at any count; that error is correct, not a gap.
  - **The recovered AC shift is not the DC α.** `imag(log(Y21/Y12))/2` equals `atan(Σbₘ sin αₘ / Σbₘ cos αₘ)` for a lossless group; the susceptance-weighted average `Σbₘαₘ/Σbₘ` that `arc_dc_phase_shift` returns is only its small-angle limit. For Line(x=.1) ∥ PST(x=.2, α=.15) the AC value is 0.04995825507139971 and the DC value is exactly 0.05. Never cross-use them as test oracles.
  - **Equivalent-parameter recovery runs in ComplexF64**, off `ybus_branch_entries`, not the `YBUS_ELTYPE`(=ComplexF32) `equivalent_ybus` cache — that downcast cost ~7e-8 relative and left the representability test only ~8 Float32 eps wide. The cache field and `populate_equivalent_ybus!` are live: `get_equivalent_physical_branch_parameters` (`src/common.jl`) populates and reads it. `_build_chain_ybus` still narrows series chains to F32 upstream of recovery.
  - **Anti-parallel branches cancel in value-based adjacency** (+1/−1 sums to 0) — `_resolve_antiparallel_adjacency!` / `_repair_merged_adjacency!` restore connectivity; keep them in any new adjacency path.
  - **A bus pair can carry more than one arc key, so never resolve one "the" entry for a pair.** Arc keys are the raw (from, to) tuple, so anti-parallel branches hold both `(a,b)` and `(b,a)` in the forward maps, while adjacency holds one entry per *pair*. A degree-two chain segment on such a pair therefore reads degree two and folds, and a single-entry probe folds one twin into the equivalent and strands the other on a bus that no longer exists — an orphan arc whose `y11` sits at the surviving endpoint as a fictitious shunt while the equivalent omits its admittance (measured `|Δdiagonal| = 83.7` pu on the EI case's bus 5711, surfacing as a bare `KeyError` from `IncidenceMatrix` under `[Radial, D2]`). `_get_branch_map_entries` returns *all* entries on the unordered pair across both forward maps and both orientations; a multi-entry segment becomes a `BranchesParallel` framed on the pair's principal key, and every key goes into `removed_arcs`. Orientation then resolves itself, because `_subset_two_port` transposes any member whose `get_arc_tuple` disagrees with the group frame. Pinned by `build_antiparallel_chain_segment_system` — the only reduction fixture with an anti-parallel pair, so a regression here is otherwise silent on the whole suite.
  - **3W circuits register through the merge-aware branch-map path.** `add_to_branch_maps!(::NetworkReductionData, ::PSY.ThreeWindingTransformer)` used to write each winding straight into `direct_branch_map[arc]`, silently overwriting anything already on that star-point arc (a `Line`, another winding, an existing group) and leaving a dangling `reverse_direct_branch_map` entry. It now delegates per circuit to the 3-arg `add_to_branch_maps!`, which promotes to a parallel group like any other branch. This was the 3W survival of the exact defect issue #231 described for 2W. A unique star bus does **not** make the collision unreachable — that is the natural objection and it is wrong: the colliding pair is two circuits of the *same* transformer, because `get_arc_tuple` remaps both endpoints through `reverse_bus_search_map`, so two windings share a key the moment a reduction merges two terminal buses (ZIR excludes transformer arcs as merge *triggers*, but a plain zero-impedance `Line` between two terminals is not one). Pinned by `"ZeroImpedanceBranchReduction: degenerate 3WT merge promotes windings to a parallel group"`; reverting to the bare assignment drops a winding and skews that arc's `Y12` by 50%, silently.
  - **3-winding transformer full outage isolates the star bus** → singular ABA; the pinv islanding path handles it. "Full" now means *all three circuits* de-energized — availability is per-circuit, so a partial outage (one or two circuits out) is a real intermediate state the old per-device flag could not express. AppleAccelerate LU silently factorizes singular matrices (garbage results) where KLU throws — prefer KLU whenever singularity is possible.
  - **DegreeTwoReduction `reduce_reactive_power_injectors` defaults `true`** — correct for DC, electrically wrong for AC (KeyError on `reverse_bus_search_map`; flows drift). AC consumers must pass `false`; PowerFlows throws `ConflictingInputsError` if not.
  - **MODF/reduction consistency:** outaged and monitored branches must survive the reduction, or queries silently return the base-case row. Universal survive-check: membership in `keys(get_bus_reduction_map(nrd))`.

## Commands

```sh
# PNM: run from PowerNetworkMatrices.jl/
julia --project=test -e 'using Pkg; Pkg.instantiate()'                         # once per clone
julia --project=test test/runtests.jl                                          # full suite (ParallelTestRunner)
julia --project=test test/runtests.jl test_ptdf                                # FILE-name filter (startswith)
julia --project=test test/runtests.jl --list                                   # list discoverable tests
julia --project=test test/runtests.jl --jobs=4                                 # cap parallelism
julia --project=docs docs/make.jl                                              # docs must build clean
# Core: run from PowerMatricesCore.jl/
julia --project=test test/runtests.jl                                          # core suite
# Both packages: run from the repository root
julia --project=scripts/formatter -e 'include("scripts/formatter/formatter_code.jl")'
```

Compile-check, from `PowerNetworkMatrices.jl/`: `julia --project=test -e 'using PowerNetworkMatrices'`.

**Never `Pkg.develop` into an environment carrying `[sources]` git pins.** It re-resolves and pulls a mismatched PSY/IS pair — the psy6 envs pin `PowerSystems#psy6` (5.10.0) and `InfrastructureSystems#IS4`, and `develop` swaps in a registry PSY that fails to precompile against IS4. `test/Project.toml` already pins what it needs; plain `Pkg.instantiate()` is the whole setup step.

**Run `docs/make.jl` before you finish.** Treat a docs failure like a test failure, and fix `missing_docs` by registering the docstring in `@autodocs`/`@docs`, never by silencing with `warnonly`.

`docs/Project.toml` carries its own `[sources]`, mirroring `test/Project.toml`. It must: the CI workflow runs `Pkg.develop(PackageSpec(path="PowerNetworkMatrices.jl"))`, and **`[sources]` is not inherited from a dev'd dependency**, so the root pins never reach the docs environment. Without them it resolves registry PowerSystems against `InfrastructureSystems#IS4` and dies precompiling with `UndefVarError: SystemUnitsSettings`. `[sources]` entries also require a matching `[deps]` entry, which is why IS and PowerFlowFileParser are listed there despite not being imported by the docs.

Two ref rules, both learned from a red gate:

  - **`public.md` renders private docstrings too.** `@autodocs Public = true` leaves `Private` at its default `true`, so *every* PNM docstring is rendered and every `@ref` in it is validated — being unexported is no shield.
  - **Cross-package `@ref` does not resolve.** `[`PSY.Foo`](@ref)` fails: Documenter looks in `Main`. `DocumenterInterLinks` maps PowerSystems' *stable* docs, which predate the psy6 transformer types, so `@extref` fails too. Use plain backticks for any PSY name.

A docstring that is silently detached (see below) hides its own broken refs. Attaching one makes them resolve for the first time — audit its refs in the same edit.

**A comment between a docstring and its definition silently detaches the docstring** — Julia does not bridge it, and you get no warning; the symbol just reports "No documentation found". This bit `equivalent_branch`, whose docstring sat above an intervening comment and was dead text for its whole life. Put explanatory comments *above* the docstring, and verify with `@doc PNM.f`.

Runner notes: every top-level `test_*.jl` runs in its **own worker process** (ParallelTestRunner/Malt), so nothing is shared between files — a helper defined in one test file is invisible to every other. Shared fixtures belong in `test/testing_data.jl`; shared imports and consts in `test/includes.jl`, which is evaluated into each worker's sandbox module before the file body. Filters match **file names** (`startswith`), not testset names, and `--list` prints exactly what is discoverable, so a typo yields "no tests" rather than a misleading 0-pass green. `@test_logs` is fine again — the old "use a custom `AbstractLogger` instead" rule existed because ReTest could not `record` its failure, and six files already use it; `test_modf_reduction_consistency.jl` keeps `_CollectLogs` because it asserts with an ordinary predicate over the captured records, not because `@test_logs` is banned. Each worker calls `Random.seed!(1)` on the **global** stream before the file body, so a test that draws from the global RNG without seeding it is no longer reproducible from the serial ordering — pass an explicit `MersenneTwister`, as `test_auto_tolerance.jl` and `test_virtual_modf.jl` do. A test that builds a PSB system with `force_build` must also pass `skip_serialization = true`, or it rewrites the shared `data/serialized_system/` bundle while other workers are reading it. `runtests.jl` drops to `--jobs=1` when that cache is empty, because a cold cache makes every worker miss `is_serialized` and race to write the same bundle directory. The formatter also walks `docs/` and `.claude/` with `format_markdown=true` and **aborts the whole run** on the first unparseable markdown file, silently skipping `src/`. `.superpowers/`, `docs/superpowers/`, and `.claude/plans/` are excluded from the walk for exactly this reason — if a new plan-doc location outside those three trips it, add it to `formatter_code.jl`'s `ignore` list rather than reformatting the doc to satisfy the parser.

## Test fixtures for reductions

`c_sys5`/`c_sys14` reduce **nothing** (empty series/parallel maps) — a passing reduction test on them proves nothing. Use `case10_radial_series_reductions` (real series arcs and a 3W transformer; no forecasts, so build `NetworkReductionData` directly for white-box tests) or matpower RTS/case24. If a PSB-cached system misbehaves after upstream changes, `force_build=true` / clear `data/serialized_system/`.

`c_sys14` is still the right base for *zero-impedance* fixtures — zero out an existing branch's `r`/`x` with `set_r!`/`set_x!` rather than constructing one, since a detached component cannot resolve the system base.

## Downstream blast radius

PowerFlows and POM consume matrices, reduction maps (`arc_ax`, `reverse_bus_search_map`, `get_arc_tuple`), and KLU caches; changes there break them — sometimes latently (past examples: PSS/E exporter `get_lcc_names` KeyError, fixed-admittance KeyError surfaced only after a PF pin). After a PNM change, run the PF suite and at least the POM network-constructor tests.
