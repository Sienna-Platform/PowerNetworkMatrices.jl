## Core Matrix Types

### Incidence Matrix ([`IncidenceMatrix`](@ref))

The incidence matrix $A$ represents the bus-arc connectivity of the network, showing which arcs connect to which buses. It's a fundamental building block for other matrices.

**Properties:**

  - Rectangular matrix (arcs × buses)
  - Values indicate connection direction (+1 for "from" bus, -1 for "to" bus, or 0)
  - Rows are indexed by arc tuples `(from_bus_number, to_bus_number)`
  - Columns are indexed by bus numbers

**Purpose:**
The incidence matrix captures pure network topology without electrical parameters, making it useful for graph-theoretic analysis.

### Adjacency Matrix ([`AdjacencyMatrix`](@ref))

The adjacency matrix represents the directed connectivity between buses, showing which buses are connected to each other. It's a fundamental building block for other matrices.

**Properties:**

  - Square matrix (buses × buses)
  - Values indicate connection direction (+1 for "from" bus, -1 for "to" bus, or 0)
  - Sparsity pattern matches the bus admittance matrix.

**Purpose:**
The adjacency matrix captures pure network topology without electrical parameters, making it useful for graph-theoretic analysis.

### Bus Admittance Matrix ([`Ybus`](@ref))

The bus admittance matrix combines network topology with electrical parameters (impedance/admittance).

**Properties:**

  - Square matrix (buses × buses)
  - Diagonal elements are self-admittances
  - Off-diagonal elements are mutual admittances
  - Symmetric for passive networks
  - Both dimensions are indexed by bus numbers

**Purpose:**
Forms the basis for power flow calculations and relates bus voltages to injected currents.

**Note:**
The [`ArcAdmittanceMatrix`](@ref) is a rectangular matrix (arcs x buses) consisting of the off diagonal entries of the [`Ybus`](@ref). These matrices are useful when computing line flows from bus voltages and can be optionally created when building the [`Ybus`](@ref).

### BA Matrix ([`BA_Matrix`](@ref))

The BA matrix represents the arc-bus incidence matrix weighted by arc susceptances.

**Purpose:**
Serves as an intermediate calculation in deriving ABA, PTDF and LODF matrices.

### ABA Matrix ([`ABA_Matrix`](@ref))

The ABA matrix is derived from $A \cdot B \cdot A^T$ where $A$ is the incidence matrix and $B$ contains branch admittances.

**Purpose:**
Serves as an intermediate calculation in deriving PTDF and LODF matrices.

## Sensitivity Matrices

### Power Transfer Distribution Factors ([`PTDF`](@ref))

PTDF matrices answer the question: "If I inject 1 MW at bus $i$ and withdraw 1 MW at bus $j$, how much does the flow on branch $k$ change?"

**Key Characteristics:**

  - Linearized approximation of power flow
  - Valid for small perturbations around operating point
  - Fast to compute and evaluate
  - Widely used in market operations and security analysis
  - Rows are indexed by arc tuples `(from_bus, to_bus)`, columns by bus numbers

**Note:**
See [`VirtualPTDF`](@ref) for cases where it is not possible to compute or store the full PTDF matrix.

### Line Outage Distribution Factors ([`LODF`](@ref))

LODF matrices answer: "If branch $m$ fails, how much does the flow redistribute to branch $k$?"

**Key Characteristics:**

  - Predicts post-contingency flows
  - Essential for N-1 security analysis
  - Computed from PTDF matrix
  - Helps identify critical lines
  - Both dimensions are indexed by arc tuples `(from_bus, to_bus)`

**Mathematical Relationship:**
LODF is derived from PTDF using matrix operations that model the effect of removing a branch from the network.

See [`VirtualLODF`](@ref) for cases where it is not possible to compute or store the full LODF matrix.

### Modification Distribution Factors ([`VirtualMODF`](@ref))

The MODF answers: "Under a registered contingency or network modification (one or more branch outages, partial-susceptance changes, or shunt changes), what is the resulting PTDF row for a given monitored arc?"

**Key Characteristics:**

  - On-demand computation of post-modification PTDF rows via the Woodbury matrix identity over a base PTDF.
  - Caches Woodbury factors per modification and post-modification PTDF rows per `(monitored_arc, modification)` pair.
  - Auto-registers `PSY.UnplannedOutage` supplemental attributes attached to the source system.
    `PSY.PlannedOutage`s are not contingencies and are not registered.
  - Rows are indexed by monitored arc tuples or arc indices; the second index is a [`ContingencySpec`](@ref), a [`NetworkModification`](@ref), or a `PSY.Outage`.
  - [`get_post_modification_ptdf_rows`](@ref) returns one monitored arc's rows under several modifications from a single solve of its base column.

**Use it when:** you need post-contingency or post-modification flow sensitivities for one or a few contingencies on a large system, and constructing the full LODF or recomputing PTDF per contingency is too expensive.

#### Islands without a reference bus

A modification can split the network so that some buses have no path to any reference bus.
Such an island has no bus to balance its injections, so the DC model gives its flows no unique value.
[`VirtualMODF`](@ref) treats these buses as de-energized:

  - The row of an arc in such an island is all zeros.
  - Every other row has zero entries at the island's buses, so injections there do not change flows anywhere else.

The rule holds for every modification, whether it is a contingency, a planned topology change, or both, and for every way of requesting a row.
A [`PTDF`](@ref) of the rebuilt network instead gives such an island a reference bus of its own, chosen arbitrarily, and its rows on that island depend on that choice.
`VirtualMODF` does not reproduce those rows.

#### Post-contingency networks on scheduled topologies

A [`TopologySequence`](@ref) assigns each time step a topology K, the base network with the components out at that step removed.
[`get_post_contingency_network`](@ref) returns the [`PostContingencyNetwork`](@ref) of a registered contingency c on the topology of a step, the network K ∪ c.
Steps on the same topology return equal networks, so they share every cached factor and row.
Each call builds K ∪ c anew, so callers that need many steps loop over the distinct topologies that [`get_topology_index`](@ref) numbers.
When every component of the contingency is already out at the step, K ∪ c is K and there is no post-contingency network.
[`has_post_contingency_network`](@ref) tells whether a step has one, and `get_post_contingency_network` throws an `ArgumentError` for a step that does not.
Use the row of the topology K itself for such a step.
`PostContingencyNetwork(vmodf, contingency_id)` returns the network of a registered contingency on the base topology.

[`get_post_contingency_ptdf_rows`](@ref) returns one monitored arc's rows on several post-contingency networks from a single solve of its base column.
On a topology other than the base network, the row comes from two Woodbury stages: the topology stage takes the base network to K, and the contingency stage takes K to K ∪ c.
K's factors are computed once and reused by every contingency on it.
On the base topology, the row equals the registered contingency's row bit for bit.
Rows on K and on K ∪ c follow the rule for islands without a reference bus: an island that the topology, the contingency, or both cut off from every reference bus has zero rows.
A monitored arc out of service on K ∪ c has a zero row, returned once the network's factors are built.
The result is correct, since an open arc carries no flow.
A network the Woodbury update cannot express throws for every monitored arc, an out-of-service one included.
Such a network has a topology K that changes the susceptance of an arc with no DC susceptance, or a contingency that reconnects a bus K cuts off or changes the susceptance of an arc with no DC susceptance and an end live on K.
Indexing a [`VirtualMODF`](@ref) with a hand-built [`NetworkModification`](@ref) for K ∪ c gives the same row, but computes the full combined update from the base network instead of reusing K's factors.

Each post-contingency network on a topology other than the base network has its own contingency-stage Woodbury factors and its own row cache, held in the `PowerMatricesCore.ContingencyStageCache` of the [`VirtualMODF`](@ref).
Contingency-stage factors are built from base solves `B⁻¹(e_p − e_q)` held in a base-solve cache shared by every network, so a base solve common to several topologies runs once.
The base-solve cache is bounded by the `max_base_solve_cache_bytes` keyword of the [`VirtualMODF`](@ref) constructors and of `from_hdf5(VirtualMODF, filename)` (1 GiB by default; zero disables it) and evicts its least recently used base solves.
Each worker `VirtualMODF` holds its own base-solve cache with this bound, so N workers can hold up to N times it.
[`cache_statistics`](@ref) reports the entries and bytes of each cache, and the hits and misses of the base-solve cache.
[`clear_caches!`](@ref) empties these caches together with the Woodbury and row caches of every modification.
[`retain_modifications!`](@ref) ends a build and accepts post-contingency networks: a retained network keeps its topology's Woodbury factors (on the base topology, those of its registered contingency).
Every row cache except the base network's is emptied, retained networks included, and so is the contingency-stage factor cache, so rows and contingency-stage factors live for one build.
The base-solve cache is kept, so the next build reuses its base solves.

## Arc-Based Indexing

All matrices that involve branches use **arc tuples** as identifiers instead of branch name strings. An arc tuple is a `Tuple{Int, Int}` of the form `(from_bus_number, to_bus_number)`, representing the directed connection between two buses.

This indexing approach:

  - Provides compact, unambiguous identification of network elements
  - Naturally handles network reductions where branches may be merged or eliminated
  - Aligns with the mathematical formulation where branches are defined by their endpoint buses

Each matrix stores `axes` and `lookup` fields:

  - **`axes`**: A tuple of vectors listing the arc tuples and/or bus numbers for each dimension
  - **`lookup`**: A tuple of dictionaries that map arc tuples or bus numbers to integer matrix indices

**Indexing summary by matrix type:**

| Matrix            | Dimension 1 (rows) | Dimension 2 (columns) |
|:----------------- |:------------------ |:--------------------- |
| `IncidenceMatrix` | Arc tuples         | Bus numbers           |
| `BA_Matrix`       | Arc tuples         | Bus numbers           |
| `PTDF`            | Arc tuples         | Bus numbers           |
| `LODF`            | Arc tuples         | Arc tuples            |
| `Ybus`            | Bus numbers        | Bus numbers           |
| `VirtualPTDF`     | Arc tuples         | Bus numbers           |
| `VirtualLODF`     | Arc tuples         | Arc tuples            |
| `VirtualMODF`     | Arc tuples         | Bus numbers           |

!!! note
    
    For backward compatibility, branch name strings can also be used to index PTDF and LODF matrices. This internally maps the branch name to its corresponding arc tuple via the network reduction data. Using arc tuples directly is recommended for new code.

!!! note
    
    When network reductions are applied (e.g. `RadialReduction`, `DegreeTwoReduction`), some branches are eliminated from the network. Attempting to index a matrix with an arc tuple that was reduced will result in an error. Use `get_axes` to inspect the available arc tuples after reduction.
