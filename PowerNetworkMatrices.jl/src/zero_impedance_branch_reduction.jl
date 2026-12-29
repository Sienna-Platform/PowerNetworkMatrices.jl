"""
    ZeroImpedanceBranchReduction <: NetworkReduction

Merges buses connected by zero-impedance non-transformer branches. Always
applied as the first step of `Ybus(sys; ...)` to avoid singular admittances, with
default parameters when none is given. Put one in `network_reductions` to override
those parameters: it replaces that first step rather than adding one, so its position
in the vector does not matter, and more than one errors.

An arc is treated as zero-impedance when *any individual* non-transformer branch
on it has resistance within `resistance_tolerance` (`abs(r) <= resistance_tolerance`)
and series admittance `abs(y) >= susceptance_threshold`, matching PSS(e). Examined
per branch (not via the summed off-diagonal), so a zero-impedance jumper in
parallel with a normal line still merges the buses. The bus with the stronger type
survives (REF over PV over PQ), and the from-bus survives a tie.

Irreducible buses do not affect the merge: a pinned bus can be merged into another bus,
and later reductions keep the bus it merged into. Branches included in
`irreducible_components` do: the merge never joins the two ends of such an AC branch (or of a
winding of such a three-winding transformer) into one bus, nor the two terminals of such a
two-terminal HVDC line. A zero-impedance branch whose merge would do so is not merged and
keeps its arc, with its reactance raised to `minimum_retained_impedance` when `r == x == 0`.
A zero-impedance path that would join the two terminals of an available two-terminal HVDC
line that `irreducible_components` does not include throws an `IS.DataFormatError`: include
the line in `irreducible_components` to keep its terminals apart.

Each switch passed as `Ybus(sys; closed_switches)` is kept like a branch included in
`irreducible_components`: the merge never joins its two ends, and its buses can merge into
other buses.

# Fields
- `susceptance_threshold::Float64 = ZERO_IMPEDANCE_BRANCH_YBUS_SUSCEPTANCE_THRESHOLD`
- `minimum_retained_impedance::Float64 = ZERO_IMPEDANCE_X_EPSILON`: substitute
  reactance for branches with `r == x == 0` during Ybus assembly.
- `resistance_tolerance::Float64 = 0.0`: a branch counts as zero-impedance when
  `abs(r) <= resistance_tolerance` (default `0.0` ⇒ exact `r == 0`, unchanged
  behavior). Raise it to also merge near-zero-impedance lines that carry a tiny
  but nonzero resistance (PSS(e)-style magnitude threshold; their high `abs(y)`
  still has to clear `susceptance_threshold`).
"""
@kwdef struct ZeroImpedanceBranchReduction <: NetworkReduction
    susceptance_threshold::Float64 = ZERO_IMPEDANCE_BRANCH_YBUS_SUSCEPTANCE_THRESHOLD
    minimum_retained_impedance::Float64 = ZERO_IMPEDANCE_X_EPSILON
    resistance_tolerance::Float64 = 0.0
end

get_susceptance_threshold(z::ZeroImpedanceBranchReduction) = z.susceptance_threshold
get_minimum_retained_impedance(z::ZeroImpedanceBranchReduction) =
    z.minimum_retained_impedance
get_resistance_tolerance(z::ZeroImpedanceBranchReduction) = z.resistance_tolerance

_is_zero_impedance_reduction(::NetworkReduction) = false
_is_zero_impedance_reduction(::ZeroImpedanceBranchReduction) = true

"""
    _split_zero_impedance_reduction(reductions::Vector{NetworkReduction})

Return `(others, zero_impedance)`: the reductions applied in sequence, in their original
order, and the single `ZeroImpedanceBranchReduction` applied first — defaulted when the
vector holds none. Errors on more than one.
"""
function _split_zero_impedance_reduction(reductions::Vector{NetworkReduction})
    zero_impedance = ZeroImpedanceBranchReduction[
        r for r in reductions if _is_zero_impedance_reduction(r)
    ]
    if length(zero_impedance) > 1
        throw(
            IS.ConflictingInputsError(
                "Received $(length(zero_impedance)) ZeroImpedanceBranchReduction \
                entries; only one may be passed.",
            ),
        )
    end
    others = filter(!_is_zero_impedance_reduction, reductions)
    if isempty(zero_impedance)
        return others, ZeroImpedanceBranchReduction()
    end
    return others, only(zero_impedance)
end
