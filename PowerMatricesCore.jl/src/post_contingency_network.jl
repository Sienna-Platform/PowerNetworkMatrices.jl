"""
    PostContingencyNetwork(topology::NetworkModification, post_contingency::NetworkModification, contingency_id::Int)

The network after a contingency on a scheduled topology, keyed by the step's topology K (`topology`, the base network with the components scheduled out at that step) and the contingency
change Δ that takes K to K ∪ c. `hash` and `==` compare `topology` and `contingency_change`
only, so steps that share a topology share one network, and a network on the base topology
equals the registered contingency's.

The constructor derives Δ from the other two modifications with `_contingency_change`. On a
topology equal to the base network, Δ is `post_contingency` itself and `topology` is stored as
the base network.

# Fields
- `topology::NetworkModification`: The modification that takes the base network to K; the
  empty modification for the base topology.
- `post_contingency::NetworkModification`: The modification that takes the base network to
  K ∪ c, with the components out at K and the contingency's remaining components resolved
  together.
- `contingency_change::NetworkModification`: Δ = `post_contingency` − `topology`, arc by arc
  and bus by bus, with entries that are zero in every field dropped; `post_contingency` on the
  base topology.
- `contingency_id::Int`: IS id of the contingency's outage.
- `key_hash::UInt`: `hash((topology, contingency_change))`, computed at construction.
- `on_base::Bool`: Whether `topology` is the base network. It follows from `topology`, so
  `hash` and `==` leave it out.
"""
struct PostContingencyNetwork
    topology::NetworkModification
    post_contingency::NetworkModification
    contingency_change::NetworkModification
    contingency_id::Int
    key_hash::UInt
    on_base::Bool
    function PostContingencyNetwork(
        topology::NetworkModification,
        post_contingency::NetworkModification,
        contingency_id::Int,
    )
        on_base = topology == _BASE_NETWORK
        # A modification keeps entries that change nothing, which deriving Δ drops. On a
        # topology equal to the base network, such as one that removes only generators, Δ is
        # `post_contingency` unchanged and K is the base network itself, so the network
        # equals the registered contingency's.
        if on_base
            topology = _BASE_NETWORK
            contingency_change = post_contingency
        else
            contingency_change = _contingency_change(post_contingency, topology)
        end
        return new(
            topology,
            post_contingency,
            contingency_change,
            contingency_id,
            hash((topology, contingency_change)),
            on_base,
        )
    end
end

# Networks are dictionary keys in every row and factor lookup, and hashing a modification
# walks its arcs, so the key hash is computed once.
Base.hash(n::PostContingencyNetwork, h::UInt) = hash(n.key_hash, h)

# Steps on one topology share its modification object, so identity settles most comparisons.
_same_modification(a::NetworkModification, b::NetworkModification) = a === b || a == b

function Base.:(==)(a::PostContingencyNetwork, b::PostContingencyNetwork)
    a.key_hash == b.key_hash || return false
    _same_modification(a.topology, b.topology) || return false
    return _same_modification(a.contingency_change, b.contingency_change)
end

"""
    get_contingency_change(net::PostContingencyNetwork) -> NetworkModification

The contingency change Δ of `net`, which takes its topology K (`net.topology`, the base
network with the components scheduled out at that step) to K ∪ c. Δ is
`post_contingency` − `topology` with entries that are zero in every field dropped, except on
the base topology, where Δ is `post_contingency` itself with all its entries.
"""
get_contingency_change(net::PostContingencyNetwork) = net.contingency_change

# Whether `net` is a contingency on the base network, whose rows and factors are those of its
# contingency change from the base network.
_on_base_topology(net::PostContingencyNetwork) = net.on_base

# Susceptance of arc `m` on K ∪ c. The contingency change alone would miss the change K
# already made to a partly out arc.
_post_contingency_susceptance(
    arc_sus::Vector{Float64},
    m::Int,
    net::PostContingencyNetwork,
) = _post_modification_susceptance(
    arc_sus,
    m,
    _arc_modification_vector(net.post_contingency),
)

# Whether arc `m` is out of service on K ∪ c.
_post_contingency_arc_out(
    arc_sus::Vector{Float64},
    core::FactorCore,
    m::Int,
    net::PostContingencyNetwork,
) = _post_modification_arc_out(
    arc_sus,
    core,
    m,
    _arc_modification_vector(net.post_contingency),
)

"""
    _contingency_change(post::NetworkModification, topology::NetworkModification) -> NetworkModification

Δ = `post` − `topology`, arc by arc and bus by bus, with entries that are zero in every field
dropped. An arc's group susceptance after the contingency comes from `post`, where the
components out at K and the contingency's are resolved together, so adding Δ to `topology`
lands on `post` with no member-share formula. Δ keeps `post`'s label and islanding flag.
"""
function _contingency_change(post::NetworkModification, topology::NetworkModification)
    arc_mods = _merge_arc_modifications(
        vcat(
            _arc_modification_vector(post),
            map(_negated, _arc_modification_vector(topology)),
        ),
    )
    shunt_mods = _merge_shunt_modifications(
        vcat(
            _shunt_modification_vector(post),
            map(_negated, _shunt_modification_vector(topology)),
        ),
    )
    filter!(!_is_zero_change, arc_mods)
    filter!(!_is_zero_change, shunt_mods)
    return NetworkModification(post.label, arc_mods, shunt_mods, post.is_islanding)
end

# Adding zero turns a negated `0.0` into `0.0`, not `-0.0`: the default `==` and `hash` of a
# modification tell signed zeros apart, so a `-0.0` would split cache keys.
_negated_value(x) = -x + zero(x)

_negated(m::ArcModification) = ArcModification(
    m.arc_index,
    _negated_value(m.delta_b),
    _negated_value(m.delta_shift_injection),
    _negated_value(m.delta_y11),
    _negated_value(m.delta_y12),
    _negated_value(m.delta_y21),
    _negated_value(m.delta_y22),
    -m.opened,
)

_negated(m::ShuntModification) = ShuntModification(m.bus_index, _negated_value(m.delta_y))

function _is_zero_change(m::ArcModification)
    return iszero(m.delta_b) && iszero(m.delta_shift_injection) && iszero(m.delta_y11) &&
           iszero(m.delta_y12) && iszero(m.delta_y21) && iszero(m.delta_y22) &&
           iszero(m.opened)
end

_is_zero_change(m::ShuntModification) = iszero(m.delta_y)
