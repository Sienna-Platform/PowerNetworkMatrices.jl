# Half solves on the LU factors of one KLU or lean factorization: `cᵀ A⁻¹ b = w ⋅ v` with
# `w = U⁻ᵀ c` and `v = L⁻¹ b`. Each half visits only the pivots that its sparse right-hand sides
# reach. One pass solves `HALF_SOLVE_WIDTH` right-hand sides, the rows of a `HalfBlock`.

# The solutions of one pass, one per row of `x`, in pivot order. `x` is zero outside the
# `nreach` pivots that `ws.post_f` lists. `Side` is `:left` or `:right`.
mutable struct HalfBlock{Side, F <: KLULinSolveCache}
    const factor::F
    x::Matrix{Float64}
    ws::KLUWrapper.SelectedRowsWorkspace
    cols::UnitRange{Int}
    nreach::Int
    epoch::Int
end

function HalfBlock{Side}(factor::F) where {Side, F <: KLULinSolveCache}
    ws = KLUWrapper.SelectedRowsWorkspace(0)
    return HalfBlock{Side, F}(factor, zeros(HALF_SOLVE_WIDTH, 0), ws, 1:0, 0, -1)
end

"""
    HalfSolves(factor::LinearSolverCache) -> HalfSolves

A workspace for `cᵀ A⁻¹ b` with many sparse vectors `c` and `b`, without the solution vectors.
`factor` is a factored KLU cache of `A`, with a plain KLU or a lean factorization. The
workspace holds a copy of the factors. Scaling and permutations are internal.

Solve in blocks:

```julia
h = HalfSolves(factor)
for cols in half_solve_blocks(size(C, 2))
    l = left_solve!(h, C, cols)
    r = right_solve!(h, B, cols)
    for j in cols
        gain[j] = dot(l, j, r, j)   # C[:, j]' * (A \\ B[:, j])
    end
end
```

`dot(l, i, r, j)` takes column numbers of `C` and `B`. The columns must be in the last block
that each side solved. A [`HalfAccumulator`](@ref) holds a weighted sum of right solutions.

After a change of the factorization, every operation throws an `ArgumentError` until
[`reload!`](@ref). The workspace allocates only at construction, and at a `reload!` that finds a
new pivot order. Use one workspace for each task. Construct or reload the workspaces of one
`factor` from one task at a time; tasks can then solve at the same time.

The factorization must be one block; see [`supports_half_solves`](@ref). The constructor
throws an `ArgumentError` for a factorization that is not.
"""
mutable struct HalfSolves{Ti <: Union{Int32, Int64}}
    const factor::KLULinSolveCache{Float64, Ti}
    const extractor::KLUWrapper.LUFactorExtractor{Ti}
    const left::HalfBlock{:left, KLULinSolveCache{Float64, Ti}}
    const right::HalfBlock{:right, KLULinSolveCache{Float64, Ti}}
    f::KLUWrapper.SparseLUFactors
    # Inverse row and column permutations.
    pinv::Vector{Int}
    qinv::Vector{Int}
    # Pattern of the strict lower part of `transpose(U)`.
    ut_colptr::Vector{Int}
    ut_rowval::Vector{Int}
    epoch::Int
end

function HalfSolves(factor::KLULinSolveCache{Float64, Ti}) where {Ti}
    extractor = KLUWrapper.LUFactorExtractor{Ti}()
    h = HalfSolves{Ti}(
        factor, extractor, HalfBlock{:left}(factor), HalfBlock{:right}(factor),
        extractor.factors, Int[], Int[], Int[], Int[], -1,
    )
    return reload!(h)
end

HalfSolves(factor::LinearSolverCache) = throw(
    ArgumentError(
        "HalfSolves needs a Float64 KLU factorization; got $(nameof(typeof(factor))).",
    ),
)

"""
    supports_half_solves(factor::LinearSolverCache) -> Bool

Return `true` when [`HalfSolves`](@ref) can use the current factorization of `factor`: a
`Float64` KLU cache with a lean factorization, or with a KLU factorization of one block.

KLU can split a matrix into several blocks. To get one block, build the cache with
`make_linear_solver_cache(KLUSolver(), A; single_block = true)`.
"""
supports_half_solves(::LinearSolverCache) = false
supports_half_solves(factor::KLULinSolveCache{Float64}) =
    KLUWrapper._has_single_block(factor)

"""
    reload!(h::HalfSolves) -> h

Read the current factors of the cache of `h`. Call it after each factorization. It does
nothing when the factorization did not change. It discards the solved blocks and makes each
[`HalfAccumulator`](@ref) of `h` stale.

Throws an `ArgumentError` when the cache is not factored or has several blocks.
"""
function reload!(h::HalfSolves)
    c = h.factor
    supports_half_solves(c) || throw(
        ArgumentError(
            "HalfSolves: the cache must be factored, as one block. Factor it first, and " *
            "build it with make_linear_solver_cache(KLUSolver(), A; single_block = true) " *
            "if KLU splits the matrix.",
        ),
    )
    h.epoch == c.value_epoch && return h
    _discard!(h.left)
    _discard!(h.right)
    f = KLUWrapper.extract_lu_factors!(h.extractor, c)
    if f !== h.f
        n = length(f.p)
        h.f = f
        h.pinv = invperm(f.p)
        h.qinv = invperm(f.q)
        h.ut_colptr, h.ut_rowval = KLUWrapper._transpose_pattern(f.U)
        _resize!(h.left, n)
        _resize!(h.right, n)
    end
    h.epoch = c.value_epoch
    return h
end

function _resize!(b::HalfBlock, n::Int)
    b.x = zeros(HALF_SOLVE_WIDTH, n)
    b.ws = KLUWrapper.SelectedRowsWorkspace(n)
    return
end

# Set the last solutions back to zero.
function _discard!(b::HalfBlock)
    x, post = b.x, b.ws.post_f
    @inbounds for t in 1:(b.nreach)
        k = post[t]
        for c in 1:HALF_SOLVE_WIDTH
            x[c, k] = 0.0
        end
    end
    b.nreach = 0
    b.cols = 1:0
    b.epoch = -1
    return
end

function _check_current(epoch::Int, factor::KLULinSolveCache)
    epoch == factor.value_epoch || throw(
        ArgumentError(
            "HalfSolves: the factorization changed after this workspace read it, or the " *
            "solution was discarded. Call reload!, then solve again.",
        ),
    )
    return
end

"""
    half_solve_blocks(m::Integer)

Split the columns `1:m` into the ranges that one [`left_solve!`](@ref) or
[`right_solve!`](@ref) call accepts.
"""
half_solve_blocks(m::Integer) = Iterators.partition(1:Int(m), HALF_SOLVE_WIDTH)

"""
    half_solve_order(h::HalfSolves, B::SparseMatrixCSC) -> Vector{Int}

Return an order of the columns of the right-side matrix `B` that puts columns with near pivots
into the same block, so that a block costs less. Permute `B`, and the paired left-side matrix,
with it.
"""
function half_solve_order(h::HalfSolves, B::SparseArrays.SparseMatrixCSC{Float64})
    _check_current(h.epoch, h.factor)
    n = length(h.pinv)
    size(B, 1) == n || throw(DimensionMismatch("size(B, 1) = $(size(B, 1)); expected $n."))
    rows = rowvals(B)
    first_pivot =
        [minimum(i -> h.pinv[rows[i]], nzrange(B, j); init = n + 1) for j in 1:size(B, 2)]
    return sortperm(first_pivot)
end

function _start!(
    b::HalfBlock,
    h::HalfSolves,
    B::SparseArrays.SparseMatrixCSC{Float64},
    cols::AbstractUnitRange{<:Integer},
)
    _check_current(h.epoch, h.factor)
    n = length(h.pinv)
    size(B, 1) == n || throw(
        DimensionMismatch("size(B, 1) = $(size(B, 1)); the factorization has size $n."),
    )
    length(cols) <= HALF_SOLVE_WIDTH || throw(
        ArgumentError(
            "HalfSolves: one call takes at most $(HALF_SOLVE_WIDTH) columns; got " *
            "$(length(cols)). Use half_solve_blocks.",
        ),
    )
    checkbounds(axes(B, 2), cols)
    _discard!(b)
    b.cols = cols
    b.epoch = h.epoch
    return
end

"""
    left_solve!(h::HalfSolves, C::SparseMatrixCSC{Float64}, cols) -> left solutions

Solve the left side of `cᵀ A⁻¹ b` for the columns `cols` of `C`. `cols` is one range from
[`half_solve_blocks`](@ref). The result stays valid until the next `left_solve!` or
[`reload!`](@ref) on `h`.
"""
function left_solve!(
    h::HalfSolves,
    C::SparseArrays.SparseMatrixCSC{Float64},
    cols::AbstractUnitRange{<:Integer},
)
    b = h.left
    _start!(b, h, C, cols)
    U, W, ws = h.f.U, b.x, b.ws
    nr = KLUWrapper._reach!(ws, h.ut_colptr, h.ut_rowval, C, b.cols, h.qinv)
    b.nreach = nr
    Crow, Cval = rowvals(C), SparseArrays.nonzeros(C)
    for (c, j) in enumerate(b.cols), i in nzrange(C, j)
        W[c, h.qinv[Crow[i]]] += Cval[i]
    end
    rows, vals = rowvals(U), SparseArrays.nonzeros(U)
    @inbounds for t in nr:-1:1
        k = ws.post_f[t]
        # The diagonal is the last entry of a column of U.
        r = nzrange(U, k)
        for i in first(r):(last(r) - 1)
            row, u = rows[i], vals[i]
            @simd for c in 1:HALF_SOLVE_WIDTH
                W[c, k] -= u * W[c, row]
            end
        end
        u = vals[last(r)]
        @simd for c in 1:HALF_SOLVE_WIDTH
            W[c, k] /= u
        end
    end
    return b
end

"""
    right_solve!(h::HalfSolves, B::SparseMatrixCSC{Float64}, cols) -> right solutions

Solve the right side of `cᵀ A⁻¹ b` for the columns `cols` of `B`. `cols` is one range from
[`half_solve_blocks`](@ref). The result stays valid until the next `right_solve!` or
[`reload!`](@ref) on `h`.
"""
function right_solve!(
    h::HalfSolves,
    B::SparseArrays.SparseMatrixCSC{Float64},
    cols::AbstractUnitRange{<:Integer},
)
    b = h.right
    _start!(b, h, B, cols)
    L, Rs, V, ws = h.f.L, h.f.Rs, b.x, b.ws
    rows, vals = rowvals(L), SparseArrays.nonzeros(L)
    nr = KLUWrapper._reach!(ws, SparseArrays.getcolptr(L), rows, B, b.cols, h.pinv)
    b.nreach = nr
    Brow, Bval = rowvals(B), SparseArrays.nonzeros(B)
    for (c, j) in enumerate(b.cols), i in nzrange(B, j)
        k = h.pinv[Brow[i]]
        V[c, k] += Bval[i] / Rs[k]
    end
    @inbounds for t in nr:-1:1
        k = ws.post_f[t]
        # The unit diagonal is the first entry of a column of L.
        r = nzrange(L, k)
        for i in (first(r) + 1):last(r)
            row, l = rows[i], vals[i]
            @simd for c in 1:HALF_SOLVE_WIDTH
                V[c, row] -= l * V[c, k]
            end
        end
    end
    return b
end

# Row of `b.x` that holds column `j`.
function _block_row(b::HalfBlock, j::Integer)::Int
    _check_current(b.epoch, b.factor)
    j in b.cols || throw(
        ArgumentError("HalfSolves: column $j is not in the solved block $(b.cols)."),
    )
    return Int(j) - first(b.cols) + 1
end

function _check_same_factor(a, b)
    a === b || throw(
        ArgumentError("HalfSolves: the two sides come from different factorizations."),
    )
    return
end

function LinearAlgebra.dot(
    l::HalfBlock{:left},
    i::Integer,
    r::HalfBlock{:right},
    j::Integer,
)
    ci, cj = _block_row(l, i), _block_row(r, j)
    _check_same_factor(l.factor, r.factor)
    acc = 0.0
    post, W, V = l.ws.post_f, l.x, r.x
    @inbounds for t in 1:(l.nreach)
        k = post[t]
        acc += W[ci, k] * V[cj, k]
    end
    return acc
end

"""
    HalfAccumulator(h::HalfSolves) -> HalfAccumulator

A weighted sum `s = Σ αⱼ L⁻¹ bⱼ` of right solutions of `h`, so that `dot(l, i, s)` is
`cᵢᵀ A⁻¹ (Σ αⱼ bⱼ)`.

  - `axpy!(α, r, j, s)` adds `α` times column `j` of the right solutions `r`.
  - `dot(l, i, s)` takes column `i` of the left solutions `l`.
  - `empty!(s)` sets the sum to zero. Call it also after [`reload!`](@ref).
"""
mutable struct HalfAccumulator{H <: HalfSolves}
    const solves::H
    values::Vector{Float64}
    epoch::Int
end

HalfAccumulator(h::HalfSolves) = empty!(HalfAccumulator(h, Float64[], -1))

function Base.empty!(s::HalfAccumulator)
    h = s.solves
    _check_current(h.epoch, h.factor)
    resize!(s.values, length(h.pinv))
    fill!(s.values, 0.0)
    s.epoch = h.epoch
    return s
end

function LinearAlgebra.axpy!(
    α::Real,
    r::HalfBlock{:right},
    j::Integer,
    s::HalfAccumulator,
)
    cj = _block_row(r, j)
    _check_current(s.epoch, s.solves.factor)
    _check_same_factor(r.factor, s.solves.factor)
    post, V, y = r.ws.post_f, r.x, s.values
    @inbounds for t in 1:(r.nreach)
        k = post[t]
        y[k] += α * V[cj, k]
    end
    return s
end

function LinearAlgebra.dot(l::HalfBlock{:left}, i::Integer, s::HalfAccumulator)
    ci = _block_row(l, i)
    _check_current(s.epoch, s.solves.factor)
    _check_same_factor(l.factor, s.solves.factor)
    acc = 0.0
    post, W, y = l.ws.post_f, l.x, s.values
    @inbounds for t in 1:(l.nreach)
        k = post[t]
        acc += W[ci, k] * y[k]
    end
    return acc
end
