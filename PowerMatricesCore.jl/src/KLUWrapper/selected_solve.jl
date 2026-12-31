_row_index(::Bool, ::Int) = throw(
    ArgumentError("SelectedRowsSolve: rows must be integer indices, not Bool."),
)

function _row_index(r::Integer, n::Int)::Int
    (1 <= r && r <= n) || throw(
        ArgumentError("SelectedRowsSolve: row $r is outside 1:$n."),
    )
    return Int(r)
end

_to_row_indices(::AbstractVector{Bool}, ::Int) = throw(
    ArgumentError("SelectedRowsSolve: rows must be integer indices, not Bool."),
)

function _to_row_indices(rows::AbstractVector{<:Integer}, n::Int)::Vector{Int}
    out = Vector{Int}(undef, length(rows))
    for (i, r) in enumerate(rows)
        out[i] = _row_index(r, n)
    end
    return out
end

function _validate_factors(f::SparseLUFactors)::Tuple{Int, Vector{Int}, Vector{Int}}
    n = size(f.L, 1)
    iszero(n) && throw(
        ArgumentError("SelectedRowsSolve: the factors are 0 × 0; extract them first."),
    )
    size(f.L) == (n, n) || throw(
        DimensionMismatch(
            "SelectedRowsSolve: L has size $(size(f.L)); expected ($n, $n).",
        ),
    )
    size(f.U) == (n, n) || throw(
        DimensionMismatch(
            "SelectedRowsSolve: U has size $(size(f.U)); expected ($n, $n).",
        ),
    )
    length(f.p) == n || throw(
        DimensionMismatch(
            "SelectedRowsSolve: p has length $(length(f.p)); expected $n.",
        ),
    )
    length(f.q) == n || throw(
        DimensionMismatch(
            "SelectedRowsSolve: q has length $(length(f.q)); expected $n.",
        ),
    )
    length(f.Rs) == n || throw(
        DimensionMismatch(
            "SelectedRowsSolve: Rs has length $(length(f.Rs)); expected $n.",
        ),
    )
    pinv = invperm(f.p)
    qinv = invperm(f.q)
    Rs = f.Rs
    Urow = rowvals(f.U)
    Uvals = nonzeros(f.U)
    Lrow = rowvals(f.L)
    Lvals = nonzeros(f.L)
    for k in 1:n
        (isfinite(Rs[k]) && Rs[k] > 0.0) || throw(
            ArgumentError(
                "SelectedRowsSolve: Rs[$k] must be finite and positive; got $(Rs[k]).",
            ),
        )
        ru = nzrange(f.U, k)
        if isempty(ru) || Urow[last(ru)] != k
            throw(
                ArgumentError(
                    "SelectedRowsSolve: U column $k must be upper triangular with its diagonal stored last.",
                ),
            )
        end
        (isfinite(Uvals[last(ru)]) && !iszero(Uvals[last(ru)])) || throw(
            ArgumentError(
                "SelectedRowsSolve: U[$k, $k] must be finite and nonzero; got $(Uvals[last(ru)]).",
            ),
        )
        prev_u = 0
        for idx in first(ru):(last(ru) - 1)
            r = Urow[idx]
            (prev_u < r && r < k) || throw(
                ArgumentError(
                    "SelectedRowsSolve: U column $k must have strictly increasing rows in 1:$(k - 1).",
                ),
            )
            isfinite(Uvals[idx]) || throw(
                ArgumentError(
                    "SelectedRowsSolve: U[$r, $k] must be finite; got $(Uvals[idx]).",
                ),
            )
            prev_u = r
        end
        rl = nzrange(f.L, k)
        if isempty(rl) || Lrow[first(rl)] != k
            throw(
                ArgumentError(
                    "SelectedRowsSolve: L column $k must be unit lower triangular with its diagonal stored first.",
                ),
            )
        end
        isone(Lvals[first(rl)]) || throw(
            ArgumentError(
                "SelectedRowsSolve: L[$k, $k] must be 1.0; got $(Lvals[first(rl)]).",
            ),
        )
        prev_l = k
        for idx in (first(rl) + 1):last(rl)
            r = Lrow[idx]
            (prev_l < r && r <= n) || throw(
                ArgumentError(
                    "SelectedRowsSolve: L column $k must have strictly increasing rows in $(k + 1):$n.",
                ),
            )
            isfinite(Lvals[idx]) || throw(
                ArgumentError(
                    "SelectedRowsSolve: L[$r, $k] must be finite; got $(Lvals[idx]).",
                ),
            )
            prev_l = r
        end
    end
    return (n, pinv, qinv)
end

# Two-pass counting transpose of the strict upper pattern of U. `_validate_factors`
# guarantees the diagonal is the last entry of each column. `colptr[r + 1]` is the fill
# cursor of row `r`, and it ends at the start of row `r + 1`.
function _transpose_pattern(
    U::SparseMatrixCSC{Float64, Int},
)::Tuple{Vector{Int}, Vector{Int}}
    n = size(U, 1)
    colptr = zeros(Int, n + 1)
    Urow = rowvals(U)
    @inbounds for j in 1:n
        for idx in first(nzrange(U, j)):(last(nzrange(U, j)) - 1)
            colptr[Urow[idx] + 1] += 1
        end
    end
    colptr[1] = 1
    start = 1
    @inbounds for r in 1:n
        count = colptr[r + 1]
        colptr[r + 1] = start
        start += count
    end
    rowval = Vector{Int}(undef, start - 1)
    @inbounds for j in 1:n
        for idx in first(nzrange(U, j)):(last(nzrange(U, j)) - 1)
            r = Urow[idx]
            pos = colptr[r + 1]
            rowval[pos] = j
            colptr[r + 1] = pos + 1
        end
    end
    return (colptr, rowval)
end

"""
    SelectedRowsSolve
    SelectedRowsSolve(f::SparseLUFactors, rows::AbstractVector{<:Integer})

Buffers for one selected-row transposed solve, built once from the factors
`f` of a square matrix `A` with `L * U == Diagonal(Rs) \\ A[p, q]`.
The struct keeps `f` itself, so an in-place value refresh of `f` needs no
rebuild. A new factorization produces new factor objects and needs a new
`SelectedRowsSolve`; [`selected_tsolve!`](@ref) throws on the replaced factors.

`N` is the set of nodes that `rows` depend on through the columns of `L`.

Fields: `rows` holds the selected rows; `sel` holds those rows in factored-system
positions; `qinv` holds the inverse column permutation; `norder` holds the nodes
of `N` in descending order; `ut_colptr` and `ut_rowval` hold the column
pointers and row indices of the strict lower part of `transpose(U)`; `lnz` and
`unz` hold the stored entry counts of `f.L` and `f.U`.

Errors:
- `DimensionMismatch` when `f.L` or `f.U` is not square `n × n`, or when `f.p`,
  `f.q`, or `f.Rs` does not have length `n`.
- `ArgumentError` when `f` is `0 × 0`, when `rows` contains `Bool` values, an index outside `1:n`,
  or duplicate indices; when `f.p` or `f.q` is not a permutation of `1:n`;
  when `f.Rs` has non-positive or non-finite entries; when `f.L` is not unit
  lower triangular with finite entries and sorted row indices; or when `f.U` is
  not upper triangular with finite entries, nonzero diagonal entries, and sorted
  row indices.
"""
struct SelectedRowsSolve
    f::SparseLUFactors
    rows::Vector{Int}
    sel::Vector{Int}
    qinv::Vector{Int}
    norder::Vector{Int}
    inclosure::Vector{Bool}
    ut_colptr::Vector{Int}
    ut_rowval::Vector{Int}
    lnz::Int
    unz::Int

    function SelectedRowsSolve(f::SparseLUFactors, rows::AbstractVector{<:Integer})
        n, pinv, qinv = _validate_factors(f)
        rows_vec = _to_row_indices(rows, n)
        sel = Vector{Int}(undef, length(rows_vec))
        seen = falses(n)
        for (i, r) in enumerate(rows_vec)
            k = pinv[r]
            seen[k] && throw(ArgumentError("SelectedRowsSolve: row $r appears twice."))
            seen[k] = true
            sel[i] = k
        end
        # L has rows below the diagonal only, so 1:n is a topological order.
        Lrow = rowvals(f.L)
        for k in 1:n
            seen[k] || continue
            for idx in (first(nzrange(f.L, k)) + 1):last(nzrange(f.L, k))
                seen[Lrow[idx]] = true
            end
        end
        nodes = reverse!(findall(seen))
        ut_colptr, ut_rowval = _transpose_pattern(f.U)
        return new(
            f,
            rows_vec,
            sel,
            qinv,
            nodes,
            Vector{Bool}(seen),
            ut_colptr,
            ut_rowval,
            SparseArrays.nnz(f.L),
            SparseArrays.nnz(f.U),
        )
    end
end

_workspace_size(s::SelectedRowsSolve) = size(s.f.L, 1)

"""
    closure_size(s::SelectedRowsSolve) -> Int

Return the number of nodes in `s.norder`, the closure of the selected rows.
"""
function closure_size(s::SelectedRowsSolve)::Int
    return length(s.norder)
end

_workspace_size(n::Int) = n

"""
    SelectedRowsWorkspace
    SelectedRowsWorkspace(s::SelectedRowsSolve)

Scratch buffers for one `selected_tsolve!` session, built from `s`.
`w` and `v` hold the intermediate solve vectors and stay all zero between calls. `block` is
a `HALF_SOLVE_WIDTH × n` matrix for one pass of a block of right-hand sides: one row for each
right-hand side, one column for each unknown. Each workspace that needs it holds
`HALF_SOLVE_WIDTH` values for each unknown; the first call that needs it allocates it.
`mark`, `stamp`, `stack`, `ptr`, and `post_f` drive the reachability search for
one right-hand-side column. Build one workspace per thread; a workspace is not
thread-safe.
"""
mutable struct SelectedRowsWorkspace
    w::Vector{Float64}
    v::Vector{Float64}
    mark::Vector{Int}
    stamp::Int
    stack::Vector{Int}
    ptr::Vector{Int}
    post_f::Vector{Int}
    block::Matrix{Float64}

    function SelectedRowsWorkspace(s::Union{SelectedRowsSolve, Int})
        n = _workspace_size(s)
        return new(
            zeros(Float64, n),
            zeros(Float64, n),
            zeros(Int, n),
            0,
            Vector{Int}(undef, n),
            Vector{Int}(undef, n),
            Vector{Int}(undef, n),
            zeros(Float64, 0, 0),
        )
    end
end

"""
    _reach!(ws, colptr, rowval, B, js, qinv) -> Int

Run iterative depth-first search from the seeds `qinv[r]`, where `r` runs over
the stored rows of the columns `js` (one index or a range) of `B`, through the pattern `(colptr, rowval)` of
`transpose(U)`, which holds no diagonal entries. From node `k`, follow
`rowval[colptr[k]:(colptr[k + 1] - 1)]`. `ws.ptr[t]` keeps the edge cursor of
the node at stack depth `t` while the search descends. Mark visited nodes with `ws.stamp` and reset `ws.mark` only
when `ws.stamp` reaches `typemax(Int)`. Store the postorder visit in
`ws.post_f[1:len]`, so `ws.post_f[len:-1:1]` is a topological order of the
reach. Return `len`.
"""
function _reach!(
    ws::SelectedRowsWorkspace,
    colptr::Vector{Int},
    rowval::Vector{Int},
    B::SparseMatrixCSC{Float64, <:Integer},
    js::Union{Int, AbstractUnitRange{Int}},
    qinv::Vector{Int},
)::Int
    if ws.stamp == typemax(Int)
        fill!(ws.mark, 0)
        ws.stamp = 0
    end
    ws.stamp += 1
    stamp = ws.stamp
    mark = ws.mark
    stack = ws.stack
    ptr = ws.ptr
    post_f = ws.post_f
    Brow = rowvals(B)
    len = 0
    Bptr = getcolptr(B)
    @inbounds for idx in Bptr[first(js)]:(Bptr[last(js) + 1] - 1)
        k = qinv[Brow[idx]]
        mark[k] == stamp && continue
        mark[k] = stamp
        top = 1
        stack[1] = k
        kk = k
        e = colptr[k]
        e_end = colptr[k + 1]
        while true
            if e < e_end
                m = rowval[e]
                e += 1
                if mark[m] != stamp
                    mark[m] = stamp
                    ptr[top] = e
                    top += 1
                    stack[top] = m
                    kk = m
                    e = colptr[m]
                    e_end = colptr[m + 1]
                end
            else
                len += 1
                post_f[len] = kk
                top -= 1
                iszero(top) && break
                kk = stack[top]
                e = ptr[top]
                e_end = colptr[kk + 1]
            end
        end
    end
    return len
end

"""
    selected_tsolve!(X, s, B, ws) -> X

Solve `Aᵀ X[:, j] = B[:, j]` for every column `j` of the sparse right-hand side
`B`, where `A` is the `n × n` matrix factored by `s`. Writes
`X[i, j] = (A⁻ᵀ B)[s.rows[i], j]` for `i in eachindex(s.rows)` and returns `X`.
The `Uᵀ` phase scales with the structural reach of column `j` of `B` through
`transpose(U)`. For each nonempty column of `B`, the `Lᵀ` phase visits every
node in `s.norder` and scans its `L` dependencies, so a full row selection scans
all of `L`. The solver reads factor values from `s.f` at call time, so an
in-place value refresh of `s.f` needs no rebuild. Not thread-safe.

Errors: `DimensionMismatch` when `size(X)` is not `(length(s.rows), size(B, 2))`,
when `size(B, 1)` differs from `n`, when any vector of `ws` does not have
length `n`, when a mutated `s.f` no longer has the size or the stored entry
counts of the factors that built `s`, or when `extract_lu_factors!` replaced `s.f` after a new factorization;
`ArgumentError` when `X` aliases `B`, `ws`, or `s.f`.
"""
function selected_tsolve!(
    X::StridedMatrix{Float64},
    s::SelectedRowsSolve,
    B::SparseMatrixCSC{Float64, <:Integer},
    ws::SelectedRowsWorkspace,
)
    f = s.f
    n = length(s.qinv)
    isempty(f.Rs) && throw(
        DimensionMismatch(
            "selected_tsolve!: extract_lu_factors! replaced s.f after a new factorization; build a new SelectedRowsSolve from the returned factors.",
        ),
    )
    size(X) == (length(s.rows), size(B, 2)) || throw(
        DimensionMismatch(
            "X has size $(size(X)); expected $((length(s.rows), size(B, 2))).",
        ),
    )
    size(B, 1) == n || throw(
        DimensionMismatch("size(B, 1) = $(size(B, 1)); the factorization is $n-by-$n."),
    )
    (
        length(ws.w) == n &&
        length(ws.v) == n &&
        length(ws.mark) == n &&
        length(ws.stack) == n &&
        length(ws.ptr) == n &&
        length(ws.post_f) == n
    ) || throw(
        DimensionMismatch(
            "the workspace vectors must all have length $n; the factorization is $n-by-$n.",
        ),
    )
    (
        size(f.L) == (n, n) &&
        size(f.U) == (n, n) &&
        length(f.Rs) == n &&
        length(getcolptr(f.L)) == n + 1 &&
        length(getcolptr(f.U)) == n + 1 &&
        SparseArrays.nnz(f.L) == s.lnz &&
        SparseArrays.nnz(f.U) == s.unz &&
        length(rowvals(f.L)) >= s.lnz &&
        length(nonzeros(f.L)) >= s.lnz &&
        length(rowvals(f.U)) >= s.unz &&
        length(nonzeros(f.U)) >= s.unz
    ) || throw(
        DimensionMismatch(
            "selected_tsolve!: s.f holds $(SparseArrays.nnz(f.L)) L and $(SparseArrays.nnz(f.U)) U entries; the $n-by-$n factorization has $(s.lnz) and $(s.unz).",
        ),
    )
    Base.require_one_based_indexing(X)
    (
        Base.mightalias(X, nonzeros(B)) ||
        Base.mightalias(X, ws.w) ||
        Base.mightalias(X, ws.v) ||
        Base.mightalias(X, ws.block) ||
        Base.mightalias(X, f.Rs) ||
        Base.mightalias(X, nonzeros(f.L)) ||
        Base.mightalias(X, nonzeros(f.U))
    ) && throw(
        ArgumentError("selected_tsolve!: X must not alias B, ws, or s.f."),
    )
    sel = s.sel
    isempty(sel) && return X
    if size(ws.block, 2) != n && size(B, 2) >= SELECTED_BLOCK_MIN
        ws.block = zeros(Float64, HALF_SOLVE_WIDTH, n)
    end
    for cols in Iterators.partition(1:size(B, 2), HALF_SOLVE_WIDTH)
        if length(cols) < SELECTED_BLOCK_MIN
            for j in cols
                _tsolve_column!(X, s, B, ws, j)
            end
        else
            _tsolve_block!(X, s, B, ws, cols)
        end
    end
    # A column writes `v[k]` for every `k` in `norder` before it reads it.
    v = ws.v
    @inbounds for k in s.norder
        v[k] = 0.0
    end
    return X
end

# One pass over `norder` solves the columns `cols` of `B`, at most `HALF_SOLVE_WIDTH`. Each
# column does its own `Uᵀ` phase; the `Lᵀ` phase then reads each column of `L` once for all of
# them. `ws.block` is zero outside the pass: a pass clears the rows it wrote.
function _tsolve_block!(
    X::StridedMatrix{Float64},
    s::SelectedRowsSolve,
    B::SparseMatrixCSC{Float64, <:Integer},
    ws::SelectedRowsWorkspace,
    cols::AbstractUnitRange{Int},
)
    f = s.f
    Urow, Uvals = rowvals(f.U), nonzeros(f.U)
    Lrow, Lvals = rowvals(f.L), nonzeros(f.L)
    Brow, Bvals = rowvals(B), nonzeros(B)
    w, V, post_f = ws.w, ws.block, ws.post_f
    qinv, inclosure = s.qinv, s.inclosure
    nc = length(cols)
    @inbounds for (c, j) in enumerate(cols)
        rb = nzrange(B, j)
        isempty(rb) && continue
        nf = _reach!(ws, s.ut_colptr, s.ut_rowval, B, j, qinv)
        for idx in rb
            w[qinv[Brow[idx]]] += Bvals[idx]
        end
        for t in nf:-1:1
            k = post_f[t]
            acc = 0.0
            r = nzrange(f.U, k)
            diag = Uvals[last(r)]
            for idx in first(r):(last(r) - 1)
                acc += Uvals[idx] * w[Urow[idx]]
            end
            w[k] = (w[k] - acc) / diag
        end
        for t in 1:nf
            k = post_f[t]
            if inclosure[k]
                V[c, k] = w[k]
            end
            w[k] = 0.0
        end
    end
    @inbounds for k in s.norder
        r = nzrange(f.L, k)
        for idx in (first(r) + 1):last(r)
            l, row = Lvals[idx], Lrow[idx]
            @simd for c in 1:nc
                V[c, k] -= l * V[c, row]
            end
        end
    end
    @inbounds for (c, j) in enumerate(cols), i in eachindex(s.sel)
        kk = s.sel[i]
        X[i, j] = V[c, kk] / f.Rs[kk]
    end
    @inbounds for k in s.norder
        for c in 1:nc
            V[c, k] = 0.0
        end
    end
    return X
end

# One column of `B`, as a vector. It leaves `ws.v` dirty. A block with fewer than
# `SELECTED_BLOCK_MIN` columns uses it, because the strided rows of `ws.block` cost more
# than the shared reads of `L` save.
function _tsolve_column!(
    X::StridedMatrix{Float64},
    s::SelectedRowsSolve,
    B::SparseMatrixCSC{Float64, <:Integer},
    ws::SelectedRowsWorkspace,
    j::Int,
)
    f = s.f
    Urow, Uvals = rowvals(f.U), nonzeros(f.U)
    Lrow, Lvals = rowvals(f.L), nonzeros(f.L)
    Brow, Bvals = rowvals(B), nonzeros(B)
    w, v, post_f = ws.w, ws.v, ws.post_f
    sel, qinv, norder = s.sel, s.qinv, s.norder
    rb = nzrange(B, j)
    if isempty(rb)
        @inbounds for i in eachindex(sel)
            X[i, j] = 0.0
        end
        return X
    end
    @inbounds begin
        nf = _reach!(ws, s.ut_colptr, s.ut_rowval, B, j, qinv)
        for idx in rb
            w[qinv[Brow[idx]]] += Bvals[idx]
        end
        for t in nf:-1:1
            k = post_f[t]
            acc = 0.0
            r = nzrange(f.U, k)
            diag = Uvals[last(r)]
            for idx in first(r):(last(r) - 1)
                acc += Uvals[idx] * w[Urow[idx]]
            end
            w[k] = (w[k] - acc) / diag
        end
        for k in norder
            acc = w[k]
            r = nzrange(f.L, k)
            for idx in (first(r) + 1):last(r)
                acc -= Lvals[idx] * v[Lrow[idx]]
            end
            v[k] = acc
        end
        for i in eachindex(sel)
            kk = sel[i]
            X[i, j] = v[kk] / f.Rs[kk]
        end
        for t in 1:nf
            w[post_f[t]] = 0.0
        end
    end
    return X
end
