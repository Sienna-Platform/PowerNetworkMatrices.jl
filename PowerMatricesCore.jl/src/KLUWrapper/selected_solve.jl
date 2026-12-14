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

# Two-pass counting transpose of the sparsity pattern of U without allocating nzval.
function _transpose_pattern(
    U::SparseMatrixCSC{Float64, Int},
)::Tuple{Vector{Int}, Vector{Int}}
    n = size(U, 1)
    colptr = zeros(Int, n + 1)
    Urow = rowvals(U)
    nnz_u = 0
    @inbounds for j in 1:n
        for idx in nzrange(U, j)
            colptr[Urow[idx] + 1] += 1
            nnz_u += 1
        end
    end
    colptr[1] = 1
    @inbounds for r in 1:n
        colptr[r + 1] += colptr[r]
    end
    next_pos = copy(colptr)
    rowval = Vector{Int}(undef, nnz_u)
    @inbounds for j in 1:n
        for idx in nzrange(U, j)
            r = Urow[idx]
            pos = next_pos[r]
            rowval[pos] = j
            next_pos[r] = pos + 1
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
pointers and row indices of `transpose(U)`.

Errors:
- `DimensionMismatch` when `f.L` or `f.U` is not square `n × n`, or when `f.p`,
  `f.q`, or `f.Rs` does not have length `n`.
- `ArgumentError` when `rows` contains `Bool` values, an index outside `1:n`,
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
    ut_colptr::Vector{Int}
    ut_rowval::Vector{Int}

    function SelectedRowsSolve(f::SparseLUFactors, rows::AbstractVector{<:Integer})
        n, pinv, qinv = _validate_factors(f)
        rows_vec = _to_row_indices(rows, n)
        seen_row = falses(n)
        for r in rows_vec
            seen_row[r] && throw(ArgumentError("SelectedRowsSolve: row $r appears twice."))
            seen_row[r] = true
        end
        sel = pinv[rows_vec]
        Lrow = rowvals(f.L)
        seen = falses(n)
        seen[sel] .= true
        nodes = copy(sel)
        stack = copy(sel)
        while !isempty(stack)
            k = pop!(stack)
            rl = nzrange(f.L, k)
            for idx in (first(rl) + 1):last(rl)
                m = Lrow[idx]
                if !seen[m]
                    seen[m] = true
                    push!(nodes, m)
                    push!(stack, m)
                end
            end
        end
        sort!(nodes; rev = true)
        ut_colptr, ut_rowval = _transpose_pattern(f.U)
        return new(f, rows_vec, sel, qinv, nodes, ut_colptr, ut_rowval)
    end
end

"""
    closure_size(s::SelectedRowsSolve) -> Int

Return the number of nodes in `s.norder`, the closure of the selected rows.
"""
function closure_size(s::SelectedRowsSolve)::Int
    return length(s.norder)
end

"""
    SelectedRowsWorkspace
    SelectedRowsWorkspace(s::SelectedRowsSolve)

Scratch buffers for one `selected_tsolve!` session, built from `s`.
`w` and `v` hold the intermediate solve vectors and stay all zero between calls.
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

    function SelectedRowsWorkspace(s::SelectedRowsSolve)
        n = size(s.f.L, 1)
        return new(
            zeros(Float64, n),
            zeros(Float64, n),
            zeros(Int, n),
            0,
            Vector{Int}(undef, n),
            zeros(Int, n),
            Vector{Int}(undef, n),
        )
    end
end

"""
    _reach!(ws, colptr, rowval, B, j, qinv) -> Int

Run iterative depth-first search from the seeds `qinv[r]`, where `r` runs over
the stored rows of column `j` of `B`, through the pattern `(colptr, rowval)` of
`transpose(U)`. From node `k`, follow `rowval[colptr[k]:(colptr[k + 1] - 1)]`
and skip `m == k`. Mark visited nodes with `ws.stamp` and reset `ws.mark` only
when `ws.stamp` reaches `typemax(Int)`. Store the postorder visit in
`ws.post_f[1:len]`, so `ws.post_f[len:-1:1]` is a topological order of the
reach. Return `len`.
"""
function _reach!(
    ws::SelectedRowsWorkspace,
    colptr::Vector{Int},
    rowval::Vector{Int},
    B::SparseMatrixCSC{Float64, <:Integer},
    j::Int,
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
    top = 0
    @inbounds for idx in nzrange(B, j)
        k = qinv[Brow[idx]]
        mark[k] == stamp && continue
        mark[k] = stamp
        ptr[k] = colptr[k]
        top += 1
        stack[top] = k
        while top >= 1
            kk = stack[top]
            e = ptr[kk]
            if e < colptr[kk + 1]
                ptr[kk] = e + 1
                m = rowval[e]
                if m != kk && mark[m] != stamp
                    mark[m] = stamp
                    ptr[m] = colptr[m]
                    top += 1
                    stack[top] = m
                end
            else
                len += 1
                post_f[len] = kk
                top -= 1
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
length `n`, when a mutated `s.f` no longer matches the `n × n` factor buffer
lengths, or when `extract_lu_factors!` replaced `s.f` after a new factorization;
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
    (isempty(f.Rs) && n > 0) && throw(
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
        length(rowvals(f.L)) >= SparseArrays.nnz(f.L) &&
        length(nonzeros(f.L)) >= SparseArrays.nnz(f.L) &&
        length(rowvals(f.U)) >= SparseArrays.nnz(f.U) &&
        length(nonzeros(f.U)) >= SparseArrays.nnz(f.U)
    ) || throw(
        DimensionMismatch(
            "selected_tsolve!: factor buffers in s.f do not match the $n-by-$n factorization.",
        ),
    )
    Base.require_one_based_indexing(X)
    (
        Base.mightalias(X, nonzeros(B)) ||
        Base.mightalias(X, ws.w) ||
        Base.mightalias(X, ws.v) ||
        Base.mightalias(X, f.Rs) ||
        Base.mightalias(X, nonzeros(f.L)) ||
        Base.mightalias(X, nonzeros(f.U))
    ) && throw(
        ArgumentError("selected_tsolve!: X must not alias B, ws, or s.f."),
    )
    sel = s.sel
    isempty(sel) && return X
    Urow = rowvals(f.U)
    Uvals = nonzeros(f.U)
    Lrow = rowvals(f.L)
    Lvals = nonzeros(f.L)
    Brow = rowvals(B)
    Bvals = nonzeros(B)
    w = ws.w
    v = ws.v
    Rs = f.Rs
    norder = s.norder
    post_f = ws.post_f
    ut_colptr = s.ut_colptr
    ut_rowval = s.ut_rowval
    qinv = s.qinv
    @inbounds for j in 1:size(B, 2)
        rb = nzrange(B, j)
        if isempty(rb)
            for i in eachindex(sel)
                X[i, j] = 0.0
            end
            continue
        end
        nf = _reach!(ws, ut_colptr, ut_rowval, B, j, qinv)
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
            X[i, j] = v[kk] / Rs[kk]
        end
        for t in 1:nf
            w[post_f[t]] = 0.0
        end
        for k in norder
            v[k] = 0.0
        end
    end
    return X
end
