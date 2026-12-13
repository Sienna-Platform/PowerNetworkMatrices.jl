"""
    SelectedRowsSolve

The buffers of one selected-row transposed solve, built once from the factors
`f` of a factored matrix `A` with `L * U == Diagonal(Rs) \\ A[p, q]`.
The struct keeps `f` itself: a values-only refresh of `f` needs no rebuild.
A new factorization gives new factor objects, so it needs a new
`SelectedRowsSolve`.

`N` is the set of nodes that the selected rows depend on through the columns of
`L`.

Fields: `rows` the selected rows; `sel` those rows in factored-system positions;
`qinv` the inverse column permutation; `norder` the nodes of `N` in descending
order; `ut_colptr` and `ut_rowval` the pattern of `transpose(U)`.
"""
struct SelectedRowsSolve
    f::SparseLUFactors
    rows::Vector{Int}
    sel::Vector{Int}
    qinv::Vector{Int}
    norder::Vector{Int}
    ut_colptr::Vector{Int}
    ut_rowval::Vector{Int}

    """
        SelectedRowsSolve(f::SparseLUFactors, rows::AbstractVector{<:Integer})

Build the buffers for the selected rows `rows`. Errors: `ArgumentError` when
a row is outside `1:n`, appears twice, or a factor column does not store its
diagonal, where `n` is the matrix dimension.
"""
    function SelectedRowsSolve(f::SparseLUFactors, rows::AbstractVector{<:Integer})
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
        seen_row = falses(n)
        for r in rows
            (1 <= r <= n) || throw(
                ArgumentError("SelectedRowsSolve: row $r is outside 1:$n."),
            )
            seen_row[r] && throw(ArgumentError("SelectedRowsSolve: row $r appears twice."))
            seen_row[r] = true
        end
        Urow = rowvals(f.U)
        Lrow = rowvals(f.L)
        for k in 1:n
            ru = nzrange(f.U, k)
            if isempty(ru) || Urow[last(ru)] != k
                throw(
                    ArgumentError(
                        "SelectedRowsSolve: the diagonal of U column $k is not stored.",
                    ),
                )
            end
            rl = nzrange(f.L, k)
            if isempty(rl) || Lrow[first(rl)] != k
                throw(
                    ArgumentError(
                        "SelectedRowsSolve: the diagonal of L column $k is not stored.",
                    ),
                )
            end
        end
        sel = invperm(f.p)[rows]
        seen = falses(n)
        stack = Vector{Int}()
        nodes = Vector{Int}()
        for k in sel
            seen[k] = true
            push!(nodes, k)
            push!(stack, k)
        end
        while !isempty(stack)
            k = pop!(stack)
            for idx in nzrange(f.L, k)
                m = Lrow[idx]
                if m != k && !seen[m]
                    seen[m] = true
                    push!(nodes, m)
                    push!(stack, m)
                end
            end
        end
        ut = SparseMatrixCSC(transpose(f.U))
        return new(
            f, Vector{Int}(rows), sel, invperm(f.q), sort(nodes; rev = true),
            ut.colptr, ut.rowval,
        )
    end
end

"""
    closure_size(s::SelectedRowsSolve) -> Int

The number of nodes in `s.norder`, the closure of the selected rows.
"""
function closure_size(s::SelectedRowsSolve)::Int
    return length(s.norder)
end

"""
    SelectedRowsWorkspace

Scratch buffers for one `selected_tsolve!` session, built from a
`SelectedRowsSolve` with `SelectedRowsWorkspace(s)`. `w` and `v` are the
solve vectors; they are all zero between calls. `mark`, `stamp`, `stack`,
`ptr`, and `post_f` drive the reachability search of one right-hand-side
column. Build one workspace per thread; a workspace is not thread-safe.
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

Iterative depth-first search from the seeds `qinv[r]`, the factored-system
positions of the stored rows `r` of column `j` of `B`, over the pattern
`(colptr, rowval)` of `transpose(U)`. From node `k` the search follows the
edges `rowval[colptr[k]:(colptr[k+1]-1)]` without `m == k`; a node counts as
visited when `ws.mark[m] == ws.stamp`, and `ws.stamp` increments once per call,
so nothing is cleared. The visit postorder lands in `ws.post_f[1:len]`;
`ws.post_f[len:-1:1]` is a topological order of the reach. Returns `len`.
"""
function _reach!(
    ws::SelectedRowsWorkspace,
    colptr::Vector{Int},
    rowval::Vector{Int},
    B::SparseMatrixCSC{Float64, Int},
    j::Int,
    qinv::Vector{Int},
)::Int
    ws.stamp += 1
    stamp = ws.stamp
    mark = ws.mark
    stack = ws.stack
    ptr = ws.ptr
    post_f = ws.post_f
    Brow = rowvals(B)
    len = 0
    top = 0
    for idx in nzrange(B, j)
        k = qinv[Brow[idx]]
        if mark[k] != stamp
            mark[k] = stamp
            ptr[k] = colptr[k]
            top += 1
            stack[top] = k
            @inbounds while top >= 1
                kk = stack[top]
                e = ptr[kk]
                if e <= colptr[kk + 1] - 1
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
    end
    return len
end

"""
    selected_tsolve!(X, s, B, ws) -> Nothing

Solve the transposed systems `Aᵀ X[:, j] = B[:, j]` for every column of the
sparse right-hand side `B`, where `A` is the matrix factored by `s`, and write
the selected rows of each solution into `X`. Only the rows `s.rows` are written.
The work for one column of `B` scales with the structural reach of that column
through `transpose(U)`; the factor values are read from `s.f` at call time, so
a values-only refresh of the factors needs no rebuild. Not thread-safe.

Errors: `DimensionMismatch` when `size(X)` is not
`(length(s.rows), size(B, 2))`, when `size(B, 1)` differs from the dimension,
or when any vector of `ws` does not have length `n`.
"""
function selected_tsolve!(
    X::Matrix{Float64},
    s::SelectedRowsSolve,
    B::SparseMatrixCSC{Float64, Int},
    ws::SelectedRowsWorkspace,
)::Nothing
    f = s.f
    n = size(f.L, 1)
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
    Urow = rowvals(f.U)
    Uvals = nonzeros(f.U)
    Lrow = rowvals(f.L)
    Lvals = nonzeros(f.L)
    Brow = rowvals(B)
    Bvals = nonzeros(B)
    w = ws.w
    v = ws.v
    sel = s.sel
    Rs = f.Rs
    norder = s.norder
    post_f = ws.post_f
    ut_colptr = s.ut_colptr
    ut_rowval = s.ut_rowval
    qinv = s.qinv
    @inbounds for j in 1:size(B, 2)
        nf = _reach!(ws, ut_colptr, ut_rowval, B, j, qinv)
        for idx in nzrange(B, j)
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
        for i in 1:length(sel)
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
    return nothing
end
