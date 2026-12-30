# Reuse a Sparse Factorization

Use this guide when you solve many systems `A * x = b` whose matrices have the same sparsity
pattern and different values. A [`LinearSolverCache`](@ref) keeps the work that depends on the
pattern.

```julia
using PowerNetworkMatrices
import PowerNetworkMatrices as PNM
```

## Factor and solve

Build a cache for the pattern, factor each matrix, and solve in place. `PNM.solve!` is not
exported: write it with the module name.

```@example reuse
using PowerNetworkMatrices, SparseArrays
import PowerNetworkMatrices as PNM

A = sparse([4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0])
b = [1.0, 2.0, 3.0]
F = LinearSolverCache(linear_solver_backend("KLU"), A)
factor!(F, A)
x = PNM.solve!(F, copy(b))
```

`factor!` copies what it needs from `A`. You can change `A` afterwards; `F` still solves the
old matrix.

## The contract

`factor!` returns which pivots it used:

| Result              | Meaning                                                           |
|:------------------- |:----------------------------------------------------------------- |
| `Pivoting.FRESH`    | There were no pivots to test. The call selected them.             |
| `Pivoting.REUSED`   | The current pivots passed the test. The call does not allocate.   |
| `Pivoting.REPLACED` | The current pivots failed the test. The call selected new pivots. |

Only KLU reuses pivots. The other backends always return `FRESH`. Apple Accelerate and MKL Pardiso
test each factor with one solve.

| Case                                                   | What happens                                                  |
|:------------------------------------------------------ |:------------------------------------------------------------- |
| The matrix is singular (not for `"SparseQR"`)          | `SingularException`. `F` then has no factor.                  |
| A `NaN` or `Inf` in the matrix                         | `ArgumentError`. `F` then has no factor.                      |
| Another size or another pattern                        | `DimensionMismatch` or `ArgumentError`. `F` keeps its factor. |
| `PNM.solve!` without a factor                          | `ErrorException`. It never returns an old result.             |
| A second task uses `F` while a first one does          | `ErrorException`.                                             |
| An index out of range or a duplicate in `last_columns` | `ArgumentError`.                                              |
| A column in two pairs of `exchange`, or out of range   | `ArgumentError`.                                              |
| `fresh = true` with a non-empty `exchange`             | `ArgumentError`.                                              |

After a `SingularException`, `F` has no KLU pivots. The next `factor!` tests the held order
again, and returns `REUSED` or `REPLACED`. Without a held order for the sequence, it returns
`FRESH`.

A matrix is singular when a pivot is exactly zero, or when a probe solve fails. The probe solves
`A * x = A * v` for a known `v` and compares `x` with `v`. KLU probes only new pivots with a
ratio below `eps(Float64)`. Apple Accelerate and MKL Pardiso probe every factorization.

On Apple Accelerate and MKL Pardiso, the probe also rejects a regular matrix whose condition
number is above about 1e11 to 1e12. KLU can reject a regular matrix whose rows and columns both
have scales that differ by a factor of 1e16 or more. A matrix that is singular within rounding
can still pass. When you need a given accuracy, check the residual.

The pivot test has two parts. The first part compares the smallest pivot with the largest one. It
rejects a ratio far below the ratio of the factorization that selected the pivots, or below
`eps(Float64)`. The scales of the rows and columns can hide a bad pivot from this ratio.

The second part is a probe solve, which measures the backward error of each row. It rejects an
error above 1e-10 that is also more than 10 times the error of the factorization that selected the
pivots, and each error above 1e-6. A held order needs the probe solve only when a pivot is more
than 1e5 times smaller than another value of its row or column.

The test is not a bound on the error of a solution. One probe vector can miss an error, and an
unknown whose column is much smaller than the others can have a large relative error although the
residual is small. Use [`solve_w_refinement`](@ref) when the matrix is ill-conditioned.

## Hold an elimination order

[`remember_order!`](@ref) makes an elimination order from one matrix and keeps it in the cache.
Later factorizations test this order first, and do less work than a new factorization. Only a
`Float64` KLU cache holds an order. The other caches check the arguments and keep nothing, so
the same code works on each backend.

`last_columns` names the columns to eliminate last. Use it for a column whose diagonal is zero
for some values.

```@example reuse
remember_order!(F, A; last_columns = [3])
factor!(F, A)
```

Call [`start_sequence!`](@ref) before the matrices of one independent solve. Its results then
do not depend on what the cache did before. On Apple Accelerate, two factorizations of one matrix can
still differ in the last bits, because the library uses several threads.

```@example reuse
start_sequence!(F)
factor!(F, A)
```

If two columns exchange their roles for one solve, give the pairs as `exchange`. The next
`start_sequence!` returns to the held order. The pairs only save work. Without them the pivot
test decides, and a call that rejects the held order returns `REPLACED`. `fresh = true` ignores
the held order for one whole sequence.

## Several tasks

One cache is for one task. [`worker_cache`](@ref) gives each other task its own cache with the
same held order. Make the order first, then the workers. A failed pivot test in one worker does
not change the other workers.

```@example reuse
matrices = [A + k * sparse(1.0 * [1 0 0; 0 1 0; 0 0 1]) for k in 1:4]
tasks = map(matrices) do M
    worker = worker_cache(F)
    Threads.@spawn begin
        start_sequence!(worker)
        factor!(worker, M)
        PNM.solve!(worker, copy(b))
    end
end
fetch.(tasks)
```

## Singular matrices and least squares

The `"SparseQR"` backend gives a least-squares solution. Use it when the matrix can be singular, or
when it has more rows than columns. PNM never changes to this backend: you select it.

```@example reuse
S = sparse([2.0 -1.0 -1.0; -1.0 2.0 -1.0; -1.0 -1.0 2.0])
Q = LinearSolverCache(linear_solver_backend("SparseQR"), S)
factor!(Q, S)
PNM.solve!(Q, [1.0, 0.0, -1.0])
```

`PNM.solve!(F, b)` needs a square matrix. For a matrix with more rows than columns, give the
solution its own vector: `PNM.solve!(x, F, b)`.

The factorization drops the columns that depend on others. The tolerance is relative to the
largest column, so scale the columns if their sizes are very different. The cache holds `Float64`
values only. SuiteSparseQR allocates its own workspace in each `factor!` and `PNM.solve!`.

## Other operations

  - [`tsolve!`](@ref) solves with the transpose of `A`. KLU only.
  - [`condest!`](@ref) estimates the condition number of `A`. `Float64` KLU only.
  - [`HalfSolves`](@ref) computes `c' * inv(A) * b` for many sparse `c` and `b`. KLU only.
