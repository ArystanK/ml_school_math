# Notes for Programming Exercises (homework: P3, P6, P12, P15, P16)

Run each file as `python p03.py` etc. (needs NumPy; p06 and p12 also need Matplotlib and save a PNG next to the script).

## p3
`rref` uses partial pivoting; `rank`, `null_space_basis` (one vector per free variable) and `col_space_basis` (pivot columns of the *original* matrix) are built on it. Both given examples match. On 20 random 5x7 matrices, `A @ v ~ 0` for every null space vector, rank + nullity = 7, and the rank agrees with `np.linalg.matrix_rank`. For a 6x8 matrix of rank 4 (product of 6x4 and 4x8) it finds rank 4 and a 4-dimensional null space.

## p6
`plot_transformation(A)` draws the unit square, grid and the letter F before and after A (the image of a shape P is `P @ A.T`). It reproduces the four panels (stretch, rotation, reflection, shear) and also the singular matrix [[1,2],[2,4]], whose image collapses onto a line. The shoelace area of the image of the unit square (corners listed counterclockwise) equals det(A) including the sign for all of them: 2, 1, -1, 1, 0, and 5 for [[3,1],[1,2]]. The reflection gives -1 because it reverses the orientation of the corners.

## p12
`dual_basis(P)` returns the rows of P^(-1), computed with my own Gauss-Jordan inverse. The checks pass: r_i b_j = delta_ij, and x = sum (r_i x) b_i.

If the columns of C are the coefficient vectors of L_0..L_d, then (V C)_{kj} = L_j(t_k). The defining condition L_j(t_k) = delta_{jk} says V C = I, so C = V^(-1). For the nodes -1, 0, 1 the columns are [0, -1/2, 1/2], [1, 0, -1], [0, 1/2, 1/2], i.e. (x^2 - x)/2, 1 - x^2, (x^2 + x)/2.

sin(3t) at 9 equally spaced nodes on [-1, 1]: the interpolant is very close (max error about 8e-4). 1/(1+t^2) at 21 equally spaced nodes on [-5, 5]: the polynomial passes through all nodes but oscillates wildly near the ends; its maximum error is about 60 although f never exceeds 1 (Runge's phenomenon). To keep the monomial Vandermonde matrix well conditioned, the nodes are rescaled to [-1, 1] before inverting; the polynomial is the same.

## p15
T = np.arange(24).reshape(2,3,4): `T[i,j,k]` equals `T.reshape(-1)[12i+4j+k]`. The unfoldings 2x12 and 3x8 (and also 4x6) all have rank 2. All the einsum operations of the table agree with `@`, `np.trace`, `np.outer`, `.T`. For 100 batched 4x4 matrices, one einsum call each for the traces and the products matches the Python loop and is faster (about 0.02 ms vs 0.17 ms on my machine).

`(A @ X @ B.T).reshape(-1) == np.kron(A, B) @ X.reshape(-1)` holds. For 100x100 A and B, `np.kron(A, B)` is 10000x10000: 10^8 numbers (about 800 MB in float64), while A, B, X and AXB^T together need only 4*10^4. Computing A X B^T directly takes two 100x100 matrix products (2*10^6 multiplications), while the Kronecker matrix times a vector takes 10^8. The slices `T[:, :, k]` of `rank_one(u, v, w)` equal `w[k] * u v^T`, so the slices are multiples of one matrix.

## p16
`lu` stores the multipliers in L and updates the rest of the matrix (the Schur complement); it matches the LU example in the notes (L = [[1,0,0],[2,1,0],[4,3,1]], U = [[2,1,1],[0,1,1],[0,0,2]]) and `L @ U = A` on random 6x6 matrices. `solve_lu` (forward then back substitution) agrees with `np.linalg.solve` on random systems and gives (1, 2, 1) for the notes' example.

For A = [[1e-17, 1], [1, 1]], b = (1, 2) the solver without pivoting returns (0, 1) instead of about (1, 1). The multiplier is 1e17, so u_22 = 1 - 1e17 and the right-hand side 2 - 1e17 are both rounded to -1e17; the information "1" and "2" is lost, x_2 = 1, and then x_1 = (1 - 1)/1e-17 = 0. With partial pivoting (`lu_pivot`: swap the rows first) the multiplier is 1e-17 and the answer is (1, 1).

Sherman-Morrison: adding 100 rows one at a time to X (200x50) and updating (X^T X)^(-1) gives the same matrix as the inverse from scratch (max difference about 7e-18). Timings on my machine: one inverse from scratch about 6 ms; 100 updates (including the first inverse) about 6 ms; recomputing from scratch after every new row about 520 ms. Each update costs O(n^2), a new inverse O(n^3).
