# Homework 3: programming exercise (norms and numerical derivatives)

Code: `p_norms_derivatives.py` (run `python p_norms_derivatives.py`; it prints the results below and saves `hw3_norms.png` and `hw3_fd_errors.png`).

## (a) Norms
Figure: `hw3_norms.png` (the l1 unit circle is a diamond, l2 a circle, l-infinity a square).
With 10 000 equally spaced unit vectors u = (cos t, sin t):

| quantity | smallest | largest | best constants in the theorem |
|---|---|---|---|
| ‖u‖₁ | 1.000000 | 1.414214 | 1 and √2 |
| ‖u‖∞ | 0.707107 | 1.000000 | 1/√2 and 1 |

So ‖x‖₂ ≤ ‖x‖₁ ≤ √2‖x‖₂ and (1/√2)‖x‖₂ ≤ ‖x‖∞ ≤ ‖x‖₂ are attained, i.e. the constants are the best possible
(the minimum of ‖u‖₁ is at the axes, the maximum at t = π/4; for ‖u‖∞ the other way round). The grid contains
t = 0 and t = π/4, so the extreme values are hit exactly.

## (b) `numerical_jacobian(F, x, h=1e-6)`
Central differences, column j = (F(x + h e_j) − F(x − h e_j)) / (2h). Largest absolute error over 5 random points:

| check | largest abs. error |
|---|---|
| Problem 7(a), F(x,y) = (x + y², xy) | 2.1e-10 |
| Problem 7(c), σ(Wx + b) (sigmoid) | 9.0e-11 |
| Problem 8(c), ∇L for the logistic model | 1.2e-10 |

All are of order 1e-10, as expected for h = 1e-6 (truncation error ~h² and rounding error ~1e-16/h). The hand values also check out:
Df(1,1) = ¼·[[1,2],[−1,1]] with det = 3/16, and ∇L = (−0.25, −0.5) for x = (1,2), w = (1,−0.5), y = 1.

## (c) Forward vs. central differences for u(x) = x³ at x = 1
Figure: `hw3_fd_errors.png` (log-log).

* For h between 1e-1 and 1e-5, the fitted slopes are **1.00 (forward)** and **2.00 (central)**, matching Proposition 2.9:
  forward error ≤ (M₂/2)h, central error ≤ (M₃/6)h². For this u the errors are exactly 3h + h² and h².
* For smaller h the errors grow again. Rounding error: the computed values u(1±h) are accurate only to about ε·|u| ≈ 1e-16, and the
  difference quotient divides by h (or 2h), so the rounding error is about ε/h. Subtracting two nearly equal numbers loses digits (cancellation).
* The total error is truncation (~h or ~h²) plus rounding (~ε/h). It is smallest where they balance:
  forward at h ≈ √ε ≈ 1e-8 (observed minimum at h = 1e-8, error 4e-9), and
  central at h ≈ ε^{1/3} ≈ 1e-5 (observed minimum at h = 1e-6, error 8e-11; the error is flat, ~1e-10, for h from 1e-5 to 1e-7).
  At h = 1e-12 the errors are ~1e-4 – 3e-4.
* Practical rule: central differences with h ≈ 1e-5 – 1e-6 for double precision.
