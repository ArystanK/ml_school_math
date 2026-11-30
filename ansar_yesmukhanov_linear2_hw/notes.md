# Notes for Programming Exercises (Lecture 2 homework: P10, P11)

Run each file as `python p10.py` or `python p11.py` (needs NumPy and Matplotlib). The plots are saved as PNG files next to the script.

## p10
The image is `sin(x) cos(y) + x/10` on a 200x300 grid plus noise of standard deviation 0.05. The singular values (`p10_singular_values.png`) decay very fast: sigma_1 = 130.0, sigma_2 = 77.2, and then they drop to about 1.5 and stay there (sigma_50 / sigma_1 is about 0.008). This is expected: `sin(x) cos(y)` and `x/10` are both rank one, so the image is a rank-2 matrix plus noise, and the noise gives the flat tail of singular values.

For k = 1, 5, 20, 50 (`p10_approximations.png`), `norm(A - A_k)` equals sqrt(sigma_{k+1}^2 + ... + sigma_r^2) exactly (Eckart-Young): 78.16, 11.86, 10.54, 8.25. The error is already small at k = 5 and then decreases slowly, because the remaining singular values only describe noise. The storage ratio k(m+n+1)/(mn) is 0.008, 0.042, 0.167, 0.418. So k = 2 or 3 would already be a good compression here, and larger k mostly stores noise.

`np.linalg.norm(A, 2)` equals sigma_1, and `||A||_F^2` equals the sum of sigma_i^2 (both checks print True).

## p11
500 points from N((2, -1), C) with C = [[3, 1.5], [1.5, 1]]. After centering, the eigenvectors of S = X^T X / N (`np.linalg.eigh`) and the right singular vectors of X (`np.linalg.svd`) agree up to sign, and lambda_i = sigma_i^2 / N (eigenvalues 3.685 and 0.185). The sample directions are very close to the eigenvectors of the true C (largest difference of an entry 0.0014); the eigenvalues of C are 3.803 and 0.197, so the sample values are slightly off because N is finite.

The first principal component explains 95.2% of the variance (`p11_data_pc.png` shows the data with the two directions scaled by sqrt(lambda_i)). Projecting onto the first component (`p11_projection.png`) gives an average reconstruction error 0.184584, which equals lambda_2 (the smaller eigenvalue), as in the PCA theorem.

For 500 points near a 2-dimensional subspace of R^10, the eigenvalues of the covariance matrix (`p11_eigenvalues.png`) are 12.54 and 8.08, followed by eight values of about 0.002-0.003 (the noise level 0.05^2 = 0.0025). The sharp drop after the second eigenvalue shows that the data is essentially 2-dimensional: the first two components explain 99.9% of the variance.
