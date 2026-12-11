# Results

All results come from the `full` profile described in Section 4. Errors are relative $L^2$ errors unless stated otherwise, and all times are wall-clock times on one CPU thread.

## Clean forward problems

*Projectile.* The classical solvers reach high accuracy in milliseconds (Table 1 and Figure 2). RK4 with five steps gives a relative error of $4.4\times10^{-5}$ in 0.17 ms, and with 200 steps $1.4\times10^{-11}$. SciPy's adaptive RK45 gives $3.6\times10^{-5}$ at a tolerance of $10^{-3}$. The PINN, trained for 58.8 s on average (range 55.8 to 66.9 s), reaches a mean error of $3.8\times10^{-4}$ (range $1.1\times10^{-4}$ to $7.0\times10^{-4}$ over five seeds). Even the cheapest classical settings are therefore more accurate than the PINN: RK4 with five steps has an error 9 times smaller and takes about 350,000 times less time. Figure 4 shows the trajectory of the PINN run with the lowest error ($1.1\times10^{-4}$) beside the reference and RK4 with ten steps. In that run the PINN position error stays below $5.5\times10^{-3}$ m over the 2.5 s of flight, while the RK4 error with ten steps stays below $9.8\times10^{-5}$ m after the first step.

| Method | Setting | MSE (m²) | Rel. $L^2$ error | Time (s) |
| :-------------------------- | :-------------- | ------------------: | ----------------------------: | --------------: |
| RK4 (fixed step) | 5 steps | $8.01\times10^{-7}$ | $4.36\times10^{-5}$ | $1.66\times10^{-4}$ |
| RK4 (fixed step) | 10 steps | $2.60\times10^{-9}$ | $2.50\times10^{-6}$ | $3.22\times10^{-4}$ |
| RK4 (fixed step) | 20 steps | $9.12\times10^{-12}$ | $1.49\times10^{-7}$ | $6.27\times10^{-4}$ |
| RK4 (fixed step) | 40 steps | $3.36\times10^{-14}$ | $9.06\times10^{-9}$ | $1.23\times10^{-3}$ |
| RK4 (fixed step) | 100 steps | $2.13\times10^{-17}$ | $2.28\times10^{-10}$ | $3.09\times10^{-3}$ |
| RK4 (fixed step) | 200 steps | $8.21\times10^{-20}$ | $1.42\times10^{-11}$ | $6.22\times10^{-3}$ |
| SciPy RK45 (adaptive) | rtol=0.001 | $5.41\times10^{-7}$ | $3.64\times10^{-5}$ | $1.06\times10^{-3}$ |
| SciPy RK45 (adaptive) | rtol=1e-06 | $7.45\times10^{-12}$ | $1.35\times10^{-7}$ | $1.64\times10^{-3}$ |
| SciPy RK45 (adaptive) | rtol=1e-09 | $1.96\times10^{-17}$ | $2.19\times10^{-10}$ | $3.97\times10^{-3}$ |
| PINN (mean ± SD, 5 seeds) | default network | $8.19\times10^{-5}$ | $3.76\times10^{-4}$ ± $2.72\times10^{-4}$ | 58.8 |

: Projectile, clean problem: accuracy and computation time. The PINN time is training time.

![Projectile: relative error against the time needed to obtain the solution, on logarithmic axes. Each blue point is one PINN seed (training time); the classical solvers are shown for each step count or tolerance.](figures/fig_proj_acc_time.png){width=75%}

*Heat equation.* The picture is similar (Table 2 and Figure 3). FTCS reaches $4.9\times10^{-4}$ on 21 nodes in 1.8 ms, $7.9\times10^{-5}$ on 51 nodes and $2.0\times10^{-5}$ on 101 nodes, and Crank–Nicolson reaches $1.8\times10^{-4}$ and $4.6\times10^{-5}$ on 51 and 101 nodes. The PINN has a mean error of $4.5\times10^{-4}$ (range $3.3\times10^{-4}$ to $6.9\times10^{-4}$) after 170.8 s of training (range 165.4 to 174.9 s). This is close to FTCS on 21 nodes ($4.9\times10^{-4}$, which took 96,000 times less time) and better than FTCS on 11 nodes ($1.9\times10^{-3}$) and than Crank–Nicolson on 11 and 21 nodes ($9.9\times10^{-3}$ and $2.2\times10^{-3}$). It is worse than both schemes on 51 and 101 nodes. Figure 5 shows that the PINN field cannot be told apart from the exact solution by eye; the largest absolute error in the plotted run is $1.1\times10^{-3}$, at $x = 1$ and early times.

Evaluating a trained network is cheap. A forward pass over the evaluation grid takes 0.22 ms for the projectile and 10.6 ms for the heat problem, but this does not offset a training time of one to three minutes when a classical solution takes milliseconds.

| Method | Setting | MSE | Rel. $L^2$ error | Time (s) |
| :-------------------------- | :-------------- | ------------------: | ----------------------------: | --------------: |
| FDM explicit (FTCS) | nx=11 | $4.31\times10^{-7}$ | $1.91\times10^{-3}$ | $6.23\times10^{-4}$ |
| FDM explicit (FTCS) | nx=21 | $2.99\times10^{-8}$ | $4.92\times10^{-4}$ | $1.78\times10^{-3}$ |
| FDM explicit (FTCS) | nx=51 | $7.98\times10^{-10}$ | $7.92\times10^{-5}$ | $1.20\times10^{-2}$ |
| FDM explicit (FTCS) | nx=101 | $5.05\times10^{-11}$ | $1.98\times10^{-5}$ | $4.48\times10^{-2}$ |
| FDM Crank-Nicolson | nx=11 | $1.15\times10^{-5}$ | $9.87\times10^{-3}$ | $2.67\times10^{-3}$ |
| FDM Crank-Nicolson | nx=21 | $6.13\times10^{-7}$ | $2.23\times10^{-3}$ | $2.94\times10^{-3}$ |
| FDM Crank-Nicolson | nx=51 | $4.29\times10^{-9}$ | $1.84\times10^{-4}$ | $2.95\times10^{-3}$ |
| FDM Crank-Nicolson | nx=101 | $2.70\times10^{-10}$ | $4.59\times10^{-5}$ | $8.13\times10^{-3}$ |
| PINN (mean ± SD, 5 seeds) | default network | $2.80\times10^{-8}$ | $4.50\times10^{-4}$ ± $1.38\times10^{-4}$ | 170.8 |

: Heat equation, clean problem: accuracy and computation time. The PINN time is training time.

![Heat equation: relative error against the time needed to obtain the solution, on logarithmic axes. Each blue point is one PINN seed (training time).](figures/fig_heat_acc_time.png){width=75%}

![Projectile, clean problem. Left: reference trajectory, PINN (the best of five seeds) and RK4 with ten steps. Right: position error over time on a logarithmic axis.](figures/fig_proj_traj.png){width=95%}

![Heat equation, clean problem. The exact solution, one PINN run (relative error $4.1\times10^{-4}$), and the absolute difference between them.](figures/fig_heat_fields.png){width=100%}

## Noisy sparse data

*Projectile.* With exact sensor readings the cubic spline is the most accurate method ($2.6\times10^{-6}$), followed by the polynomial fit ($1.4\times10^{-4}$), the PINN ($4.3\times10^{-4}$) and the data-only network ($1.6\times10^{-3}$). Noise reverses this order (Table 3 and Figure 6). At 5% noise the PINN error is $3.1\times10^{-3}$, against $1.2\times10^{-2}$ for the best baseline, the polynomial fit. At 10% noise it is $9.1\times10^{-3}$, against $3.3\times10^{-2}$. The PINN had a lower error than every baseline in all 10 noise draws at both noise levels. The spline is the most sensitive to noise, going from $2.6\times10^{-6}$ to $2.0\times10^{-2}$ and $4.9\times10^{-2}$. Figure 8 shows one 10% noise draw: the spline and the data-only network follow the noisy readings, while the PINN stays close to the true trajectory.

| Noise | Method | Rel. $L^2$ error | Runs |
| :-------- | :---------------------------------- | --------------------------------------------: | --------: |
| 0% | PINN (physics + data) | $4.28\times10^{-4}$ ± $2.63\times10^{-4}$ | 10 |
| 0% | NN regression (data only) | $1.62\times10^{-3}$ ± $7.48\times10^{-4}$ | 10 |
| 0% | Cubic spline interpolation | $2.58\times10^{-6}$ ± $0$ | 10 |
| 0% | Polynomial regression (deg 4) | $1.44\times10^{-4}$ ± $0$ | 10 |
| 5% | PINN (physics + data) | $3.14\times10^{-3}$ ± $1.12\times10^{-3}$ | 10 |
| 5% | NN regression (data only) | $1.34\times10^{-2}$ ± $3.79\times10^{-3}$ | 10 |
| 5% | Cubic spline interpolation | $2.00\times10^{-2}$ ± $5.52\times10^{-3}$ | 10 |
| 5% | Polynomial regression (deg 4) | $1.22\times10^{-2}$ ± $3.44\times10^{-3}$ | 10 |
| 10% | PINN (physics + data) | $9.05\times10^{-3}$ ± $3.78\times10^{-3}$ | 10 |
| 10% | NN regression (data only) | $4.05\times10^{-2}$ ± $1.16\times10^{-2}$ | 10 |
| 10% | Cubic spline interpolation | $4.90\times10^{-2}$ ± $9.41\times10^{-3}$ | 10 |
| 10% | Polynomial regression (deg 4) | $3.34\times10^{-2}$ ± $1.38\times10^{-2}$ | 10 |

: Projectile with sparse noisy sensors: relative $L^2$ error of the position, mean ± SD over noise draws.

![Projectile: error against sensor noise, on a logarithmic axis. Points are means over ten noise draws and bars show one standard deviation.](figures/fig_proj_noise.png){width=75%}

*Heat equation.* The heat sensors give only 40 readings, and both baselines are inaccurate even without noise: the bicubic interpolation has an error of $3.4\times10^{-2}$ and the data-only network $5.0\times10^{-2}$ (Table 4 and Figure 7). The PINN error is $1.3\times10^{-3}$, $1.4\times10^{-3}$ and $1.9\times10^{-3}$ at 0%, 5% and 10% noise. At 5% and 10% noise the best baseline has an error of $4.1\times10^{-2}$ and $5.4\times10^{-2}$, about 30 and 29 times the PINN error, and the PINN was better in all 5 noise draws at both levels. Figure 9 shows the temperature profile at one time for a 10% noise draw.

| Noise | Method | Rel. $L^2$ error | Runs |
| :-------- | :---------------------------------- | --------------------------------------------: | --------: |
| 0% | PINN (physics + data) | $1.30\times10^{-3}$ ± $1.11\times10^{-3}$ | 5 |
| 0% | NN regression (data only) | $5.01\times10^{-2}$ ± $1.54\times10^{-2}$ | 5 |
| 0% | Bicubic interpolation | $3.41\times10^{-2}$ ± $0$ | 5 |
| 5% | PINN (physics + data) | $1.37\times10^{-3}$ ± $6.46\times10^{-4}$ | 5 |
| 5% | NN regression (data only) | $5.28\times10^{-2}$ ± $1.35\times10^{-2}$ | 5 |
| 5% | Bicubic interpolation | $4.14\times10^{-2}$ ± $3.58\times10^{-3}$ | 5 |
| 10% | PINN (physics + data) | $1.89\times10^{-3}$ ± $7.51\times10^{-4}$ | 5 |
| 10% | NN regression (data only) | $5.45\times10^{-2}$ ± $9.32\times10^{-3}$ | 5 |
| 10% | Bicubic interpolation | $5.69\times10^{-2}$ ± $3.02\times10^{-3}$ | 5 |

: Heat equation with sparse noisy sensors: relative $L^2$ error, mean ± SD over noise draws.

![Heat equation: error against sensor noise, on a logarithmic axis. Points are means over five noise draws and bars show one standard deviation.](figures/fig_heat_noise.png){width=75%}

![Projectile: reconstruction of the trajectory from ten position sensors with 10% noise, for one noise draw.](figures/fig_proj_fit.png){width=70%}

![Heat equation: temperature profile at one time reconstructed from 40 sensor readings with 10% noise, for one noise draw.](figures/fig_heat_fit.png){width=70%}

## Hyper-parameter study

*Projectile.* All 36 runs with $\tanh$ succeeded. Their median error was $2.7\times10^{-4}$ and the worst was $6.4\times10^{-4}$ (Table 5 and Figure 10). The median error varied little between settings, from $1.4\times10^{-4}$ (4 layers, 500 points) to $3.8\times10^{-4}$ (6 layers, 50 points), a factor of 2.7. With ReLU, 4 of 36 runs failed, all of them with two layers and 200 or 500 collocation points (two of three seeds each), and the median error over all ReLU runs was $6.2\times10^{-3}$.

| Activation | Layers | 50 points | 100 points | 200 points | 500 points |
| :------------ | :-------- | --------------------: | --------------------: | --------------------: | --------------------: |
| tanh | 2 | $2.2\times10^{-4}$ (0/3) | $2.9\times10^{-4}$ (0/3) | $1.8\times10^{-4}$ (0/3) | $1.7\times10^{-4}$ (0/3) |
| tanh | 4 | $3.3\times10^{-4}$ (0/3) | $3.0\times10^{-4}$ (0/3) | $1.6\times10^{-4}$ (0/3) | $1.4\times10^{-4}$ (0/3) |
| tanh | 6 | $3.8\times10^{-4}$ (0/3) | $3.5\times10^{-4}$ (0/3) | $2.7\times10^{-4}$ (0/3) | $3.6\times10^{-4}$ (0/3) |
| relu | 2 | $7.4\times10^{-3}$ (0/3) | $2.4\times10^{-2}$ (0/3) | $5.8\times10^{-2}$ (2/3) | $5.5\times10^{-2}$ (2/3) |
| relu | 4 | $9.2\times10^{-3}$ (0/3) | $4.9\times10^{-3}$ (0/3) | $3.9\times10^{-3}$ (0/3) | $2.8\times10^{-3}$ (0/3) |
| relu | 6 | $2.6\times10^{-3}$ (0/3) | $4.9\times10^{-3}$ (0/3) | $4.7\times10^{-3}$ (0/3) | $4.0\times10^{-3}$ (0/3) |

: Projectile, hyper-parameter study: median relative $L^2$ error over three seeds, with the number of failed runs (error above 5%) in brackets.

![Projectile: error against the number of collocation points for each depth and activation. Markers show the median over three seeds and the shaded band shows their range. The dashed line is the 5% failure threshold.](figures/fig_proj_hyper.png){width=100%}

*Heat equation.* All 36 runs with ReLU failed, with errors between 1.06 and 1.53, and all 36 runs with $\tanh$ succeeded (Table 6 and Figure 11). For $\tanh$ the error fell as collocation points were added. With four layers the median error was $2.9\times10^{-3}$ at 500 points, $8.5\times10^{-4}$ at 1000, $4.1\times10^{-4}$ at 2000 and $3.8\times10^{-4}$ at 5000. The step from 2000 to 5000 points brought little gain ($4.1\times10^{-4}$ to $3.8\times10^{-4}$) while the median training time rose from 168 s to 390 s. Four layers gave the lowest error at every collocation count, with two layers ($2.7\times10^{-3}$ at 5000 points) and six layers ($1.4\times10^{-3}$) both higher at that count, so depth did not help monotonically. The best setting was 4 layers with 5000 points, with a median error of $3.8\times10^{-4}$.

Training time grew with depth and with the number of collocation points, from a median of 34 s to 95 s for the projectile and from 25 s to 496 s for the heat problem. The failed ReLU runs on the heat problem did not end with a large loss: their median final loss was $8.2\times10^{-4}$, against $2.0\times10^{-4}$ for $\tanh$.

| Activation | Layers | 500 points | 1000 points | 2000 points | 5000 points |
| :------------ | :-------- | --------------------: | --------------------: | --------------------: | --------------------: |
| tanh | 2 | $5.6\times10^{-3}$ (0/3) | $2.9\times10^{-3}$ (0/3) | $2.7\times10^{-3}$ (0/3) | $2.7\times10^{-3}$ (0/3) |
| tanh | 4 | $2.9\times10^{-3}$ (0/3) | $8.5\times10^{-4}$ (0/3) | $4.1\times10^{-4}$ (0/3) | $3.8\times10^{-4}$ (0/3) |
| tanh | 6 | $3.8\times10^{-3}$ (0/3) | $2.2\times10^{-3}$ (0/3) | $1.6\times10^{-3}$ (0/3) | $1.4\times10^{-3}$ (0/3) |
| relu | 2 | $1.2\times10^{0}$ (3/3) | $1.5\times10^{0}$ (3/3) | $1.2\times10^{0}$ (3/3) | $1.5\times10^{0}$ (3/3) |
| relu | 4 | $1.5\times10^{0}$ (3/3) | $1.5\times10^{0}$ (3/3) | $1.5\times10^{0}$ (3/3) | $1.5\times10^{0}$ (3/3) |
| relu | 6 | $1.5\times10^{0}$ (3/3) | $1.5\times10^{0}$ (3/3) | $1.5\times10^{0}$ (3/3) | $1.5\times10^{0}$ (3/3) |

: Heat equation, hyper-parameter study: median relative $L^2$ error over three seeds, with the number of failed runs (error above 5%) in brackets.

![Heat equation: error against the number of collocation points for each depth and activation. Markers show the median over three seeds and the shaded band shows their range. The dashed line is the 5% failure threshold.](figures/fig_heat_hyper.png){width=100%}

## Training convergence

Figures 12 and 13 show the error of the default PINN against the training iteration for each of the five seeds. Across the five seeds the error first drops below 1% after 200 to 1000 iterations for the projectile and after 1800 to 3000 iterations for the heat problem. At the end of the Adam phase the mean error was $7.7\times10^{-4}$ for the projectile (range $2.8\times10^{-4}$ to $1.6\times10^{-3}$) and $2.7\times10^{-3}$ for the heat problem (range $2.2\times10^{-3}$ to $3.6\times10^{-3}$). The L-BFGS phase lowered the error for all five heat seeds, to the range $3.3\times10^{-4}$ to $6.9\times10^{-4}$. For the projectile it lowered the error for two of five seeds, for example from $1.6\times10^{-3}$ to $1.1\times10^{-4}$ for seed 0, and left the other three unchanged; the L-BFGS result is kept only when it lowers the loss.

![Projectile: relative error of the default PINN against the training iteration for five seeds. The last 1 000 iterations are L-BFGS.](figures/fig_proj_conv.png){width=70%}

![Heat equation: relative error of the default PINN against the training iteration for five seeds. The last 1 000 iterations are L-BFGS.](figures/fig_heat_conv.png){width=70%}

