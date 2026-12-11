# Problems and methods

## Damped projectile (ODE)

The state of a projectile launched from the origin is $(x, y, v_x, v_y)$. With quadratic air drag it obeys

$$ \dot{x} = v_x, \qquad \dot{y} = v_y, \qquad \dot{v}_x = -k\,\lvert v\rvert\, v_x, \qquad \dot{v}_y = -g - k\,\lvert v\rvert\, v_y , $$

where $\lvert v\rvert = \sqrt{v_x^2 + v_y^2}$. The parameters are $g = 9.81\ \mathrm{m\,s^{-2}}$ and $k = 0.01\ \mathrm{m^{-1}}$ for the drag coefficient per unit mass. The launch speed is $v_0 = 30\ \mathrm{m\,s^{-1}}$ at an angle of $45^\circ$, and the solution is computed for $0 \le t \le T = 2.5\ \mathrm{s}$, during which the projectile stays above the ground.

Before training, the variables are made dimensionless with $\hat{t} = t/T$, $(\hat{x}, \hat{y}) = (x, y)/L$ and $(\hat{v}_x, \hat{v}_y) = (v_x, v_y)/v_0$, where $L = v_0 T = 75\ \mathrm{m}$. The equations keep the same form, with $\dot{\hat{v}}_x = -\kappa\,\lvert\hat{v}\rvert\,\hat{v}_x$ and $\dot{\hat{v}}_y = -\gamma - \kappa\,\lvert\hat{v}\rvert\,\hat{v}_y$, where the dimensionless drag number is $\kappa = k v_0 T = 0.75$ and the dimensionless gravity number is $\gamma = gT/v_0 = 0.8175$. The reference solution is computed with SciPy's DOP853 integrator [@virtanen2020] at a relative and absolute tolerance of $10^{-12}$ and sampled at 201 equally spaced times.

## Transient heat conduction (PDE)

In dimensionless form the temperature $u(x,t)$ in a rod of unit length satisfies

$$ u_t = u_{xx}, \qquad 0 < x < 1, \quad 0 < t \le 0.2 , $$

with both ends held at zero, $u(0,t) = u(1,t) = 0$, and the initial profile $u(x,0) = \sin(\pi x) + 0.5\sin(3\pi x)$. The exact solution is

$$ u(x,t) = e^{-\pi^2 t}\sin(\pi x) + 0.5\,e^{-9\pi^2 t}\sin(3\pi x). $$

For a physical rod of length $L_r$ and thermal diffusivity $D$, the dimensionless variables are $x = X/L_r$ and $t = D\tau/L_r^2$, where $X$ and $\tau$ are position and time in physical units. All errors are measured against this exact solution on a grid of 101 equally spaced positions and 101 equally spaced times.

## Classical solvers

For the projectile, RK4 is implemented from scratch with a fixed step of $h = T/n$, using $n = 5$, $10$, $20$, $40$, $100$ and $200$ steps. SciPy's adaptive RK45 is run with relative tolerance $10^{-3}$, $10^{-6}$ and $10^{-9}$, and with the absolute tolerance set to $10^{-3}$ times the relative tolerance.

For the heat equation, FTCS and Crank–Nicolson are implemented from scratch for grids of $n_x = 11$, $21$, $51$ and $101$ nodes. FTCS uses a time step that keeps $r \le 0.2$ on every grid, so the stability condition is always satisfied and the error reflects the spatial resolution. Crank–Nicolson uses $\Delta t = 0.1\,\Delta x$, reduced if necessary so that it is never larger than $T/100$, the spacing of the stored time snapshots, and solves each tridiagonal system with SciPy's banded solver.

## Physics-informed networks

Every network is a fully connected network with Xavier (Glorot) initialisation [@glorot2010], zero biases and a gain matched to the activation. The projectile network maps $\hat{t}$ to the four scaled state variables and has 4 hidden layers of 32 neurons. The heat network maps $(x, \hat{t})$ to $u$ and has 4 hidden layers of 50 neurons. The default activation is $\tanh$. Networks are implemented in PyTorch [@paszke2019] and trained in single precision.

*Projectile loss.* With $N_r = 200$ equally spaced collocation times, the residual loss is the mean squared residual of the four scaled equations. The initial-condition loss is the squared error of the full scaled initial state, which includes the launch velocity. The total loss is $\mathcal{L} = \mathcal{L}_r + 10\,\mathcal{L}_{ic}$, plus a data term of weight 1 when sensor data are used.

*Heat loss.* After scaling time to $\hat{t} = t/T$ the equation becomes $u_{\hat{t}} = c\,u_{xx}$ with $c = \alpha T = 0.2$. The residual is evaluated at $N_r = 2000$ collocation points drawn from a Latin hypercube in $(x, \hat{t})$, with the derivatives $u_{\hat t}$ and $u_{xx}$ obtained by automatic differentiation. The initial condition is imposed at 100 equally spaced values of $x$, and the boundary conditions at 100 times on each end. The total loss is $\mathcal{L} = \mathcal{L}_r + 10\,\mathcal{L}_{ic} + 10\,\mathcal{L}_{bc}$, plus a data term of weight 1 when sensor data are used.

*Optimisation.* Training uses Adam [@kingma2015] with an initial learning rate of $10^{-3}$ that decays exponentially to 5% of its initial value over the Adam phase, followed by L-BFGS [@liu1989] with a strong-Wolfe line search and a history of 50 steps. The L-BFGS result is kept only if it lowers the loss. The full profile uses 10 000 Adam iterations and up to 1 000 L-BFGS iterations for the projectile, and 8 000 and 1 000 for the heat problem. Adam provides robust early progress, and L-BFGS refines the solution once the loss is smooth.

## Noisy sparse-data experiment

To test robustness, each method receives sparse and noisy measurements instead of an exact specification of the problem.

For the projectile, 10 sensors report the position $(x, y)$ at equally spaced times between $0.05\,T$ and $T$. For the heat problem, 5 sensors at $x = 0.2$, $0.35$, $0.5$, $0.65$ and $0.8$ each report the temperature at 8 equally spaced times between $0.1\,T$ and $T$, giving 40 measurements. Zero-mean Gaussian noise is added with a standard deviation equal to 0%, 5% or 10% of the standard deviation of the clean sensor signal. For the projectile the noise level is set separately for the $x$ and $y$ signals. Each noise level is repeated with different random draws of the noise, 10 for the projectile and 5 for the heat problem, and the network initialisation changes with each draw.

Four kinds of method are compared. The *PINN* is trained on the equation, the initial and boundary conditions, and the sensor data. The *data-only network* has the same architecture and training schedule but no equation residual. For the projectile it receives the sensor data plus the known launch position at $t = 0$, and for the heat problem it receives the sensor data and the same initial and boundary condition terms as the PINN. The *interpolation* baselines are a cubic spline through the noisy projectile points and the launch point, and a bicubic spline on the tensor grid of the heat sensors extended with the exact initial and boundary values. For the projectile a *degree-4 polynomial* least-squares fit is added as a regression baseline. All methods are scored on the full evaluation grid against the exact or reference solution, not against the noisy data.

## Hyper-parameter study

On the clean problems, networks are trained with 2, 4 and 6 hidden layers; with $\tanh$ and ReLU activations; and with collocation counts of 50, 100, 200 and 500 (projectile) or 500, 1 000, 2 000 and 5 000 (heat). The width stays at 32 for the projectile and 50 for the heat problem. Every combination is trained with 3 random seeds. A run is counted as failed when its relative $L^2$ error exceeds 5% or is not a finite number.

## Error measures and timing

Accuracy is reported as the mean squared error and the relative $L^2$ error,

$$ \mathrm{MSE} = \frac{1}{n}\sum_{i=1}^{n}\left(\hat{u}_i - u_i\right)^2, \qquad \varepsilon_2 = \frac{\lVert \hat{u} - u\rVert_2}{\lVert u\rVert_2}, $$

where $\hat{u}$ is the computed solution, $u$ the reference solution and $n$ the number of evaluation points. For the projectile the error is computed for the position $(x, y)$, and the MSE is in $\mathrm{m^2}$. For the heat problem it is computed on the $101\times101$ space–time grid, and the classical solvers are compared with the exact solution at their own grid nodes.

For the classical solvers, the reported time is the median wall-clock time of repeated solves after a warm-up. For the PINN, the training time is the wall-clock time of the whole training run. In the clean-problem and hyper-parameter runs this includes the periodic error evaluations used to draw convergence curves. The inference time is the median time of a forward pass over the evaluation grid. All timings use a single CPU thread.

## Software and reproducibility

All code is written in Python with PyTorch [@paszke2019], NumPy and SciPy [@virtanen2020]. The experiments are run by one script with three profiles, and every random draw is controlled by a seed. The results reported here come from the `full` profile on a Google Colab CPU runtime. The runtime used PyTorch 2.14.1 (CPU build, no GPU) and Python 3.13.18, on the platform reported as `Linux-6.6.159+-x86_64-with-glibc2.39`, with one CPU thread. The run record does not store the processor model. The code, notebooks and raw results are available as described in the data availability statement.
