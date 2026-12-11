# Background

## Physics-informed neural networks

Consider a differential equation written as $\mathcal{N}[u](z) = 0$ for $z$ in a domain $\Omega$, with initial and boundary conditions $\mathcal{B}[u](z) = 0$ on the boundary of the space–time domain. For an ODE the coordinate $z$ is time $t$. For a PDE in one space dimension it is the pair $(x, t)$. A PINN represents the unknown solution by a fully connected network $u_\theta(z)$ with parameters $\theta$. Because $u_\theta$ is differentiable with respect to its input, automatic differentiation [@baydin2018] gives the exact derivatives of the network output, and the equation residual

$$ r_\theta(z) = \mathcal{N}[u_\theta](z) $$

can be evaluated at any point. The network is trained to make the residual small at a set of $N_r$ collocation points $z_i$ and to satisfy the initial and boundary conditions at $N_b$ points $z_j$. If measurements $\hat{u}_k$ are available at $N_d$ points $z_k$, a data term is added:

$$ \mathcal{L}(\theta) = \frac{w_r}{N_r}\sum_{i=1}^{N_r} \lvert r_\theta(z_i)\rvert^2 + \frac{w_b}{N_b}\sum_{j=1}^{N_b} \lvert \mathcal{B}[u_\theta](z_j)\rvert^2 + \frac{w_d}{N_d}\sum_{k=1}^{N_d} \lvert u_\theta(z_k) - \hat{u}_k\rvert^2 . $$

The conditions enter as penalty terms, so they are satisfied only approximately; this is the soft-constraint formulation. Figure 1 shows the structure of the training loop.

![Training loop of a physics-informed neural network. The network maps the coordinates to the solution. Automatic differentiation provides the derivatives needed for the equation residual, and the weighted loss combines the residual, the initial and boundary conditions and, when available, sensor data. An optimiser updates the network parameters.](figures/fig_pinn_schematic.png){width=95%}

The weights $w_r$, $w_b$ and $w_d$ set the balance between the terms. When the terms differ in scale or converge at different speeds, training can stall at a poor solution [@wang2021; @wang2022]. The choice of activation function matters for a second reason. A residual that contains a second derivative, such as the diffusion term in the heat equation, needs a network whose second derivative is informative. A network built from ReLU units is piecewise linear, so its second derivative with respect to the input is zero wherever it exists, and the diffusion term then gives no useful training signal. Smooth activations such as $\tanh$ do not have this problem. Section 5 tests whether this difference appears in practice.

## Classical solvers

For an ODE $\dot{s} = f(s)$ the classical fourth-order Runge–Kutta method (RK4) advances the state with four evaluations of $f$ per step of size $h$ and has a global error that scales as $h^4$. Adaptive embedded pairs, such as the Dormand–Prince 5(4) pair used by SciPy's RK45 [@dormand1980], estimate the local error at each step and adjust the step size to meet a requested relative tolerance (rtol) and absolute tolerance (atol).

For the heat equation $u_t = \alpha u_{xx}$ on a grid with spacing $\Delta x$ and time step $\Delta t$, let $r = \alpha\,\Delta t/\Delta x^2$. The explicit forward-time centred-space scheme (FTCS) updates each interior node by

$$ u_j^{n+1} = u_j^{n} + r\left(u_{j+1}^{n} - 2u_j^{n} + u_{j-1}^{n}\right). $$

It is first-order accurate in time and second-order in space, and it is stable only when $r \le 1/2$. The Crank–Nicolson scheme [@crank1947] averages the explicit and implicit updates. It is second-order accurate in time and space and is stable for any time step, at the price of solving a tridiagonal linear system at every step.
