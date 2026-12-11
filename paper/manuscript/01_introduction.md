# Introduction

Differential equations describe how physical quantities change in time and space. Two familiar examples are the flight of a projectile that experiences air resistance, which is governed by a system of ordinary differential equations (ODEs), and the diffusion of heat through a solid, which is governed by a partial differential equation (PDE). With quadratic drag the projectile equations are normally integrated numerically, while the heat equation with simple boundary conditions has an exact Fourier-series solution. Together they give one problem of each type for which the true answer is known to high accuracy.

Classical numerical methods are the standard way to solve such problems. Runge–Kutta integrators advance ODEs in time, and finite-difference schemes discretise PDEs on a grid. Their accuracy and stability are well understood, and they are fast on small problems. They also have limits. Each solve needs a choice of step size or grid, each new set of conditions requires a new solve, and the methods cannot use noisy or incomplete measurements directly.

Physics-informed neural networks (PINNs) offer a different route [@raissi2019]. A neural network is trained so that its output satisfies the governing equation. The derivatives in the equation are computed exactly by automatic differentiation, so no grid is needed, and measured data can be added to the same training objective. Surveys describe a rapidly growing literature on PINNs for forward and inverse problems [@karniadakis2021; @cuomo2022], and libraries exist that make the method easy to apply [@lu2021].

The literature also records difficulties. Training a PINN can fail even for simple equations, and the failures have been traced to the optimisation problem rather than to a lack of expressive power in the network [@krishnapriyan2021]. Loss terms that converge at different rates, or whose gradients differ greatly in size, are a documented cause [@wang2021; @wang2022]. A systematic comparison with the finite element method reported that PINNs did not outperform it in solution time or accuracy in the cases studied [@grossmann2024]. For a practitioner the question is therefore not whether a PINN can solve a given problem, but when it is the better tool.

This paper examines that question on two small problems where every error can be measured against a trusted reference. It asks three research questions.

1. **Clean forward problems.** How do the accuracy and computation time of a PINN compare with Runge–Kutta and finite-difference solvers when the equation and its conditions are known exactly?
2. **Noisy, sparse data.** When only a few noisy sensor readings are available, does adding the governing equation make the PINN more accurate than a data-only neural network and than numerical interpolation?
3. **Design choices.** How do network depth, activation function and the density of collocation points change the accuracy and the reliability of training?

The contributions are as follows.

- PyTorch implementations of a PINN for a damped projectile (ODE) and for transient heat conduction (PDE), with the details needed to reproduce them.
- Classical baselines whose error behaviour is known: fixed-step RK4, SciPy's adaptive RK45, an explicit finite-difference scheme and the Crank–Nicolson scheme.
- A comparison of accuracy, computation time and robustness to 5% and 10% sensor noise, using several random seeds for every stochastic method.
- A study of depth, activation function and collocation density, including how often training fails.
- A public repository with the code, the notebooks and the raw results.

The rest of the paper is organised as follows. Section 2 gives the background on PINNs and on the classical solvers, and Section 3 reviews related work. Section 4 describes the problems, the methods and the experimental protocol. Section 5 reports the results, Section 6 discusses them, and Section 7 lists the limitations of the study. Section 8 concludes.
