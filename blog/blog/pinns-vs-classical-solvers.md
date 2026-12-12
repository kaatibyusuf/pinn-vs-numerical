# pinns vs classical solvers: what i found when i tested them head to head

## why this question

one thing i love about engineering, especially physics, is how much room it gives for exploration. you write a problem down in mathematics, make a prediction, and test it against the world. when the two agree, you have learned something real about how things work. when they disagree, you have learned something more interesting.

this post is about an experiment of that kind. physics-informed neural networks, or pinns, are a popular idea in scientific machine learning. an ordinary neural network learns only from data. a pinn is also trained to obey the governing equation of the system it models, so the physics itself becomes part of the loss function.

the question i wanted answered is direct: when does a pinn beat the classical numerical methods that engineers have used for decades, and when does it lose?

i tested both on two problems, a projectile moving through air with drag and heat flowing along a rod. i measured accuracy, computing time, robustness to noisy sensor data, and how sensitive a pinn is to its own design choices. the findings in brief:

- **clean data:** classical solvers are more accurate and far faster.
- **sparse, noisy data:** the pinn is more accurate than every data-only method i tried.
- **design choices:** the wrong activation function can make a pinn fail completely.

the rest of this post gives the evidence.

## what a pinn is, and the two problems

a regular neural network maps an input to an output and is trained to match measured values. a pinn uses the same kind of network, for example one that takes time and position and returns temperature, and adds a second training signal. automatic differentiation gives the derivatives of the network output with respect to its inputs. those derivatives are substituted into the governing equation, and whatever is left over, the residual, is pushed towards zero at a set of points called collocation points. the initial and boundary conditions are enforced the same way.

[image: fig_pinn_schematic.png]

$$
\mathcal{L} = w_{phys}\,\mathcal{L}_{physics} + w_{ic}\,\mathcal{L}_{initial} + w_{bc}\,\mathcal{L}_{boundary} + w_{data}\,\mathcal{L}_{data}
$$

the data term appears only when measurements are available. without any data, a pinn is a solver. with data, it is a regression model constrained by physics.

the two test problems are chosen so that an exact or near-exact answer is known, which means every method can be scored against the truth.

**projectile with quadratic drag.** a body launched at 30 m/s at 45 degrees, slowed by air drag proportional to the square of its speed. the state is position and velocity, and the system has no closed-form solution.

$$
\frac{dx}{dt}=v_x,\quad \frac{dy}{dt}=v_y,\quad \frac{dv_x}{dt}=-k|v|v_x,\quad \frac{dv_y}{dt}=-g-k|v|v_y
$$

with g = 9.81 m/s², k = 0.01 1/m and a flight time of 2.5 s. the reference is a high-precision adaptive solver (scipy dop853, tolerance 1e-12).

**heat conduction in a rod.** a rod of unit length with both ends held at zero temperature and a known starting profile. in dimensionless form:

$$
\frac{\partial u}{\partial t}=\frac{\partial^2 u}{\partial x^2},\qquad u(x,0)=\sin(\pi x)+0.5\sin(3\pi x)
$$

the exact solution is a sum of two decaying sine modes, so the error of any method can be computed exactly on a 101 × 101 grid.

## how the comparison was set up

a comparison is only as good as its rules, so here they are.

**the contenders.** for the projectile, the classical solvers were fourth-order runge-kutta (rk4) with 5 to 200 steps and scipy's adaptive rk45 at three tolerances. for heat, they were the explicit forward-time centred-space scheme (ftcs) and the implicit crank-nicolson scheme, on grids of 11 to 101 nodes. the pinn is a fully connected network trained with adam followed by l-bfgs.

**the metric.** accuracy is the relative l2 error against the reference or exact solution. a pinn run counts as failed when that error exceeds 5%.

**the cost.** classical solvers are timed as the median of repeated runs. a pinn is timed by its wall-clock training time, and the time to evaluate the trained network is reported separately. every run used a cpu with a single thread.

**the repeats.** the full profile used 5 training seeds for each pinn and 10 noise draws for the projectile and 5 for heat. projectile training ran 10,000 adam epochs and heat 8,000, each followed by 1,000 l-bfgs iterations.

**the noisy-sensor test.** a few sensor readings are sampled from the true solution and corrupted with gaussian noise at 0%, 5% and 10% of the signal's standard deviation. the projectile test used 10 position sensors and the heat test used 40 readings. the pinn and three data-only baselines each reconstruct the full solution from those readings: a plain neural network, interpolation (a cubic spline for the projectile and bicubic for heat), and for the projectile a degree-4 polynomial regression.

**fairness.** the data-only baselines also receive the known initial and boundary values, because the pinn receives them through its loss. nobody is handicapped by missing information.

**the design study.** network depth (2, 4 and 6 hidden layers), activation function (tanh and relu) and the number of collocation points were varied in a full grid with 3 seeds per setting, 72 runs per problem.

## result 1: on clean data, classical solvers win

when the equation is known and the data is exact, a classical solver is hard to beat.

**projectile.**

| method | relative l2 error | cost |
| --- | --- | --- |
| rk4, 5 steps | 4.4×10⁻⁵ | 0.17 ms |
| pinn (mean of 5 seeds) | 3.8×10⁻⁴ | 58.8 s training, 0.22 ms inference |

rk4 with just 5 steps is about nine times more accurate than the trained pinn and takes about 0.17 milliseconds, against 59 seconds of training. that is a speed gap of more than 300,000 times. refine rk4 to 200 steps and the error drops to 1.4×10⁻¹¹. scipy's adaptive rk45 at its loosest tolerance (1e-3) already reaches 3.6×10⁻⁵.

[image: fig_proj_acc_time.png]

**heat.** relative l2 error by grid size:

| nodes | ftcs | crank-nicolson |
| --- | --- | --- |
| 21 | 4.9×10⁻⁴ | 2.2×10⁻³ |
| 51 | 7.9×10⁻⁵ | 1.8×10⁻⁴ |
| 101 | 2.0×10⁻⁵ | 4.6×10⁻⁵ |

the pinn reached a mean error of 4.5×10⁻⁴ (range 3.3×10⁻⁴ to 6.9×10⁻⁴ over 5 seeds) after 171 seconds of training, with 10.6 ms to evaluate. a 21-node ftcs grid already matches that accuracy and finishes in 1.8 milliseconds, roughly 96,000 times faster than training the pinn.

[image: fig_heat_acc_time.png]

the pinn does not lose by a small margin. on these problems, with exact data and a known equation, the classical methods are both more accurate and orders of magnitude cheaper. a trained pinn is fast to evaluate afterwards, at 0.22 ms for the projectile and 10.6 ms for heat.

## result 2: with sparse, noisy sensors, the pinn wins

real measurements are neither exact nor plentiful. this test asks what happens when a method has only a handful of noisy readings and must reconstruct the whole solution.

**projectile**, mean relative l2 error from 10 position sensors, 10 noise draws:

| method | 0% noise | 5% noise | 10% noise |
| --- | --- | --- | --- |
| pinn | 4.3×10⁻⁴ | 3.1×10⁻³ | 9.1×10⁻³ |
| neural network (data only) | 1.6×10⁻³ | 1.3×10⁻² | 4.1×10⁻² |
| cubic spline | 2.6×10⁻⁶ | 2.0×10⁻² | 4.9×10⁻² |
| polynomial, degree 4 | 1.4×10⁻⁴ | 1.2×10⁻² | 3.3×10⁻² |

[image: fig_proj_fit.png]

[image: fig_proj_noise.png]

**heat**, mean relative l2 error from 40 sensor readings, 5 noise draws:

| method | 0% noise | 5% noise | 10% noise |
| --- | --- | --- | --- |
| pinn | 1.3×10⁻³ | 1.4×10⁻³ | 1.9×10⁻³ |
| neural network (data only) | 5.0×10⁻² | 5.3×10⁻² | 5.5×10⁻² |
| bicubic interpolation | 3.4×10⁻² | 4.1×10⁻² | 5.7×10⁻² |

[image: fig_heat_fit.png]

[image: fig_heat_noise.png]

three things stand out.

first, the ranking flips as noise appears. with exact projectile data, the cubic spline (2.6×10⁻⁶) and the polynomial (1.4×10⁻⁴) beat the pinn, because a smooth curve through exact points is already almost right. at 5% and 10% noise, the pinn beat every baseline in all 10 of 10 noise draws. at 10% noise its error is about 3.7 times lower than the best baseline.

second, the heat gap is larger. at 10% noise the pinn error is about 29 times lower than the best data-only method, and the pinn won in all 5 of 5 draws at both 5% and 10%. its error moves from 1.3×10⁻³ to 1.9×10⁻³ across the whole noise range, while the data-only network stays near 5%.

third, the reason is visible in what the loss function asks for. a data-only method must trust its readings, so it fits the noise along with the signal. a pinn also has to satisfy the equation at many collocation points where no sensor exists, and noise does not satisfy the equation. the physics residual restricts the curves the network is allowed to produce, and that restriction is what the sparse data lacked.

## result 3: a pinn is only as good as its design

classical solvers come with decades of guidance. a pinn comes with a menu of choices, and the design study shows how much they matter.

**activation function.** tanh worked every time. across both problems, none of the 72 tanh runs failed. relu told a different story:

| problem | tanh failed runs | relu failed runs |
| --- | --- | --- |
| projectile | 0 of 36 | 4 of 36 |
| heat | 0 of 36 | 36 of 36 |

on the projectile, the four relu failures were all 2-layer networks with 200 or 500 collocation points (two of three seeds in each case). on heat, every relu run failed, with relative errors between 106% and 153%. the median final training loss was 8.2×10⁻⁴ for relu against 2.0×10⁻⁴ for tanh, so the relu networks did lower their loss, and still produced a solution that was wrong.

the explanation that fits this pattern comes from the mathematics. a relu network is piecewise linear, so its second derivative is zero almost everywhere. the heat equation depends on a second derivative in space, and for such a network that term vanishes from the residual. the projectile equations contain only first derivatives, which a relu network can represent, and relu failed there far less often.

[image: fig_heat_hyper.png]

**depth and collocation points.** for heat, more collocation points helped steadily. the median error of 4-layer tanh networks fell as the number of points grew:

| collocation points | median relative l2 error |
| --- | --- |
| 500 | 2.9×10⁻³ |
| 1000 | 8.5×10⁻⁴ |
| 2000 | 4.1×10⁻⁴ |
| 5000 | 3.8×10⁻⁴ |

the best heat setting was 4 hidden layers with 5000 points, at about 390 seconds of training. going from 2000 to 5000 points improved the median only from 4.1×10⁻⁴ to 3.8×10⁻⁴. the projectile tanh networks were less sensitive: the median error was 2.7×10⁻⁴ and the worst of the 36 runs was 6.4×10⁻⁴.

[image: fig_proj_hyper.png]

**what training looks like.** at the end of the adam stage the mean error was 7.7×10⁻⁴ for the projectile and 2.7×10⁻³ for heat. the l-bfgs refinement lowered the error for all 5 heat seeds and for 2 of the 5 projectile seeds. the second stage lowered the error in every heat run, so it is part of the method and not an optional extra.

## what this means, and what it does not

the results point to a practical rule. choose by the data you have, not by the method's reputation.

- **exact data, known equation, few dimensions:** use a classical solver. it was more accurate and far cheaper in every clean-data test here.
- **a few noisy measurements and known physics:** use a pinn. its advantage over data-only methods grew as noise grew, and it held on in every noise draw at 5% and 10%.
- **before trusting any pinn:** test its design. a relu network failed all 36 heat runs, and the failure showed up in the error, not in a crash.

the limits of this study matter as much as its findings:

- **two problems.** both are low-dimensional, smooth and have an exact or near-exact reference. the results do not establish how pinns behave on stiff systems, nonlinear pdes or high-dimensional problems.
- **one training recipe per problem.** i did not tune each method to its best. a different optimiser, loss weighting or architecture could shift the numbers.
- **three seeds per design setting.** the design study separates tanh from relu clearly, but finer differences between depths and point counts rest on few runs.
- **cpu timing.** all runs used one cpu thread. the gap between training time and solver time depends on hardware.
- **the relu explanation is untested.** the argument about second derivatives matches the pattern in the data, but the experiments did not test it directly. a smooth activation such as softplus is the natural next experiment, since it is a smooth version of relu with a nonzero second derivative.

## closing

what i value most in this project is that the answer was not the one a headline would have given. a pinn is not a better solver, and it is not a gimmick either. it is a tool for a specific situation: the physics is known, the measurements are few and noisy, and a classical solver has nothing to say about the gaps between sensors.

that is what physics offers an engineer. you start with a question, build something to test it, and let the result correct your assumptions. each time, you understand the world a little better.

everything is open. the code, the raw results of every run, the figures and the manuscript are in the repository, so any number in this post can be checked and any experiment repeated:

[github.com/kaatibyusuf/pinn-vs-numerical](https://github.com/kaatibyusuf/pinn-vs-numerical)
