PSO-Tuned PID for a Wearable Rehabilitation Exoskeleton Joint
BME6145 course project — LIN Yiting · 60965110.
An offline auto-tuning pipeline for the position loop of a rehabilitation
exoskeleton joint. The controller keeps the PID structure that already runs on
the motor driver; particle swarm optimisation (PSO) searches its three gains
against an explicit performance cost, so a therapist can re-tune for a new
wearer in about one second of compute instead of calling an engineer.
What is in here
File
Content
pso_pid_advanced.py
Full implementation: plant model, saturated PID loop, metrics, PSO, diagnostics, robustness and reliability studies, CLI
results.json
Baseline run: gains, metrics, per-generation history, diagnostics, config fingerprint
convergence.png
Best cost vs generation
step_response.png
Manual vs PSO step response
metrics_bar.png
Five performance indices, side by side
seed_study.json
10 random seeds: cost spread and gain stability
robustness.json
ITAE under plant mismatch and sensor noise

Quick start
python pso_pid_advanced.py            # baseline run, writes results.json + 3 figures
python pso_pid_advanced.py --check    # assert the reported numbers, exit 1 on drift
python pso_pid_advanced.py --seeds 10 # reliability across 10 random initialisations
python pso_pid_advanced.py --robust   # plant mismatch + sensor noise study
python pso_pid_advanced.py --all      # everything, plus the diversity figure

Runs on CPU in about one second for the baseline and about fifteen seconds for
--all. No toolbox, no GPU: NumPy for the dynamics, Matplotlib for the figures.
Model and controller
Joint dynamics, DC gain normalised to one:
G(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2),   wn = 6 rad/s, zeta = 0.7

Integrated with forward Euler at dt = 10 ms over 4 s. The controller is a PID
with three implementation details that matter on real hardware:
derivative acts on the measurement, not the error — no derivative kick when the setpoint steps;
conditional-integration anti-windup — the integrator freezes while the actuator is saturated in the same direction as the error;
actuator saturation at ±10, applied before the plant update.
Cost function
J = ITAE + 0.05 * overshoot(%) + 50 * |steady-state error|

The overshoot term blocks the trivial "very high gain" solution, and the
steady-state weight is large enough that a persistent offset is never traded for
speed. Settling time is defined as the last exit from the ±2 % band — the first
entry definition would report a controller that leaves the band again as settled.
Reported result (seed 42, 20 particles, 25 generations)
Index
Manual PID (5.0 / 1.5 / 0.6)
PSO-PID (2.262 / 4.826 / 0.281)
Change
Rise time
1.31 s
0.38 s
−71.0 %
Settling time
3.99 s
0.58 s
−85.5 %
Overshoot
0.0 %
0.0 %
—
Steady-state error
0.0499
7.0e-06
×7000 lower
ITAE
0.5942
0.0335
−94.4 %
Cost J
3.0903
0.0338
−98.9 %

Diagnostics of the same run: convergence at generation 15, 10 stagnant
generations afterwards, 520 objective evaluations, 1.08 s wall clock. The
configuration fingerprint is embedded in results.json, so a run can be checked
against the reported numbers with --check.
Why the extra studies
A single seed is an anecdote. Two checks make the claim defensible:
Reliability (10 seeds). Final cost ranges 0.0293 – 0.0414, median 0.0363,
coefficient of variation 9.0 %; every seed beats the hand-tuned controller by
98.8 % on the cost. The gains themselves are not unique: 9 of 10 runs push Ki
to its upper bound of 5.0 and still land within 10 % of the best cost. The cost
surface therefore has a flat valley rather than a single sharp minimum — worth
stating honestly, and the reason the report quotes one reproducible run instead
of a gain vector claimed to be unique.
Robustness. ITAE keeps a 90 – 94 % margin over hand tuning when the plant
moves away from nominal or the encoder gets noisy:
Scenario
ITAE PSO
ITAE manual
Improvement
Nominal
0.0335
0.594
94.4 %
Stiff joint (+20 % wn)
0.0415
0.600
93.1 %
Soft joint (−20 % wn)
0.0379
0.586
93.5 %
Heavily damped (zeta 1.0)
0.0583
0.583
90.0 %
Light damping (zeta 0.4)
0.0540
0.606
91.1 %
Sensor noise 5e-3
0.0368
0.592
93.8 %
Sensor noise 2e-2
0.0537
0.584
90.8 %

Limitations
Single rigid joint, linear friction neglected; coupling between joints is not modelled.
No hardware-in-the-loop validation yet — the next step is a bench test on the exoskeleton with a healthy volunteer.
The upper bound on Ki is active in most runs, which means the reported optimum is one point on a flat valley; a wider bound or a gain-margin term in the cost would sharpen it.
Sensor noise is modelled as white measurement noise, not as encoder quantisation or cable dynamics.
References
Wang, Q.-G. & Kwok, T.-M. (1994). Optimal design of PID process controllers based on genetic algorithms. Control Engineering Practice.
Bandyopadhyay, S., Chakraborty, A. & Patranabis, P. (2001). Autotuning a PID controller: a fuzzy-genetic approach. Journal of Systems Architecture.
Mirzal, A., Yoshii, H. & Furukawa, T. (2012). PID parameters optimization by using genetic algorithm. arXiv:1204.0885.
Aminazar, S., Najafi, F. & Nekouei, M. A. (2013). Optimized intelligent control of a 2-DOF robot for rehabilitation of lower limbs using NN and GA. J. NeuroEngineering and Rehabilitation.
Amin, S., Ramesh, A. & Ibrahim, A. (2019). Hybrid design of PID controller for four DoF lower limb exoskeleton. Applied Mathematical Modelling.
