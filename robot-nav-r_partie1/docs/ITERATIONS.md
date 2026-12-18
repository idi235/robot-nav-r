# Iteration log (what was tried, in order)

This log exists so that nobody has to guess how the final configuration was reached.
All pilot runs use training seeds >= 100 and the **validation** layouts (seeds 50000-50099); the reported experiments
use training seeds 0-9 and the **test** layouts (seeds 100000-100299). The raw logs are in `docs/pilot_logs/`.

| Pilot (Double DQN unless noted) | Steps | Validation success, mean of last 5 evaluations |
|---|---|---|
| default settings (DQN, seed 100) | 400k | 0.892 |
| default settings (Double DQN, seed 100) | 400k | 0.882 |
| learning rate 1e-3 | 600k | 0.884 |
| discount 0.99 | 600k | 0.890 |
| 20 000 training layouts instead of 2 000 (seed 100 / 101) | 600k | 0.900 / 0.890 |
| step penalty 0.05 instead of 0.01 (seed 100 / 101) | 500k | 0.848 / 0.852 |

With 100 validation layouts, differences of about +-3 points are within noise, so none of these variants was adopted:
the defaults (lr 5e-4, gamma 0.98, 2 000 training layouts, step penalty 0.01) were kept.

## Sequence of events
1. First full run (10 seeds x {tabular, DQN, Double DQN}, 500k steps). The reactive tabular agent obtained about 1 %
   success on held-out layouts.
2. Diagnosis (single seed, inspecting the greedy rollout and the Q-table): the 3x3-window state is aliased, and the greedy
   policy oscillates between two cells (down, up, down, up, ...). This points to a limitation of the *representation* (no
   memory) rather than a coding error; DQN, which also sees the visit trace, reaches about 91 %. No ablation was run to
   isolate the visit trace, so this remains an interpretation.
3. A **second tabular variant with memory** (4 extra bits: which neighbouring cells were already visited) was added and
   evaluated with the same protocol. It is cheap per step, so it received a 4x larger step budget (2M steps); its
   validation curve was still slowly rising at 500k steps. Both tabular variants are reported; the original is not hidden.
4. A suspected reward leak (potential-based shaping with gamma < 1 gives a tiny positive reward for 2-cycles when the step
   penalty is small) was tested with a larger step penalty on validation layouts: no improvement, so the reward is unchanged.
5. The heuristic baselines (`greedy`, `greedy+memory`) were fixed before any learned agent was evaluated; the
   memory weight (1.5) was never tuned.
6. Test-time exploration (epsilon = 0.05) was added afterwards as a *secondary* analysis only, because the pilot showed
   that training-time success (with epsilon = 0.05) was higher than greedy validation success. Rankings use the greedy
   policy (epsilon = 0), which was the protocol fixed in advance.
