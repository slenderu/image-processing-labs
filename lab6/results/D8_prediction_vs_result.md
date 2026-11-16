# D8 — AI prediction vs. actual result (generated after running Step 9)

AI prediction (see `D8_prediction_AI.md`, recorded before running): **not all five random starts reach the Step 8 cost; at least one gets stuck at a clearly higher cost.**

Step 8 final cost: 1906.2729

| seed | final cost | cost - Step 8 | same as Step 8? (|diff| < 0.5) |
|---|---|---|---|
| 0 | 1858.7075 | -47.5654 | no |
| 1 | 1858.2734 | -47.9994 | no |
| 2 | 1907.4240 | +1.1512 | no |
| 3 | 1858.2423 | -48.0306 | no |
| 4 | 1859.1587 | -47.1142 | no |

All five reached the Step 8 cost: **no**. The literal one-line prediction was **right**.

Seeds with a clearly lower cost than Step 8: [0, 1, 3, 4]. Seeds with a clearly higher cost: [2].

**Where the reasoning behind the prediction was wrong:** the prediction assumed that Step 8 had found the good optimum and that the random starts might fall short of it. In fact Step 8 is itself stuck in a poor local maximum (its cost is 48.03 above the best run), so 4 of the five random starts did *better* than Step 8.
