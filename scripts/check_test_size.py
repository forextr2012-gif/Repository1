"""Monte-Carlo size/power check of stats.excess_test (audit G4 regression).
Null: AR(1) rho=0.3, n=275, mean 0. Reports rejection rate at 5% for the old percentile-bootstrap
p-value, the new null-centred bootstrap, HAC, and the primary batch-means p-value."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal.validation import stats  # noqa: E402

rng = np.random.default_rng(123)
reps, n, rho = int(sys.argv[1]) if len(sys.argv) > 1 else 1000, 275, 0.3
res = {"old_percentile": 0, "null_centred_boot": 0, "hac": 0, "batch_means_primary": 0}
power = 0
for k in range(reps):
    e = rng.normal(0, 1, n)
    x = np.empty(n); x[0] = e[0]
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    t = stats.excess_test(x, 365, 0.0, None, 21, 499, seed=k)
    _, _, p_old = stats.bootstrap_ci(x, lambda z: z.mean(), 21, 499, seed=k)
    res["old_percentile"] += p_old < 0.05
    res["null_centred_boot"] += t["p_excess_boot"] < 0.05
    res["hac"] += t["p_excess_hac"] < 0.05
    res["batch_means_primary"] += t["p_excess"] < 0.05
    tp = stats.excess_test(x + 0.25, 365, 0.0, None, 21, 499, seed=k)  # alternative: mean 0.25 sd(e)
    power += tp["p_excess"] < 0.05
print({k: round(v / reps, 3) for k, v in res.items()}, "power@0.25sd:", round(power / reps, 3), "reps", reps)
