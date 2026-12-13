"""How much of a recommendation's score the archetype explanation accounts for.

A player's vector is split as x = c + w @ A + r (average player, archetype mix, remainder),
so each recommended game's score v.x splits exactly into v.c, w_k (v.a_k) per archetype and
v.r (ServingModel.explain). For the top 10 of random training players this reports:

- the average player's share of the score, v.c / v.x;
- the archetypes' share of the rest, sum_k w_k (v.a_k) / (v.x - v.c). Its mean is
  unstable (the rest can be near zero), so the median and quartiles are reported;
- how often some archetype adds to the score (a main archetype exists).

Four samples of 2,000 players each, on the served run:

    python scripts/explanation_share.py > results/explanation_share.txt
"""
import sys

import numpy as np

from archetyperec.serving.artifacts import ServingModel

run = sys.argv[1] if len(sys.argv) > 1 else "artifacts/ablations/final/final_default_s0"
model = ServingModel.load(run)
print(f"run: {run}; top 10 of 2,000 random training players per sample\n")
print("sample  avg-player share (mean, median)  archetype share of rest (median, IQR)  main archetype")
all_avg, all_arch = [], []
for seed in range(4):
    users = np.random.default_rng(seed).choice(model.user_ids, 2000, replace=False)
    avg, arch, main = [], [], []
    for u in users:
        for item in model.recommend(str(u), k=10, explain=True):
            e, score = item["explanation"], item["score"]
            avg.append(e["average_player"] / score)
            arch.append(sum(p["contribution"] for p in e["archetypes"]) / (score - e["average_player"]))
            main.append(e["main_archetype"] is not None)
    avg, arch = np.array(avg), np.array(arch)
    all_avg.append(avg)
    all_arch.append(arch)
    q1, q3 = np.percentile(arch, [25, 75])
    print(f"{seed:>6}  {avg.mean():.3f}, {np.median(avg):.3f}{'':>22}{np.median(arch):.3f}, "
          f"{q1:.3f}-{q3:.3f}{'':>19}{np.mean(main):.3f}")
avg, arch = np.concatenate(all_avg), np.concatenate(all_arch)
q1, q3 = np.percentile(arch, [25, 75])
print(f"\nall     {avg.mean():.3f}, {np.median(avg):.3f}{'':>22}{np.median(arch):.3f}, {q1:.3f}-{q3:.3f}")
