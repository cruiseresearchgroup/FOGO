"""Summarise class-imbalanced runs: overall test accuracy, rare-class accuracy and rare-class
forgetting (drop from the best-so-far rare-class accuracy; the 10-epoch smoothed version is
printed as well) at the end of training,
mean +- std over seeds, grouped by <optimizer>_seed<k>.log.

    python summarize.py logs/CIFAR10/*.log
"""
import collections
import os
import re
import statistics as st
import sys


def main(paths):
    groups = collections.defaultdict(list)
    for p in paths:
        text = open(p, encoding="utf-8", errors="ignore").read()
        acc = re.findall(r"test_acc=([\d.]+)", text)
        rare = re.findall(r"non_dom:\s+last=([\d.]+)", text)
        forg = re.findall(r"forgetting: smooth=([-\d.]+)\s+raw=([-\d.]+)", text)
        if not (acc and rare and forg):
            print(f"[skip] no final result in {p}")
            continue
        name = re.sub(r"_seed\d+\.log$", "", os.path.basename(p))
        groups[name].append((100 * float(acc[-1]), 100 * float(rare[-1]),
                             100 * float(forg[-1][1]), 100 * float(forg[-1][0])))
    sd = lambda x: st.stdev(x) if len(x) > 1 else 0.0
    print(f"{'optimizer':<12}{'seeds':>6}{'overall acc':>18}{'rare acc':>18}{'rare forget':>18}{'(10-ep smoothed)':>18}")
    for name, v in sorted(groups.items()):
        cols = list(zip(*v))
        print(f"{name:<12}{len(v):>6}" + "".join(f"{st.mean(c):>11.2f} +- {sd(c):<5.2f}" for c in cols))


if __name__ == "__main__":
    main(sys.argv[1:])
