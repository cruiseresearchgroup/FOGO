"""Summarise Domain-IL logs: average accuracy (AP) and average forgetting (AF) after the last task,
mean +- std over seeds, grouped by the log-file prefix (<method>_order<o>_seed<k>.log); each group averages over domain orders and seeds.

    python summarize.py logs/none/*.log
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
        m = re.findall(r"avg_acc=([\d.]+)\s+forgetting=([\d.]+)", text)
        if not m:
            print(f"[skip] no final result in {p}")
            continue
        name = re.sub(r"(_order\d+)?_seed\d+\.log$", "", os.path.basename(p))
        groups[name].append((100 * float(m[-1][0]), 100 * float(m[-1][1])))
    print(f"{'run':<16}{'seeds':>6}{'AP (%)':>18}{'AF (%)':>18}")
    for name, vals in sorted(groups.items()):
        ap = [a for a, _ in vals]
        af = [f for _, f in vals]
        sd = lambda x: st.stdev(x) if len(x) > 1 else 0.0
        print(f"{name:<16}{len(vals):>6}{st.mean(ap):>11.2f} +- {sd(ap):<5.2f}{st.mean(af):>11.2f} +- {sd(af):<5.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
