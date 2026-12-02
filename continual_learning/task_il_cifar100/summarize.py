"""Summarise Task-IL CIFAR-100 logs: final Task-IL average accuracy and memory, mean +- std over seeds.

    python summarize.py reference_logs/fogo_seed*.log
    python summarize.py reference_logs/gpm_seed*.log
"""
import re
import sys
import statistics as st


def parse(path):
    text = open(path, encoding="utf-8", errors="ignore").read()
    ap = re.findall(r"Task-IL AP so far = ([\d.]+)", text)
    fogo_mem = re.findall(r"\(LT ([\d.]+) MB \+ CB ([\d.]+) MB\)", text)
    gpm_mem = re.findall(r"basis ranks: \d+ total\s+\(([\d.]+) MB\)", text)
    done = len(re.findall(r"Task \d+/\d+ done", text))
    mem = None
    if fogo_mem:
        lt = max(float(a) for a, _ in fogo_mem)
        cb = max(float(b) for _, b in fogo_mem)
        mem = f"{lt:.2f} MB basis + {cb:.2f} MB codebook"
    elif gpm_mem:
        mem = f"{float(gpm_mem[-1]):.2f} MB basis"
    return (100 * float(ap[-1]) if ap else None), mem, done


def main(paths):
    aps = []
    for p in paths:
        ap, mem, done = parse(p)
        print(f"{p}: tasks done={done}  AP={ap if ap is None else f'{ap:.2f}'}  memory={mem}")
        if ap is not None:
            aps.append(ap)
    if len(aps) > 1:
        print(f"\nAP over {len(aps)} seeds: {st.mean(aps):.2f} +- {st.stdev(aps):.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
