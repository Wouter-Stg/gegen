"""Parameter sweep over both benchmark matches, in parallel (fast loop of gegen.iterate per setting).

Usage: python -m gegen.sweep [--rebuild] [--jobs 4] --set ball.DECOY_SHARE=0.03,0.08 --set goals.SHOT_STOP_S=6,15
Every combination of the --set values runs on every match; one result line each.
"""
import argparse
import importlib
import itertools
from concurrent.futures import ProcessPoolExecutor

from . import iterate as I


def job(key, rebuild, setting):
    for name, v in setting:
        mod, var = name.rsplit(".", 1)
        importlib.import_module(f"gegen.{mod}").__dict__[var] = v
    tag = "_".join(f"{n.rsplit('.', 1)[1]}={v}" for n, v in setting) or "base"
    line = I.one(key, rebuild, I.SCRATCH / f"sweep_{key}_{tag}")
    return f"[{tag}] {line}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", choices=list(I.MATCHES), action="append")
    ap.add_argument("--set", action="append", default=[], help="module.NAME=v1,v2,... (values parsed as Python literals)")
    a = ap.parse_args()
    import ast
    axes = []
    for s in a.set:
        name, vals = s.split("=", 1)
        axes.append([(name, ast.literal_eval(v)) for v in vals.split(",")])
    combos = list(itertools.product(*axes)) or [()]
    keys = a.only or list(I.MATCHES)
    tasks = [(k, c) for c in combos for k in keys]
    with ProcessPoolExecutor(a.jobs) as ex:
        for line in ex.map(job, [k for k, _ in tasks], [a.rebuild] * len(tasks), [c for _, c in tasks]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
