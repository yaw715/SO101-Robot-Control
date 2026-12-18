"""离线核对 run37 电流内环。参数是上游仓库根目录，不连接串口。"""
import argparse
import csv
import gzip
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from so101.control.current_loop import CurrentLoop

AXES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def fit(root):
    sums = {(axis, sign): [0., 0.] for axis in AXES for sign in (False, True)}
    for n in (1, 2, 3):
        with (root / f"runs/current_arm/pulse0{n}/samples.csv").open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                axis = AXES[int(row["axis"]) - 1]
                u = int(row["phase"])
                if not u or row["error"] or not 1 <= int(row["age"]) <= 6:
                    continue
                if (n == 1 and axis == AXES[2]) or int(row[axis + "_load"]) != u:
                    continue
                x = (u / 30)**2
                pair = sums[axis, u > 0]
                pair[0] += x * float(row[axis + "_ma"])
                pair[1] += x * x
    return [[sums[a, s][0] / sums[a, s][1] for s in (False, True)] for a in AXES]


def replay(root, full=False):
    factors = fit(root)
    if full:
        from so101.control.run37 import Run37, parameters
        if factors != parameters("feed_ma.json"):
            raise ValueError("pulse data differs from Run37 feedforward")
    total = errors = 0
    last = None
    with gzip.open(root / "runs/upright_current/run37/current.csv.gz", "rt", encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["error"]:
                raise RuntimeError(row["error"])
            if int(row["frame"]) == 0:
                loops = [CurrentLoop(pair, 1000) for pair in factors]
                if full:
                    law = Run37([float(row[a + "_reference_deg"]) for a in AXES])
                last = None
            stamp = (int(row["read_ns"]) + int(row["end_ns"])) // 2
            dt = 0.004 if last is None else (stamp - last) * 1e-9
            last = stamp
            if full:
                targets = law.targets([float(row[a + "_angle_deg"]) for a in AXES], dt)
            else:
                targets = [float(row[a + "_target_ma"]) for a in AXES]
            for axis, loop, target in zip(AXES, loops, targets, strict=True):
                out = loop.step(target, int(row[axis + "_load"]),
                                int(row[axis + "_current_raw"]) * 6.5, dt)
                errors += out != int(row[axis + "_command"])
            total += 1
    print(f"frames={total} commands={total*5} mismatches={errors}")
    return total == 32280 and errors == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--full", action="store_true", help="从关节角重算外环和电流内环")
    args = parser.parse_args()
    sys.exit(0 if replay(args.root, args.full) else 1)
