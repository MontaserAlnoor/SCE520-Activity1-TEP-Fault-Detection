#!/usr/bin/env python3
"""
SCE 520 - Activity 1: TEP data generation.

Generates, with the jkitchin TEP simulator (closed loop, base decentralized control):
  - normal_train : 25 h normal operation (500 samples @ 3 min)            seed 101
  - normal_val   : 48 h normal operation (threshold check, 960 samples)  seed 202
  - normal_test  : 48 h normal operation (independent FAR test)          seed 303
  - fault_XX_test: 48 h per fault IDV(1..20), fault switched on at 8 h   seed 1000+XX
Each file is an (n_samples x 52) array: XMEAS(1..41) + XMV(1..11),
the same layout as the Braatz benchmark files d00..d21.
The test seeds are never used for training, so the test data is independent.

Usage:  python src/generate_data.py [--workers 2] [--out data]
"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np
from tep import TEPSimulator
from tep.simulator import ControlMode

DT_REC = 180          # s, 3-minute sampling as in the benchmark
FAULT_ONSET_H = 8.0   # fault switched on after 8 h (sample 160), as in d01_te..d21_te
TEST_H = 48.0

def run(job):
    name, seed, hours, fault = job
    t0 = time.time()
    sim = TEPSimulator(random_seed=seed, control_mode=ControlMode.CLOSED_LOOP)
    sim.initialize()
    dist = {fault: (FAULT_ONSET_H, 1)} if fault else None
    r = sim.simulate(duration_hours=hours, disturbances=dist, record_interval=DT_REC)
    X = np.hstack([r.measurements, r.manipulated_vars[:, :11]])
    return name, X, dict(seed=seed, hours=hours, fault=fault, samples=int(X.shape[0]),
                         shutdown=bool(r.shutdown), runtime_s=round(time.time()-t0, 1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="data")
    ap.add_argument("--faults", default="1-20")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lo, hi = map(int, a.faults.split("-"))
    jobs = [("normal_train", 101, 25.0, 0),
            ("normal_val",   202, TEST_H, 0),
            ("normal_test",  303, TEST_H, 0)]
    jobs += [(f"fault_{f:02d}_test", 1000 + f, TEST_H, f) for f in range(lo, hi + 1)]
    jobs.sort(key=lambda j: -j[2])
    meta = {}
    with Pool(a.workers) as p:
        for name, X, m in p.imap_unordered(run, jobs):
            np.save(os.path.join(a.out, name + ".npy"), X)
            meta[name] = m
            print(f"{name:16s} {X.shape} shutdown={m['shutdown']} {m['runtime_s']} s", flush=True)
    meta["_info"] = dict(columns="XMEAS(1-41), XMV(1-11)", sampling_s=DT_REC,
                         fault_onset_h=FAULT_ONSET_H, fault_onset_sample=int(FAULT_ONSET_H*3600/DT_REC))
    with open(os.path.join(a.out, "metadata.json"), "w") as f:
        json.dump(dict(sorted(meta.items())), f, indent=2)

if __name__ == "__main__":
    main()
