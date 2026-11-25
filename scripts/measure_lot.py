"""Measure a lot: every die of one or more wafers, one bank. Prints the yield at the end.

    python scripts/measure_lot.py --wafers W01 W02 --dies 25 --bank 2
"""
import argparse

from pts import db
from pts.instruments import InstrumentError
from pts.routines import measure_die
from pts.station import Station, StationConfig

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wafers", nargs="+", default=["W01"])
    ap.add_argument("--dies", type=int, default=25)
    ap.add_argument("--bank", type=int, default=2)
    ap.add_argument("--config", default="config/virtual.json")
    ap.add_argument("--db", default="data/results.sqlite")
    ap.add_argument("--no-heater", action="store_true")
    a = ap.parse_args()
    con = db.connect(a.db)
    n_pass = n = n_err = 0
    with Station(StationConfig.load(a.config)) as st:
        for w in a.wafers:
            for d in range(1, a.dies + 1):
                die = f"D{d:02d}"
                n += 1
                try:
                    m = measure_die(st, con, w, die, a.bank, heater_ring=None if a.no_heater else 1)
                except InstrumentError as e:
                    # the drivers leave the connection clean after an error, so the lot can go on;
                    # the die is marked for a retest instead of being judged on a broken measurement
                    db.set_die_status(con, w, die, "ERROR", str(e))
                    print(f"{w} {die} bank{a.bank}: ERROR  [{e}]")
                    n_err += 1
                    continue
                n_pass += int(m["pass"])
    print(f"\nlot yield: {n_pass}/{n} = {100 * n_pass / n:.1f} %" + (f"  ({n_err} dies to retest)" if n_err else ""))
    print(db.dies(con).to_string(index=False))
