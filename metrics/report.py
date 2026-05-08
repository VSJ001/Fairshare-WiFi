import json
import csv
import os


def _line(char="-", width=72):
    print(char * width)


def _header(title, width=72):
    print()
    _line("=", width)
    print(f"  {title}")
    _line("=", width)


def _ensure_dir(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def print_experiment_1(results: list):
    _header("Experiment 1 -- Static Scheduler Comparison")

    n_users = len(results[0]["per_user_throughput_bps"])
    col = 18

    for r in results:
        print(f"\n  Scheduler: {r['scheduler']}")
        _line("-")
        hdr = (f"  {'User':<6} {'Throughput (bps)':>{col}} "
               f"{'Avg Delay (ms)':>{col}} {'Drops':>{col}}")
        print(hdr)
        _line("-")
        for uid in range(n_users):
            tp  = r["per_user_throughput_bps"][uid]
            dly = r["per_user_avg_delay_s"][uid] * 1000
            drp = r["packet_drops"][uid]
            print(f"  {uid:<6} {tp:>{col}.2f} {dly:>{col}.4f} {drp:>{col}}")
        print()
        print(f"    JFI                    : {r['jains_fairness_index']:.4f}")
        print(f"    Normalised Throughput  : {r['normalized_throughput']:.4f}")
        print(f"    Composite Reward       : {r['composite_reward']:.4f}")
        print(f"    Total Drops            : {sum(r['packet_drops'])}")

    print()
    _header("Summary -- Experiment 1")
    names = [r["scheduler"] for r in results]
    col2  = max(len(n) for n in names) + 2
    metrics = [
        ("JFI",         "jains_fairness_index",  ".4f"),
        ("Norm. TP",    "normalized_throughput",  ".4f"),
        ("Composite",   "composite_reward",       ".4f"),
        ("Total Drops", None,                     "d"),
    ]
    row = f"  {'Metric':<14}"
    for n in names:
        row += f" {n:>{col2}}"
    print(row)
    _line("-", 14 + (col2 + 1) * len(names) + 2)
    for label, key, fmt in metrics:
        row = f"  {label:<14}"
        for r in results:
            val = r[key] if key else sum(r["packet_drops"])
            row += f" {val:>{col2}{fmt}}"
        print(row)


def print_experiment_3(results_by_scheduler: dict, event_time: float = 50.0):
    _header("Experiment 3 -- Non-Stationarity Adaptation")
    print(f"  Traffic shift at t = {event_time}s  (3 -> 8 active users)\n")

    col = 18
    hdr = (f"  {'Scheduler':<22} {'Mean JFI before':>{col}} "
           f"{'Mean JFI after':>{col}} {'Total Drops':>{col}}")
    print(hdr)
    _line("-", len(hdr) - 2)

    for name, r in results_by_scheduler.items():
        logger = r.get("logger")
        if logger is None:
            continue
        snaps  = logger.snapshots()
        before = [s.jfi for s in snaps if s.time <= event_time]
        after  = [s.jfi for s in snaps if s.time >  event_time]
        jfi_before = sum(before) / len(before) if before else 0.0
        jfi_after  = sum(after)  / len(after)  if after  else 0.0
        drops_total = sum(r["packet_drops"])
        print(f"  {name:<22} {jfi_before:>{col}.4f} "
              f"{jfi_after:>{col}.4f} {drops_total:>{col}}")


def print_experiment_5(sweep_results: list):
    _header("Experiment 5 -- Reward Weight Sensitivity")

    schedulers = sorted({r["scheduler"] for r in sweep_results})
    by_weight  = {}
    for r in sweep_results:
        by_weight.setdefault(r["fairness_weight"], []).append(r)

    col = 9
    hdr = f"  {'w_fair':>7} {'w_tp':>5}"
    for s in schedulers:
        short = s.replace("Scheduler", "")
        hdr += f"  {short+' JFI':>{col}} {short+' TP':>{col}}"
    print(hdr)
    _line("-", len(hdr) - 2)

    for w, records in sorted(by_weight.items()):
        row = f"  {w:>7.2f} {1 - w:>5.2f}"
        by_sched = {r["scheduler"]: r for r in records}
        for s in schedulers:
            if s in by_sched:
                row += (f"  {by_sched[s]['jfi']:>{col}.4f} "
                        f"{by_sched[s]['normalized_throughput']:>{col}.4f}")
            else:
                row += f"  {'N/A':>{col}} {'N/A':>{col}}"
        print(row)


def print_logger_summary(loggers: dict):
    _header("Time-Series Summary")
    col = 14
    print(f"  {'Scheduler':<22} {'Mean JFI':>{col}} {'Min JFI':>{col}} "
          f"{'Max JFI':>{col}} {'Mean TP':>{col}}")
    _line("-", 22 + (col + 1) * 4 + 2)
    for name, logger in loggers.items():
        s = logger.summary()
        print(f"  {name:<22} {s['mean_jfi']:>{col}.4f} {s['min_jfi']:>{col}.4f} "
              f"{s['max_jfi']:>{col}.4f} {s['mean_normalized_throughput']:>{col}.4f}")


def save_results_json(results, path: str):
    _ensure_dir(path)
    with open(path, "w") as fh:
        json.dump(_strip_loggers(results), fh, indent=2)
    print(f"  Saved JSON: {path}")


def save_results_csv(rows: list, path: str):
    if not rows:
        return
    _ensure_dir(path)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved CSV:  {path}")


def save_experiment_1(results: list, output_dir: str = "results"):
    os.makedirs(output_dir, exist_ok=True)
    save_results_json(results, os.path.join(output_dir, "exp1_summary.json"))
    for r in results:
        logger = r.get("logger")
        if logger:
            name = r["scheduler"].replace("Scheduler", "").lower()
            logger.export_csv(os.path.join(output_dir, f"exp1_{name}_timeseries.csv"))


def save_experiment_3(results_by_scheduler: dict, output_dir: str = "results"):
    os.makedirs(output_dir, exist_ok=True)
    save_results_json(
        results_by_scheduler,
        os.path.join(output_dir, "exp3_summary.json"),
    )
    for name, r in results_by_scheduler.items():
        logger = r.get("logger")
        if logger:
            short = name.replace("Scheduler", "").lower()
            logger.export_csv(
                os.path.join(output_dir, f"exp3_{short}_timeseries.csv")
            )


def save_experiment_2(results: list, output_dir: str = "results"):
    os.makedirs(output_dir, exist_ok=True)
    save_results_json(results, os.path.join(output_dir, "exp2_summary.json"))
    for r in results:
        logger = r.get("logger")
        if logger:
            name = r["scheduler"].replace("Scheduler", "").lower()
            logger.export_csv(os.path.join(output_dir, f"exp2_{name}_timeseries.csv"))


def save_experiment_4(results: list, output_dir: str = "results"):
    os.makedirs(output_dir, exist_ok=True)
    save_results_json(results, os.path.join(output_dir, "exp4_summary.json"))
    for r in results:
        logger = r.get("logger")
        if logger:
            name = r["scheduler"].replace("Scheduler", "").lower()
            logger.export_csv(os.path.join(output_dir, f"exp4_{name}_timeseries.csv"))


def save_experiment_5(sweep_results: list, output_dir: str = "results"):
    os.makedirs(output_dir, exist_ok=True)
    save_results_json(sweep_results, os.path.join(output_dir, "exp5_sweep.json"))
    save_results_csv(sweep_results,  os.path.join(output_dir, "exp5_sweep.csv"))


def _strip_loggers(obj):
    if isinstance(obj, list):
        return [_strip_loggers(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _strip_loggers(v) for k, v in obj.items() if k != "logger"}
    return obj
