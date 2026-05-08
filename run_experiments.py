import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from metrics import evaluator
from metrics import plots as P
from metrics import report as R


def parse_args():
    p = argparse.ArgumentParser(description="FairShare-WiFi experiment runner")
    p.add_argument("--exp",       nargs="+", type=int, default=[1, 3, 5],
                   help="Experiments to run (default: 1 3 5)")
    p.add_argument("--sim-time",  type=float, default=100.0)
    p.add_argument("--link-mbps", type=float, default=5.0)
    p.add_argument("--queue",     type=int,   default=50)
    p.add_argument("--seed",      type=int,   default=42)
    p.add_argument("--no-plots",  action="store_true",
                   help="Skip plot generation (useful if matplotlib is not installed)")
    p.add_argument("--output-dir", default="results")
    return p.parse_args()


def run_exp1(args):
    print("\n[Experiment 1] Static scheduler comparison ...")
    results = evaluator.experiment_1_static_comparison(
        sim_time=args.sim_time,
        seed=args.seed,
        link_mbps=args.link_mbps,
        queue_size=args.queue,
    )
    R.print_experiment_1(results)
    R.print_logger_summary({r["scheduler"]: r["logger"] for r in results})
    R.save_experiment_1(results, output_dir=args.output_dir)

    if not args.no_plots:
        loggers = {r["scheduler"]: r["logger"] for r in results}
        plot_dir = os.path.join(args.output_dir, "plots")
        P.plot_per_user_throughput(results, output_dir=plot_dir)
        P.plot_aggregate_comparison(results, output_dir=plot_dir)
        P.plot_jfi_trajectory(
            loggers, output_dir=plot_dir,
            title="JFI Over Time — Experiment 1",
            filename="exp1_jfi_trajectory.png",
        )
        P.plot_throughput_trajectory(
            loggers, output_dir=plot_dir,
            title="Normalised Throughput Over Time — Experiment 1",
            filename="exp1_throughput_trajectory.png",
        )


def run_exp3(args):
    event_time = args.sim_time / 2
    print(f"\n[Experiment 3] Non-stationarity adaptation "
          f"(traffic shift at t={event_time}s) ...")
    results = evaluator.experiment_3_nonstationary(
        sim_time=args.sim_time,
        seed=args.seed,
        link_mbps=args.link_mbps,
        queue_size=args.queue,
        event_time=event_time,
    )
    R.print_experiment_3(results, event_time=event_time)
    R.save_experiment_3(results, output_dir=args.output_dir)

    if not args.no_plots:
        loggers = {name: r["logger"] for name, r in results.items()}
        events  = [(event_time, "Users added")]
        plot_dir = os.path.join(args.output_dir, "plots")
        P.plot_jfi_trajectory(
            loggers, events=events, output_dir=plot_dir,
            title="JFI Over Time — Experiment 3 (Non-Stationarity)",
            filename="exp3_jfi_trajectory.png",
        )
        P.plot_throughput_trajectory(
            loggers, events=events, output_dir=plot_dir,
            title="Throughput Over Time — Experiment 3",
            filename="exp3_throughput_trajectory.png",
        )
        first_logger = next(iter(loggers.values()))
        P.plot_active_users(
            first_logger, events=events, output_dir=plot_dir,
            filename="exp3_active_users.png",
        )


def run_exp2(args):
    print("\n[Experiment 2] DKernelUCB bandit — cold-start vs warm-start ...")
    results = evaluator.experiment_2_bandit_vs_static(
        sim_time=args.sim_time,
        seed=args.seed,
        link_mbps=args.link_mbps,
        queue_size=args.queue,
    )
    R.print_experiment_1(results)
    R.print_logger_summary({r["scheduler"]: r["logger"] for r in results})
    R.save_experiment_2(results, output_dir=args.output_dir)

    if not args.no_plots:
        loggers = {r["scheduler"]: r["logger"] for r in results}
        plot_dir = os.path.join(args.output_dir, "plots")
        P.plot_jfi_trajectory(
            loggers, output_dir=plot_dir,
            title="JFI Over Time — Experiment 2 (Bandit vs Static)",
            filename="exp2_jfi_trajectory.png",
        )
        P.plot_throughput_trajectory(
            loggers, output_dir=plot_dir,
            title="Throughput Over Time — Experiment 2",
            filename="exp2_throughput_trajectory.png",
        )


def run_exp4(args):
    from schedulers.bandit import (PlainUCBScheduler, LinUCBScheduler,
                                   DLinUCBScheduler, DKernelUCBScheduler)
    N = 6
    ablation_bandits = [
        PlainUCBScheduler(n_users=N),
        LinUCBScheduler(n_users=N),
        DLinUCBScheduler(n_users=N),
        DKernelUCBScheduler(n_users=N),
    ]
    print("\n[Experiment 4] Ablation — bandit variant comparison ...")
    results = evaluator.experiment_4_ablation(
        ablation_bandits=ablation_bandits,
        sim_time=args.sim_time,
        seed=args.seed,
        link_mbps=args.link_mbps,
        queue_size=args.queue,
    )
    R.print_experiment_1(results)
    R.print_logger_summary({r["scheduler"]: r["logger"] for r in results})
    R.save_experiment_4(results, output_dir=args.output_dir)

    if not args.no_plots:
        loggers = {r["scheduler"]: r["logger"] for r in results}
        plot_dir = os.path.join(args.output_dir, "plots")
        P.plot_jfi_trajectory(
            loggers, output_dir=plot_dir,
            title="JFI Over Time — Experiment 4 (Ablation)",
            filename="exp4_jfi_trajectory.png",
        )
        P.plot_throughput_trajectory(
            loggers, output_dir=plot_dir,
            title="Throughput Over Time — Experiment 4",
            filename="exp4_throughput_trajectory.png",
        )


def run_exp5(args):
    from schedulers.bandit import DKernelUCBScheduler
    print("\n[Experiment 5] Reward weight sensitivity sweep ...")
    sweep = evaluator.experiment_5_reward_sweep(
        sim_time=args.sim_time,
        seed=args.seed,
        link_mbps=args.link_mbps,
        queue_size=args.queue,
        weight_steps=11,
        bandit_factories=[("DKernelUCBScheduler", DKernelUCBScheduler)],
    )
    R.print_experiment_5(sweep)
    R.save_experiment_5(sweep, output_dir=args.output_dir)

    if not args.no_plots:
        plot_dir = os.path.join(args.output_dir, "plots")
        P.plot_pareto_frontier(sweep, output_dir=plot_dir)
        P.plot_reward_weight_sweep(sweep, output_dir=plot_dir)


def main():
    args = parse_args()
    print(f"\nFairShare-WiFi | sim_time={args.sim_time}s  "
          f"link={args.link_mbps}Mbps  queue={args.queue}  seed={args.seed}")
    print(f"Experiments: {args.exp}   output: {args.output_dir}/")

    dispatch = {1: run_exp1, 2: run_exp2, 3: run_exp3, 4: run_exp4, 5: run_exp5}

    for exp_id in args.exp:
        if exp_id in dispatch:
            dispatch[exp_id](args)
        else:
            print(f"  [skip] Experiment {exp_id} not recognised.")

    print("\nDone.")


if __name__ == "__main__":
    main()
