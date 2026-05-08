import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from schedulers import FIFOScheduler, PriorityScheduler, WFQScheduler
from schedulers.bandit import DKernelUCBScheduler
from engine.simulation import (run_simulation, run_nonstationary_simulation,
                                run_bandit_simulation, run_warmup_simulation,
                                run_bandit_nonstationary_simulation)
from metrics.logger import MetricsLogger

_STATIC_SCHEDULERS = [FIFOScheduler, PriorityScheduler, WFQScheduler]
N_USERS = 6


def _make_arm_schedulers():
    return [FIFOScheduler(N_USERS), PriorityScheduler(N_USERS), WFQScheduler(N_USERS)]


def experiment_1_static_comparison(
    sim_time: float = 100.0,
    seed: int = 42,
    link_mbps: float = 10.0,
    queue_size: int = 50,
    epoch_interval: float = 0.5,
) -> list:
    link_bps = int(link_mbps * 1_000_000)
    results = []

    for sched_cls in _STATIC_SCHEDULERS:
        sched = sched_cls(n_users=N_USERS)
        logger = MetricsLogger()
        result = run_simulation(
            scheduler=sched,
            sim_time=sim_time,
            seed=seed,
            link_capacity_bps=link_bps,
            max_queue_size=queue_size,
            logger=logger,
            epoch_interval=epoch_interval,
        )
        result["logger"] = logger
        results.append(result)

    return results


def experiment_2_bandit_vs_static(
    sim_time: float = 100.0,
    seed: int = 42,
    link_mbps: float = 10.0,
    queue_size: int = 50,
    epoch_interval: float = 5.0,
    warmup_time: float = 30.0,
    fairness_weight: float = 0.7,
    log_interval: float = 0.5,
) -> list:
    """
    Compares static schedulers vs DKernelUCB in two modes:
      - cold-start: bandit starts with no prior data
      - warm-start: bandit is pre-trained via run_warmup_simulation()
    """
    link_bps = int(link_mbps * 1_000_000)

    results = experiment_1_static_comparison(
        sim_time=sim_time, seed=seed, link_mbps=link_mbps,
        queue_size=queue_size, epoch_interval=log_interval,
    )

    cold_scheds = _make_arm_schedulers()
    cold_bandit = DKernelUCBScheduler(n_users=N_USERS, schedulers=cold_scheds)
    logger_cold = MetricsLogger()
    cold_result = run_bandit_simulation(
        bandit=cold_bandit,
        schedulers=cold_scheds,
        sim_time=sim_time,
        epoch_interval=epoch_interval,
        seed=seed,
        link_capacity_bps=link_bps,
        max_queue_size=queue_size,
        logger=logger_cold,
        log_interval=log_interval,
        fairness_weight=fairness_weight,
    )
    cold_result["scheduler"] = "DKernelUCB-cold"
    cold_result["logger"] = logger_cold
    results.append(cold_result)

    warmup_scheds = _make_arm_schedulers()
    observations = run_warmup_simulation(
        schedulers=warmup_scheds,
        warmup_time=warmup_time,
        epoch_interval=epoch_interval,
        seed=seed,
        link_capacity_bps=link_bps,
        max_queue_size=queue_size,
        fairness_weight=fairness_weight,
    )

    warm_scheds = _make_arm_schedulers()
    warm_bandit = DKernelUCBScheduler(n_users=N_USERS, schedulers=warm_scheds)
    warm_bandit.pretrain(observations)
    logger_warm = MetricsLogger()
    warm_result = run_bandit_simulation(
        bandit=warm_bandit,
        schedulers=warm_scheds,
        sim_time=sim_time,
        epoch_interval=epoch_interval,
        seed=seed,
        link_capacity_bps=link_bps,
        max_queue_size=queue_size,
        logger=logger_warm,
        log_interval=log_interval,
        fairness_weight=fairness_weight,
    )
    warm_result["scheduler"] = "DKernelUCB-warm"
    warm_result["logger"] = logger_warm
    results.append(warm_result)

    return results


def experiment_3_nonstationary(
    sim_time: float = 100.0,
    seed: int = 42,
    link_mbps: float = 10.0,
    queue_size: int = 50,
    event_time: float = 50.0,
    epoch_interval: float = 0.5,
    bandit_epoch_interval: float = 5.0,
    warmup_time: float = 30.0,
    fairness_weight: float = 0.7,
) -> dict:
    link_bps = int(link_mbps * 1_000_000)
    results = {}

    for sched_cls in _STATIC_SCHEDULERS:
        sched = sched_cls(n_users=8)
        logger = MetricsLogger()
        result = run_nonstationary_simulation(
            scheduler=sched,
            sim_time=sim_time,
            seed=seed,
            link_capacity_bps=link_bps,
            max_queue_size=queue_size,
            event_time=event_time,
            logger=logger,
            epoch_interval=epoch_interval,
        )
        result["logger"] = logger
        results[result["scheduler"]] = result

    # Warmup uses 6-user traffic; context dimensions and scheduler names match the 8-user run
    warmup_scheds = _make_arm_schedulers()
    observations = run_warmup_simulation(
        schedulers=warmup_scheds,
        warmup_time=warmup_time,
        epoch_interval=bandit_epoch_interval,
        seed=seed,
        link_capacity_bps=link_bps,
        max_queue_size=queue_size,
        fairness_weight=fairness_weight,
    )

    ns_scheds = [FIFOScheduler(8), PriorityScheduler(8), WFQScheduler(8)]
    bandit = DKernelUCBScheduler(n_users=8, schedulers=ns_scheds)
    bandit.pretrain(observations)

    logger_bandit = MetricsLogger()
    bandit_result = run_bandit_nonstationary_simulation(
        bandit=bandit,
        schedulers=ns_scheds,
        sim_time=sim_time,
        epoch_interval=bandit_epoch_interval,
        seed=seed,
        link_capacity_bps=link_bps,
        max_queue_size=queue_size,
        event_time=event_time,
        logger=logger_bandit,
        log_interval=epoch_interval,
        fairness_weight=fairness_weight,
    )
    bandit_result["scheduler"] = "DKernelUCB-warm"
    bandit_result["logger"] = logger_bandit
    results["DKernelUCB-warm"] = bandit_result

    return results


def experiment_4_ablation(ablation_bandits: list, **kwargs) -> list:
    """
    Ablation study: runs each bandit variant through run_bandit_simulation
    so each algorithm can actually learn, then compares final metrics.
    """
    link_bps = int(kwargs.get("link_mbps", 10.0) * 1_000_000)
    results = []

    for bandit in ablation_bandits:
        logger = MetricsLogger()
        result = run_bandit_simulation(
            bandit=bandit,
            schedulers=bandit.schedulers,
            sim_time=kwargs.get("sim_time", 100.0),
            epoch_interval=kwargs.get("epoch_interval", 5.0),
            seed=kwargs.get("seed", 42),
            link_capacity_bps=link_bps,
            max_queue_size=kwargs.get("queue_size", 50),
            logger=logger,
            log_interval=kwargs.get("log_interval", 0.5),
            fairness_weight=kwargs.get("fairness_weight", 0.7),
        )
        result["scheduler"] = bandit.__class__.__name__
        result["logger"] = logger
        results.append(result)

    return results


def experiment_5_reward_sweep(
    sim_time: float = 100.0,
    seed: int = 42,
    link_mbps: float = 10.0,
    queue_size: int = 50,
    weight_steps: int = 11,
    extra_schedulers: list = None,
    bandit_factories: list = None,
) -> list:
    link_bps = int(link_mbps * 1_000_000)
    weights = [round(w, 2) for w in np.linspace(0.0, 1.0, weight_steps)]
    records = []

    scheduler_factories = [(cls.__name__, cls) for cls in _STATIC_SCHEDULERS]
    if extra_schedulers:
        scheduler_factories += extra_schedulers

    for w in weights:
        for name, factory in scheduler_factories:
            sched = factory(n_users=N_USERS)
            result = run_simulation(
                scheduler=sched,
                sim_time=sim_time,
                seed=seed,
                link_capacity_bps=link_bps,
                max_queue_size=queue_size,
                fairness_weight=w,
            )
            records.append({
                "fairness_weight": w,
                "throughput_weight": round(1.0 - w, 2),
                "scheduler": result["scheduler"],
                "jfi": result["jains_fairness_index"],
                "normalized_throughput": result["normalized_throughput"],
                "composite_reward": result["composite_reward"],
            })

    if bandit_factories:
        for w in weights:
            for name, factory in bandit_factories:
                scheds = _make_arm_schedulers()
                bandit = factory(n_users=N_USERS, schedulers=scheds)
                result = run_bandit_simulation(
                    bandit=bandit,
                    schedulers=scheds,
                    sim_time=sim_time,
                    epoch_interval=5.0,
                    seed=seed,
                    link_capacity_bps=link_bps,
                    max_queue_size=queue_size,
                    fairness_weight=w,
                )
                records.append({
                    "fairness_weight": w,
                    "throughput_weight": round(1.0 - w, 2),
                    "scheduler": name,
                    "jfi": result["jains_fairness_index"],
                    "normalized_throughput": result["normalized_throughput"],
                    "composite_reward": result["composite_reward"],
                })

    return records
