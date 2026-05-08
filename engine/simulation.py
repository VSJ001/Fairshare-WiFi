import simpy
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


from wireless_models import PoissonTraffic, OnOffTraffic, PeriodicTraffic
from engine.access_point import AccessPoint


def _logging_process(env, ap, logger, epoch_interval):
    while True:
        yield env.timeout(epoch_interval)
        logger.record(env.now, ap)


def run_simulation(scheduler, sim_time=100, seed=42,
                   link_capacity_bps=10_000_000, max_queue_size=50,
                   logger=None, epoch_interval=0.5, fairness_weight=0.7):
    np.random.seed(seed)
    env = simpy.Environment()

    n_users = 6
    ap = AccessPoint(
        env,
        n_users=n_users,
        link_capacity_bps=link_capacity_bps,
        scheduler=scheduler,
        max_queue_size=max_queue_size,
        fairness_weight=fairness_weight,
    )

    traffic_sources = [
        # User 0: HD video streaming (Netflix/YouTube 720p) — long TCP bursts, dominant load
        OnOffTraffic(env, ap, user_id=0, on_rate_pps=300, packet_size_bits=12000,
                     mean_on=15.0, mean_off=5.0),      # avg ~2.7 Mbps
        # User 1: Video call (Zoom with video enabled) — constant CBR
        PoissonTraffic(env, ap, user_id=1, rate_pps=120, packet_size_bits=8000),  # 960 kbps
        # User 2: Web browsing / social media — short high-rate page-load bursts
        OnOffTraffic(env, ap, user_id=2, on_rate_pps=350, packet_size_bits=8000,
                     mean_on=1.5, mean_off=9.0),        # avg ~400 kbps
        # User 3: Standard video streaming (480p) — moderate sustained TCP bursts
        OnOffTraffic(env, ap, user_id=3, on_rate_pps=180, packet_size_bits=8000,
                     mean_on=12.0, mean_off=6.0),       # avg ~960 kbps
        # User 4: VoIP audio (Teams/WhatsApp audio-only) — low-rate CBR
        PoissonTraffic(env, ap, user_id=4, rate_pps=50,  packet_size_bits=3200),  # 160 kbps
        # User 5: Background IoT / smart-device beacon — negligible periodic probes
        PeriodicTraffic(env, ap, user_id=5, period_s=2.0, packet_size_bits=1600), # ~0.8 kbps
    ]
    # Total avg offered load ≈ 5.2 Mbps vs 5 Mbps link (~104%)
    # Peak (all ON simultaneously) ≈ 9 Mbps — realistic campus WiFi burst congestion

    for source in traffic_sources:
        env.process(source.run())

    env.process(ap.service_process())

    if logger is not None:
        env.process(_logging_process(env, ap, logger, epoch_interval))

    env.run(until=sim_time)

    return ap.fairness_evaluation()


def run_nonstationary_simulation(scheduler, sim_time=100, seed=42,
                                  link_capacity_bps=10_000_000, max_queue_size=50,
                                  n_initial=3, event_time=50.0,
                                  logger=None, epoch_interval=0.5):
    np.random.seed(seed)
    env = simpy.Environment()

    total_users = 8
    ap = AccessPoint(
        env,
        n_users=total_users,
        link_capacity_bps=link_capacity_bps,
        scheduler=scheduler,
        max_queue_size=max_queue_size,
    )

    initial_sources = [
        # 3 light users before event — nearly idle load (~0.29 Mbps total)
        # User 0: Light web browsing (checking email/Moodle)
        OnOffTraffic(env, ap, user_id=0, on_rate_pps=150, packet_size_bits=8000,
                     mean_on=1.5, mean_off=12.0),      # avg ~133 kbps
        # User 1: VoIP audio call
        PoissonTraffic(env, ap, user_id=1, rate_pps=50, packet_size_bits=3200),   # 160 kbps
        # User 2: Background IoT device
        PeriodicTraffic(env, ap, user_id=2, period_s=3.0, packet_size_bits=1600), # ~0.5 kbps
    ]

    added_sources = [
        # 5 heavy users join at event_time — "class ends, everyone goes online"
        # (~5.2 Mbps avg added, total post-event ~5.5 Mbps = 110% of 5 Mbps link)
        # User 3: HD video streaming (Netflix)
        OnOffTraffic(env, ap, user_id=3, on_rate_pps=300, packet_size_bits=12000,
                     mean_on=15.0, mean_off=5.0),      # avg ~2.7 Mbps
        # User 4: Video call (Zoom)
        PoissonTraffic(env, ap, user_id=4, rate_pps=120, packet_size_bits=8000),  # 960 kbps
        # User 5: Standard video streaming
        OnOffTraffic(env, ap, user_id=5, on_rate_pps=180, packet_size_bits=8000,
                     mean_on=12.0, mean_off=6.0),       # avg ~960 kbps
        # User 6: Web browsing (active page loads)
        OnOffTraffic(env, ap, user_id=6, on_rate_pps=350, packet_size_bits=8000,
                     mean_on=1.5, mean_off=9.0),        # avg ~400 kbps
        # User 7: VoIP audio
        PoissonTraffic(env, ap, user_id=7, rate_pps=50, packet_size_bits=3200),   # 160 kbps
    ]

    for src in initial_sources:
        env.process(src.run())

    def _inject_users():
        yield env.timeout(event_time)
        for src in added_sources:
            env.process(src.run())

    env.process(_inject_users())
    env.process(ap.service_process())

    if logger is not None:
        env.process(_logging_process(env, ap, logger, epoch_interval))

    env.run(until=sim_time)

    result = ap.fairness_evaluation()
    result["event_time"] = event_time
    return result


def run_bandit_simulation(bandit, schedulers, sim_time=100, epoch_interval=5.0,
                          seed=42, link_capacity_bps=10_000_000, max_queue_size=50,
                          logger=None, log_interval=0.5, fairness_weight=0.7):
    np.random.seed(seed)
    env = simpy.Environment()

    n_users = 6
    ap = AccessPoint(
        env,
        n_users=n_users,
        link_capacity_bps=link_capacity_bps,
        scheduler=schedulers[0],
        max_queue_size=max_queue_size,
        fairness_weight=fairness_weight,
    )

    traffic_sources = [
        # User 0: HD video streaming (Netflix/YouTube 720p) — long TCP bursts, dominant load
        OnOffTraffic(env, ap, user_id=0, on_rate_pps=300, packet_size_bits=12000,
                     mean_on=15.0, mean_off=5.0),      # avg ~2.7 Mbps
        # User 1: Video call (Zoom with video enabled) — constant CBR
        PoissonTraffic(env, ap, user_id=1, rate_pps=120, packet_size_bits=8000),  # 960 kbps
        # User 2: Web browsing / social media — short high-rate page-load bursts
        OnOffTraffic(env, ap, user_id=2, on_rate_pps=350, packet_size_bits=8000,
                     mean_on=1.5, mean_off=9.0),        # avg ~400 kbps
        # User 3: Standard video streaming (480p) — moderate sustained TCP bursts
        OnOffTraffic(env, ap, user_id=3, on_rate_pps=180, packet_size_bits=8000,
                     mean_on=12.0, mean_off=6.0),       # avg ~960 kbps
        # User 4: VoIP audio (Teams/WhatsApp audio-only) — low-rate CBR
        PoissonTraffic(env, ap, user_id=4, rate_pps=50,  packet_size_bits=3200),  # 160 kbps
        # User 5: Background IoT / smart-device beacon — negligible periodic probes
        PeriodicTraffic(env, ap, user_id=5, period_s=2.0, packet_size_bits=1600), # ~0.8 kbps
    ]

    for source in traffic_sources:
        env.process(source.run())

    env.process(ap.service_process())

    if logger is not None:
        env.process(_logging_process(env, ap, logger, log_interval))

    def _bandit_epoch_process():
        while True:
            context = ap.get_context()
            chosen = bandit.select(context)
            ap.swap_scheduler(chosen)
            yield env.timeout(epoch_interval)
            reward = ap.fairness_evaluation()["composite_reward"]
            bandit.update(context, chosen, reward)

    env.process(_bandit_epoch_process())
    env.run(until=sim_time)

    return ap.fairness_evaluation()


def run_bandit_nonstationary_simulation(
    bandit, schedulers, sim_time=100, epoch_interval=5.0,
    seed=42, link_capacity_bps=10_000_000, max_queue_size=50,
    event_time=50.0, logger=None, log_interval=0.5, fairness_weight=0.7,
):
    """
    Bandit meta-scheduler on the non-stationary scenario.
    3 users active from t=0; 5 more join at event_time.
    The bandit's epoch process runs in parallel — context, select, swap, reward, update.
    """
    np.random.seed(seed)
    env = simpy.Environment()

    total_users = 8
    ap = AccessPoint(
        env,
        n_users=total_users,
        link_capacity_bps=link_capacity_bps,
        scheduler=schedulers[0],
        max_queue_size=max_queue_size,
        fairness_weight=fairness_weight,
    )

    initial_sources = [
        OnOffTraffic(env, ap, user_id=0, on_rate_pps=150, packet_size_bits=8000,
                     mean_on=1.5, mean_off=12.0),
        PoissonTraffic(env, ap, user_id=1, rate_pps=50, packet_size_bits=3200),
        PeriodicTraffic(env, ap, user_id=2, period_s=3.0, packet_size_bits=1600),
    ]
    added_sources = [
        OnOffTraffic(env, ap, user_id=3, on_rate_pps=300, packet_size_bits=12000,
                     mean_on=15.0, mean_off=5.0),
        PoissonTraffic(env, ap, user_id=4, rate_pps=120, packet_size_bits=8000),
        OnOffTraffic(env, ap, user_id=5, on_rate_pps=180, packet_size_bits=8000,
                     mean_on=12.0, mean_off=6.0),
        OnOffTraffic(env, ap, user_id=6, on_rate_pps=350, packet_size_bits=8000,
                     mean_on=1.5, mean_off=9.0),
        PoissonTraffic(env, ap, user_id=7, rate_pps=50, packet_size_bits=3200),
    ]

    for src in initial_sources:
        env.process(src.run())

    def _inject_users():
        yield env.timeout(event_time)
        for src in added_sources:
            env.process(src.run())

    def _bandit_epoch_process():
        while True:
            context = ap.get_context()
            chosen = bandit.select(context)
            ap.swap_scheduler(chosen)
            yield env.timeout(epoch_interval)
            reward = ap.fairness_evaluation()["composite_reward"]
            bandit.update(context, chosen, reward)

    env.process(_inject_users())
    env.process(ap.service_process())
    if logger is not None:
        env.process(_logging_process(env, ap, logger, log_interval))
    env.process(_bandit_epoch_process())
    env.run(until=sim_time)

    result = ap.fairness_evaluation()
    result["event_time"] = event_time
    return result


def run_warmup_simulation(schedulers, warmup_time=30.0, epoch_interval=5.0,
                          seed=0, link_capacity_bps=10_000_000,
                          max_queue_size=50, fairness_weight=0.7):
    observations = []

    for scheduler in schedulers:
        np.random.seed(seed)
        env = simpy.Environment()

        n_users = 6
        ap = AccessPoint(
            env,
            n_users=n_users,
            link_capacity_bps=link_capacity_bps,
            scheduler=scheduler,
            max_queue_size=max_queue_size,
            fairness_weight=fairness_weight,
        )

        traffic_sources = [
            OnOffTraffic(env, ap, user_id=0, on_rate_pps=300, packet_size_bits=12000,
                         mean_on=15.0, mean_off=5.0),
            PoissonTraffic(env, ap, user_id=1, rate_pps=120, packet_size_bits=8000),
            OnOffTraffic(env, ap, user_id=2, on_rate_pps=350, packet_size_bits=8000,
                         mean_on=1.5, mean_off=9.0),
            OnOffTraffic(env, ap, user_id=3, on_rate_pps=180, packet_size_bits=8000,
                         mean_on=12.0, mean_off=6.0),
            PoissonTraffic(env, ap, user_id=4, rate_pps=50,  packet_size_bits=3200),
            PeriodicTraffic(env, ap, user_id=5, period_s=2.0, packet_size_bits=1600),
        ]

        for source in traffic_sources:
            env.process(source.run())

        env.process(ap.service_process())

        epoch_snapshots = []

        def _capture_process():
            while True:
                yield env.timeout(epoch_interval)
                ctx = ap.get_context()
                reward = ap.fairness_evaluation()["composite_reward"]
                epoch_snapshots.append((ctx, reward))

        env.process(_capture_process())
        env.run(until=warmup_time)

        for ctx, reward in epoch_snapshots:
            observations.append({
                "context": ctx,
                "scheduler": scheduler.__class__.__name__,
                "reward": reward,
            })

    return observations
