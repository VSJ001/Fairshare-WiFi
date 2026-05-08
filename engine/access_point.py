from collections import deque
from wireless_models import UserStats, jains_fairness_index, normalized_throughput


class AccessPoint:

    def __init__(self, env, n_users, link_capacity_bps, scheduler,
                 max_queue_size=50, fairness_weight=0.7):
        self.env = env
        self.n_users = n_users
        self.link_capacity_bps = link_capacity_bps
        self.scheduler = scheduler
        self.max_queue_size = max_queue_size
        self.fairness_weight = fairness_weight

        self.user_queues = {uid: deque() for uid in range(n_users)}
        self.stats = {uid: UserStats() for uid in range(n_users)}

    def enqueue_packet(self, packet):
        uid = packet.user_id
        self.stats[uid].generated_packets += 1

        if len(self.user_queues[uid]) >= self.max_queue_size:
            self.stats[uid].dropped_packets += 1
            return

        if hasattr(self.scheduler, "notify_enqueue"):
            self.scheduler.notify_enqueue(packet)

        self.user_queues[uid].append(packet)

    def service_process(self):
        while True:
            pkt = self.scheduler.select(self.user_queues)

            if pkt is None:
                yield self.env.timeout(0.001)
                continue

            transmission_time = pkt.size_bits / self.link_capacity_bps
            yield self.env.timeout(transmission_time)

            delay = self.env.now - pkt.arrival_time
            s = self.stats[pkt.user_id]
            s.served_packets += 1
            s.served_bits += pkt.size_bits
            s.total_delay += delay

            if hasattr(self.scheduler, "notify_served"):
                self.scheduler.notify_served(pkt, self.user_queues)

    def swap_scheduler(self, new_scheduler):
        self.scheduler = new_scheduler

    def get_context(self):
        queue_depths = [len(self.user_queues[uid]) for uid in range(self.n_users)]
        avg_queue_depth = sum(queue_depths) / self.n_users
        n_active_users = float(sum(1 for d in queue_depths if d > 0))

        total_queued = sum(queue_depths)
        if total_queued > 0:
            high_pri_count = sum(
                sum(1 for pkt in self.user_queues[uid] if pkt.size_bits <= 4000)
                for uid in range(self.n_users)
            )
            fraction_high_priority = high_pri_count / total_queued
        else:
            fraction_high_priority = 0.0

        now = max(self.env.now, 1e-12)
        throughputs = [self.stats[uid].served_bits / now for uid in range(self.n_users)]
        current_jfi = jains_fairness_index(throughputs)

        return [avg_queue_depth, n_active_users, fraction_high_priority, current_jfi]

    def fairness_evaluation(self):
        now = max(self.env.now, 1e-12)
        per_user_throughput = []
        per_user_delay = []
        drops = []

        for uid in range(self.n_users):
            s = self.stats[uid]
            throughput_bps = s.served_bits / now
            avg_delay = s.total_delay / s.served_packets if s.served_packets > 0 else 0.0

            per_user_throughput.append(throughput_bps)
            per_user_delay.append(avg_delay)
            drops.append(s.dropped_packets)

        jfi = jains_fairness_index(per_user_throughput)
        total_bits = sum(s.served_bits for s in self.stats.values())
        efficiency = normalized_throughput(total_bits, self.link_capacity_bps, now)
        w = self.fairness_weight
        composite_reward = w * jfi + (1.0 - w) * efficiency

        return {
            "scheduler": self.scheduler.__class__.__name__,
            "per_user_throughput_bps": per_user_throughput,
            "per_user_avg_delay_s": per_user_delay,
            "packet_drops": drops,
            "jains_fairness_index": jfi,
            "normalized_throughput": efficiency,
            "composite_reward": composite_reward,
        }
