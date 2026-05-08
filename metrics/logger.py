import csv
from dataclasses import dataclass


@dataclass
class EpochSnapshot:
    time: float
    scheduler: str
    jfi: float
    normalized_throughput: float
    composite_reward: float
    per_user_throughput_bps: list
    per_user_avg_delay_s: list
    packet_drops: list
    n_active_users: int


class MetricsLogger:

    def __init__(self):
        self._snapshots: list[EpochSnapshot] = []

    def record(self, time: float, ap):
        m = ap.fairness_evaluation()
        active = sum(1 for s in ap.stats.values() if s.generated_packets > 0)
        self._snapshots.append(EpochSnapshot(
            time=time,
            scheduler=m["scheduler"],
            jfi=m["jains_fairness_index"],
            normalized_throughput=m["normalized_throughput"],
            composite_reward=m["composite_reward"],
            per_user_throughput_bps=list(m["per_user_throughput_bps"]),
            per_user_avg_delay_s=list(m["per_user_avg_delay_s"]),
            packet_drops=list(m["packet_drops"]),
            n_active_users=active,
        ))

    def snapshots(self) -> list:
        return list(self._snapshots)

    def times(self) -> list:
        return [s.time for s in self._snapshots]

    def jfi_series(self) -> list:
        return [s.jfi for s in self._snapshots]

    def throughput_series(self) -> list:
        return [s.normalized_throughput for s in self._snapshots]

    def active_users_series(self) -> list:
        return [s.n_active_users for s in self._snapshots]

    def to_records(self) -> list:
        rows = []
        for s in self._snapshots:
            row = {
                "time": s.time,
                "scheduler": s.scheduler,
                "jfi": round(s.jfi, 6),
                "normalized_throughput": round(s.normalized_throughput, 6),
                "composite_reward": round(s.composite_reward, 6),
                "n_active_users": s.n_active_users,
            }
            for uid, (tp, dl, dr) in enumerate(zip(
                s.per_user_throughput_bps,
                s.per_user_avg_delay_s,
                s.packet_drops,
            )):
                row[f"user{uid}_throughput_bps"] = round(tp, 2)
                row[f"user{uid}_avg_delay_s"] = round(dl, 6)
                row[f"user{uid}_drops"] = dr
            rows.append(row)
        return rows

    def export_csv(self, path: str):
        rows = self.to_records()
        if not rows:
            return
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def summary(self) -> dict:
        if not self._snapshots:
            return {}
        jfis = self.jfi_series()
        tps = self.throughput_series()
        n = len(jfis)
        return {
            "scheduler": self._snapshots[-1].scheduler,
            "mean_jfi": round(sum(jfis) / n, 6),
            "min_jfi": round(min(jfis), 6),
            "max_jfi": round(max(jfis), 6),
            "mean_normalized_throughput": round(sum(tps) / n, 6),
            "n_snapshots": n,
        }
