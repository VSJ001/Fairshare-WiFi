from .base import BaseScheduler

TRAFFIC_PRIORITY = {
    "Periodic": 0,
    "Poisson":  1,
    "ON/OFF":   2,
}
DEFAULT_PRIORITY = 99


class PriorityScheduler(BaseScheduler):

    def select(self, user_queues):
        best_pkt = None
        best_uid = None
        best_level = DEFAULT_PRIORITY + 1
        best_arrival = float("inf")

        for uid, q in user_queues.items():
            if not q:
                continue
            head = q[0]
            level = TRAFFIC_PRIORITY.get(head.traffic_type, DEFAULT_PRIORITY)

            if (level < best_level) or (level == best_level and head.arrival_time < best_arrival):
                best_pkt = head
                best_uid = uid
                best_level = level
                best_arrival = head.arrival_time

        if best_uid is not None:
            return user_queues[best_uid].popleft()
        return None
