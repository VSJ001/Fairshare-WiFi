from .base import BaseScheduler


class FIFOScheduler(BaseScheduler):

    def select(self, user_queues):
        oldest_pkt = None
        oldest_uid = None

        for uid, q in user_queues.items():
            if q:
                head = q[0]
                if oldest_pkt is None or head.arrival_time < oldest_pkt.arrival_time:
                    oldest_pkt = head
                    oldest_uid = uid

        if oldest_uid is not None:
            return user_queues[oldest_uid].popleft()
        return None
