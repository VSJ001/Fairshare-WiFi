from .base import BaseScheduler

DEFAULT_WEIGHTS = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0}


class WFQScheduler(BaseScheduler):

    def __init__(self, n_users: int, weights: dict = None):
        super().__init__(n_users)
        self.weights = {uid: (weights or DEFAULT_WEIGHTS).get(uid, 1.0)
                        for uid in range(n_users)}
        self._vft: dict[int, float] = {uid: 0.0 for uid in range(n_users)}
        self._virtual_clock: float = 0.0

    def _assign_virtual_finish_time(self, packet) -> float:
        uid = packet.user_id
        w = self.weights[uid]
        virtual_work = packet.size_bits / w
        new_vft = max(self._virtual_clock, self._vft[uid]) + virtual_work
        self._vft[uid] = new_vft
        return new_vft

    def notify_enqueue(self, packet):
        packet._vft = self._assign_virtual_finish_time(packet)

    def notify_served(self, packet, user_queues):
        active_weights = sum(self.weights[uid] for uid, q in user_queues.items() if q)
        if active_weights > 0:
            self._virtual_clock += packet.size_bits / active_weights

    def select(self, user_queues):
        best_pkt = None
        best_uid = None
        best_vft = float("inf")

        for uid, q in user_queues.items():
            if not q:
                continue
            head = q[0]
            vft = getattr(head, "_vft", float("inf"))
            if vft < best_vft:
                best_pkt = head
                best_uid = uid
                best_vft = vft

        if best_uid is not None:
            return user_queues[best_uid].popleft()
        return None
