from abc import ABC, abstractmethod
from collections import deque


class BaseScheduler(ABC):
    def __init__(self, n_users: int):
        self.n_users = n_users

    @abstractmethod
    def select(self, user_queues: dict[int, deque]):
        ...

    def __repr__(self):
        return f"{self.__class__.__name__}(n_users={self.n_users})"
