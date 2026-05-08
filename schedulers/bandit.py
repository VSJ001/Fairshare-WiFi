import math
import numpy as np
from .base import BaseScheduler
from .fifo import FIFOScheduler
from .priority import PriorityScheduler
from .wfq import WFQScheduler


def _make_arm_schedulers(n_users):
    return [
        FIFOScheduler(n_users=n_users),
        PriorityScheduler(n_users=n_users),
        WFQScheduler(n_users=n_users),
    ]


class _BanditMixin:
    """
    select(arg):
      - arg is a list/array  → bandit mode: pick scheduler, return it
      - arg is a dict        → packet mode: delegate to current scheduler
    """

    def select(self, arg):
        if isinstance(arg, dict):
            return self._current_scheduler.select(arg)
        return self.select_scheduler(arg)

    def notify_enqueue(self, packet):
        if hasattr(self._current_scheduler, "notify_enqueue"):
            self._current_scheduler.notify_enqueue(packet)

    def notify_served(self, packet, user_queues):
        if hasattr(self._current_scheduler, "notify_served"):
            self._current_scheduler.notify_served(packet, user_queues)


class PlainUCBScheduler(_BanditMixin, BaseScheduler):
    """UCB1 bandit — selects among FIFO / Priority / WFQ with no context."""

    def __init__(self, n_users: int, schedulers=None):
        super().__init__(n_users)
        self.schedulers = schedulers if schedulers is not None else _make_arm_schedulers(n_users)
        self.n_arms = len(self.schedulers)
        self._counts = [0] * self.n_arms
        self._values = [0.0] * self.n_arms
        self._total = 0
        self._current_arm = 0
        self._current_scheduler = self.schedulers[0]

    def select_arm(self, context=None):
        for i in range(self.n_arms):
            if self._counts[i] == 0:
                return i
        ucb_scores = [
            self._values[i] + math.sqrt(2 * math.log(self._total) / self._counts[i])
            for i in range(self.n_arms)
        ]
        return int(np.argmax(ucb_scores))

    def select_scheduler(self, context=None):
        arm = self.select_arm(context)
        self._current_arm = arm
        self._current_scheduler = self.schedulers[arm]
        return self._current_scheduler

    def update(self, context, chosen_scheduler, reward: float):
        arm = self.schedulers.index(chosen_scheduler)
        self._counts[arm] += 1
        self._total += 1
        self._values[arm] += (reward - self._values[arm]) / self._counts[arm]


class LinUCBScheduler(_BanditMixin, BaseScheduler):
    """
    LinUCB contextual bandit using the 4-dim context from get_context():
      [avg_queue_depth, active_users, frac_high_priority, current_jfi]

    UCB score per arm:  θ_a^T x + α √(x^T A_a⁻¹ x)
    Update:             A_a += x xᵀ,  b_a += r x
    """

    def __init__(self, n_users: int, schedulers=None,
                 alpha: float = 1.0, context_dim: int = 4):
        super().__init__(n_users)
        self.schedulers = schedulers if schedulers is not None else _make_arm_schedulers(n_users)
        self.n_arms = len(self.schedulers)
        self.alpha = alpha
        self.d = context_dim
        self._A = [np.eye(self.d) for _ in range(self.n_arms)]
        self._b = [np.zeros(self.d) for _ in range(self.n_arms)]
        self._current_arm = 0
        self._current_scheduler = self.schedulers[0]

    def select_arm(self, context):
        x = np.array(context, dtype=float)
        scores = []
        for i in range(self.n_arms):
            A_inv = np.linalg.inv(self._A[i])
            theta = A_inv @ self._b[i]
            bonus = self.alpha * math.sqrt(max(0.0, float(x @ A_inv @ x)))
            scores.append(float(theta @ x) + bonus)
        return int(np.argmax(scores))

    def select_scheduler(self, context):
        arm = self.select_arm(context)
        self._current_arm = arm
        self._current_scheduler = self.schedulers[arm]
        return self._current_scheduler

    def update(self, context, chosen_scheduler, reward: float):
        arm = self.schedulers.index(chosen_scheduler)
        x = np.array(context, dtype=float)
        self._A[arm] += np.outer(x, x)
        self._b[arm] += reward * x


class DLinUCBScheduler(_BanditMixin, BaseScheduler):
    """
    Discounted LinUCB — same as LinUCB but old observations are decayed by γ
    each update, allowing adaptation to non-stationary traffic.

    Discounted update:  A_a ← γ A_a + x xᵀ
                        b_a ← γ b_a + r x
    """

    def __init__(self, n_users: int, schedulers=None,
                 alpha: float = 1.0, gamma: float = 0.95, context_dim: int = 4):
        super().__init__(n_users)
        self.schedulers = schedulers if schedulers is not None else _make_arm_schedulers(n_users)
        self.n_arms = len(self.schedulers)
        self.alpha = alpha
        self.gamma = gamma
        self.d = context_dim
        self._A = [np.eye(self.d) for _ in range(self.n_arms)]
        self._b = [np.zeros(self.d) for _ in range(self.n_arms)]
        self._current_arm = 0
        self._current_scheduler = self.schedulers[0]

    def select_arm(self, context):
        x = np.array(context, dtype=float)
        scores = []
        for i in range(self.n_arms):
            # Add small regularization to prevent singular matrix with aggressive gamma
            A_reg = self._A[i] + 1e-6 * np.eye(self.d)
            A_inv = np.linalg.inv(A_reg)
            theta = A_inv @ self._b[i]
            bonus = self.alpha * math.sqrt(max(0.0, float(x @ A_inv @ x)))
            scores.append(float(theta @ x) + bonus)
        return int(np.argmax(scores))

    def select_scheduler(self, context):
        arm = self.select_arm(context)
        self._current_arm = arm
        self._current_scheduler = self.schedulers[arm]
        return self._current_scheduler

    def update(self, context, chosen_scheduler, reward: float):
        arm = self.schedulers.index(chosen_scheduler)
        x = np.array(context, dtype=float)
        self._A[arm] = self.gamma * self._A[arm] + np.outer(x, x)
        self._b[arm] = self.gamma * self._b[arm] + reward * x


class DKernelUCBScheduler(_BanditMixin, BaseScheduler):
    """
    Discounted Kernel UCB with Gaussian RBF kernel.

    Per-arm data stored as list of [context, reward, weight].
    Each update discounts existing weights by γ and adds a new point with w=1.

    Prediction via weighted kernel ridge regression:
        K̃[i,j] = √w_i · k(x_i, x_j) · √w_j
        μ(x)   = k̃(x)ᵀ (K̃ + λI)⁻¹ r̃
        σ²(x)  = k(x,x) − k̃(x)ᵀ (K̃ + λI)⁻¹ k̃(x)
        score  = μ(x) + β √σ²(x)

    σ is auto-tuned each step via median heuristic on all stored contexts.
    pretrain() loads warm-start triples from run_warmup_simulation().
    """

    def __init__(self, n_users: int, schedulers=None,
                 gamma: float = 0.95, beta: float = 2.0,
                 sigma: float = 1.0, reg: float = 1e-3,
                 auto_tune_sigma: bool = True, context_dim: int = 4):
        super().__init__(n_users)
        self.schedulers = schedulers if schedulers is not None else _make_arm_schedulers(n_users)
        self.n_arms = len(self.schedulers)
        self.gamma = gamma
        self.beta = beta
        self.sigma = sigma
        self.reg = reg
        self.auto_tune_sigma = auto_tune_sigma
        self.d = context_dim
        # Per-arm: list of [context_np_array, reward_float, weight_float]
        self._data: list[list] = [[] for _ in range(self.n_arms)]
        self._current_arm = 0
        self._current_scheduler = self.schedulers[0]

    # --- kernel & sigma tuning ----------------------------------------------

    def _rbf(self, x1: np.ndarray, x2: np.ndarray) -> float:
        diff = x1 - x2
        return math.exp(-float(np.dot(diff, diff)) / (2.0 * self.sigma ** 2))

    def _tune_sigma(self):
        all_x = [entry[0] for arm_data in self._data for entry in arm_data]
        if len(all_x) < 2:
            return
        dists = [
            float(np.linalg.norm(all_x[i] - all_x[j]))
            for i in range(len(all_x))
            for j in range(i + 1, len(all_x))
        ]
        self.sigma = float(np.median(dists)) / math.sqrt(2.0) + 1e-8

    # --- weighted KRR prediction --------------------------------------------

    def _predict(self, arm: int, x: np.ndarray):
        data = self._data[arm]
        if not data:
            return 0.0, 1.0   # no data → zero mean, max uncertainty

        n = len(data)
        X = np.array([e[0] for e in data])          # (n, d)
        r = np.array([e[1] for e in data])           # (n,)
        w = np.array([e[2] for e in data])           # (n,)

        K = np.array([[self._rbf(X[i], X[j]) for j in range(n)] for i in range(n)])

        # Weighted kernel matrix: K̃[i,j] = √w_i · k(i,j) · √w_j
        sqrt_w = np.sqrt(w)
        K_tilde = (sqrt_w[:, None] * K) * sqrt_w[None, :]
        r_tilde = sqrt_w * r

        A = K_tilde + self.reg * np.eye(n)
        alpha = np.linalg.solve(A, r_tilde)

        # Weighted kernel vector for query x
        k_x = np.array([self._rbf(x, X[i]) for i in range(n)])
        k_tilde_x = sqrt_w * k_x

        mu = float(k_tilde_x @ alpha)
        var = max(0.0, self._rbf(x, x) - float(k_tilde_x @ np.linalg.solve(A, k_tilde_x)))
        return mu, var

    # --- bandit interface ---------------------------------------------------

    def select_arm(self, context):
        x = np.array(context, dtype=float)
        scores = [
            mu + self.beta * math.sqrt(var)
            for mu, var in (self._predict(i, x) for i in range(self.n_arms))
        ]
        return int(np.argmax(scores))

    def select_scheduler(self, context):
        if self.auto_tune_sigma:
            self._tune_sigma()
        arm = self.select_arm(context)
        self._current_arm = arm
        self._current_scheduler = self.schedulers[arm]
        return self._current_scheduler

    def update(self, context, chosen_scheduler, reward: float):
        arm = self.schedulers.index(chosen_scheduler)
        x = np.array(context, dtype=float)
        for entry in self._data[arm]:
            entry[2] *= self.gamma
        self._data[arm].append([x, float(reward), 1.0])

    def pretrain(self, observations: list):
        """
        Warm-start from run_warmup_simulation() burn-in data.

        observations: list of dicts with keys:
            'context'   — 4-value list from get_context()
            'scheduler' — class name string (e.g. 'FIFOScheduler')
            'reward'    — float composite reward
        """
        sched_names = [s.__class__.__name__ for s in self.schedulers]
        for obs in observations:
            if obs["scheduler"] not in sched_names:
                continue
            arm = sched_names.index(obs["scheduler"])
            x = np.array(obs["context"], dtype=float)
            for entry in self._data[arm]:
                entry[2] *= self.gamma
            self._data[arm].append([x, float(obs["reward"]), 1.0])
