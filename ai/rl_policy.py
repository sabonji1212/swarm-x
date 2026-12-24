import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_WEIGHTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "exports",
    "rl_frontier_policy.npz",
)


class RLFrontierPolicy:
    """
    Lightweight 2-hidden-layer MLP policy (8 -> 24 -> 16 -> 1) for multi-robot frontier selection.
    Uses NumPy (with optional PyTorch backend detection) and supports episodic REINFORCE / PPO-lite
    policy-gradient training with checkpoint persistence.
    """

    INPUT_DIM = 8
    H1_DIM = 24
    H2_DIM = 16

    def __init__(self, weights_path: str = DEFAULT_WEIGHTS_PATH, seed: int = 42) -> None:
        self.weights_path = weights_path
        self.rng = np.random.default_rng(seed)
        self.trained_episodes: int = 0
        self.best_coverage_pct: float = 0.0
        self.last_mean_reward: float = 0.0
        self.reward_history: List[float] = []

        try:
            import torch  # noqa: F401
            self.backend = "torch+numpy"
        except Exception:
            self.backend = "numpy-mlp"

        # Prior linear skip weights aligned with 8 frontier features:
        # [inv_dist, norm_gain, voronoi_w, sep_factor, heading_align, clearance, role_range, late_stage]
        self.w_skip = np.array([1.65, 1.35, 1.40, 1.25, 0.55, 0.35, 0.25, 0.45], dtype=np.float32)
        self.w1 = (self.rng.normal(0.0, 0.18, size=(self.INPUT_DIM, self.H1_DIM))).astype(np.float32)
        self.b1 = np.zeros((self.H1_DIM,), dtype=np.float32)
        self.w2 = (self.rng.normal(0.0, 0.18, size=(self.H1_DIM, self.H2_DIM))).astype(np.float32)
        self.b2 = np.zeros((self.H2_DIM,), dtype=np.float32)
        self.w3 = (self.rng.normal(0.0, 0.10, size=(self.H2_DIM, 1))).astype(np.float32)
        self.b3 = np.zeros((1,), dtype=np.float32)
        # Critic Value Head for PPO Actor-Critic (V(s) baseline)
        self.v_w = (self.rng.normal(0.0, 0.10, size=(self.H2_DIM, 1))).astype(np.float32)
        self.v_b = np.zeros((1,), dtype=np.float32)
        self.ppo_clip_eps: float = 0.20
        self.ppo_epochs: int = 3
        self.backend = "numpy-ppo-actor-critic"

        if os.path.exists(self.weights_path):
            self.load(self.weights_path)

    def _forward_with_cache(
        self, features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(features, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        z1 = x @ self.w1 + self.b1
        h1 = np.tanh(z1)
        z2 = h1 @ self.w2 + self.b2
        h2 = np.tanh(z2)
        mlp_out = (h2 @ self.w3 + self.b3).reshape(-1)
        skip_out = x @ self.w_skip
        logits = mlp_out + skip_out
        return logits, x, h1, h2

    def score_candidates(self, features: np.ndarray) -> np.ndarray:
        """Return positive desirability scores for M candidate frontiers (shape: (M,))."""
        if features is None or len(features) == 0:
            return np.zeros((0,), dtype=np.float32)
        logits, _, _, _ = self._forward_with_cache(features)
        logits = logits - float(np.max(logits))
        return np.exp(np.clip(logits, -8.0, 0.0)).astype(np.float32)

    def select_action(
        self,
        features: np.ndarray,
        stochastic: bool = False,
        temperature: float = 0.75,
    ) -> Tuple[int, float, np.ndarray]:
        """Choose candidate index either greedily or via softmax sampling."""
        logits, _, _, _ = self._forward_with_cache(features)
        scaled = logits / max(0.15, float(temperature))
        scaled = scaled - float(np.max(scaled))
        exp_l = np.exp(np.clip(scaled, -12.0, 0.0))
        probs = exp_l / max(1e-8, float(np.sum(exp_l)))
        if stochastic and len(probs) > 1:
            chosen = int(self.rng.choice(len(probs), p=probs))
        else:
            chosen = int(np.argmax(probs))
        log_prob = float(math.log(max(1e-8, float(probs[chosen]))))
        return chosen, log_prob, probs

    def update_from_trajectory(
        self,
        steps_data: List[Tuple[np.ndarray, int, float]],
        lr: float = 0.012,
        gamma: float = 0.94,
    ) -> float:
        """
        Clipped-Surrogate PPO Actor-Critic update with GAE advantage estimation and Critic value head.
        Each item in steps_data is (features_matrix (M, 8), chosen_action_idx, step_reward).
        """
        if not steps_data:
            return 0.0

        T = len(steps_data)
        rewards = np.array([float(r) for (_, _, r) in steps_data], dtype=np.float32)

        # Compute old policy log-probs and critic value estimates V(s_t)
        old_log_probs = np.zeros((T,), dtype=np.float32)
        values = np.zeros((T,), dtype=np.float32)
        for t, (feat, act_idx, _) in enumerate(steps_data):
            if feat is None or len(feat) == 0 or act_idx < 0 or act_idx >= len(feat):
                continue
            logits, _, _, h2 = self._forward_with_cache(feat)
            scaled = logits - float(np.max(logits))
            ex = np.exp(np.clip(scaled, -12.0, 0.0))
            probs = ex / max(1e-8, float(np.sum(ex)))
            old_log_probs[t] = float(math.log(max(1e-8, float(probs[act_idx]))))
            values[t] = float(np.mean(h2 @ self.v_w + self.v_b))

        # Generalized Advantage Estimation (GAE, lambda=0.92)
        gae_lambda = 0.92
        advs = np.zeros((T,), dtype=np.float32)
        gae = 0.0
        for t in range(T - 1, -1, -1):
            next_v = values[t + 1] if t + 1 < T else 0.0
            delta = rewards[t] + gamma * next_v - values[t]
            gae = delta + gamma * gae_lambda * gae
            advs[t] = gae
        returns = advs + values
        advs = (advs - float(np.mean(advs))) / (float(np.std(advs)) + 1e-6)

        eps = float(self.ppo_clip_eps)
        for _epoch in range(int(self.ppo_epochs)):
            gw1 = np.zeros_like(self.w1)
            gb1 = np.zeros_like(self.b1)
            gw2 = np.zeros_like(self.w2)
            gb2 = np.zeros_like(self.b2)
            gw3 = np.zeros_like(self.w3)
            gb3 = np.zeros_like(self.b3)
            gw_skip = np.zeros_like(self.w_skip)
            gv_w = np.zeros_like(self.v_w)
            gv_b = np.zeros_like(self.v_b)

            valid = 0
            for t, (feat, act_idx, _) in enumerate(steps_data):
                if feat is None or len(feat) == 0 or act_idx < 0 or act_idx >= len(feat):
                    continue
                logits, x, h1, h2 = self._forward_with_cache(feat)
                scaled = logits - float(np.max(logits))
                ex = np.exp(np.clip(scaled, -12.0, 0.0))
                probs = ex / max(1e-8, float(np.sum(ex)))
                cur_lp = float(math.log(max(1e-8, float(probs[act_idx]))))
                ratio = float(math.exp(max(-4.0, min(4.0, cur_lp - float(old_log_probs[t])))))
                adv = float(advs[t])

                # Clipped PPO surrogate gradient gate
                if (adv >= 0.0 and ratio > 1.0 + eps) or (adv < 0.0 and ratio < 1.0 - eps):
                    eff_adv = 0.0
                else:
                    eff_adv = ratio * adv

                # Policy gradient w.r.t. logits + small entropy bonus
                d_logits = -probs * eff_adv
                d_logits[act_idx] += eff_adv
                ent_bonus = 0.012 * (-probs * (np.log(np.maximum(1e-8, probs)) + 1.0))
                d_logits = (d_logits + ent_bonus).astype(np.float32)

                # Backprop actor
                gw_skip += (d_logits[:, None] * x).sum(axis=0)
                gw3 += h2.T @ d_logits[:, None]
                gb3 += np.sum(d_logits)
                dh2 = (d_logits[:, None] @ self.w3.T) * (1.0 - h2 * h2)
                gw2 += h1.T @ dh2
                gb2 += np.sum(dh2, axis=0)
                dh1 = (dh2 @ self.w2.T) * (1.0 - h1 * h1)
                gw1 += x.T @ dh1
                gb1 += np.sum(dh1, axis=0)

                # Critic value head MSE update
                v_pred = float(np.mean(h2 @ self.v_w + self.v_b))
                v_err = float(returns[t]) - v_pred
                h2_mean = np.mean(h2, axis=0, keepdims=True)
                gv_w += (h2_mean.T * v_err).astype(np.float32)
                gv_b += v_err
                valid += 1

            if valid == 0:
                break
            inv_n = float(lr) / float(valid)
            self.w1 += np.clip(gw1 * inv_n, -0.08, 0.08)
            self.b1 += np.clip(gb1 * inv_n, -0.08, 0.08)
            self.w2 += np.clip(gw2 * inv_n, -0.08, 0.08)
            self.b2 += np.clip(gb2 * inv_n, -0.08, 0.08)
            self.w3 += np.clip(gw3 * inv_n, -0.08, 0.08)
            self.b3 += np.clip(gb3 * inv_n, -0.08, 0.08)
            self.w_skip = np.clip(self.w_skip + np.clip(gw_skip * inv_n * 0.5, -0.06, 0.06), 0.15, 3.2)
            self.v_w += np.clip(gv_w * inv_n * 0.6, -0.08, 0.08)
            self.v_b += np.clip(gv_b * inv_n * 0.6, -0.08, 0.08)

        mean_ret = float(np.mean(returns))
        self.last_mean_reward = round(mean_ret, 3)
        self.reward_history.append(self.last_mean_reward)
        self.reward_history = self.reward_history[-40:]
        return mean_ret

    def save(self, path: Optional[str] = None) -> str:
        out = path or self.weights_path
        parent = os.path.dirname(out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.savez_compressed(
            out,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            w3=self.w3,
            b3=self.b3,
            v_w=self.v_w,
            v_b=self.v_b,
            w_skip=self.w_skip,
            trained_episodes=np.array([self.trained_episodes], dtype=np.int32),
            best_coverage_pct=np.array([self.best_coverage_pct], dtype=np.float32),
            last_mean_reward=np.array([self.last_mean_reward], dtype=np.float32),
            reward_history=np.asarray(self.reward_history[-40:], dtype=np.float32),
        )
        return out

    def load(self, path: Optional[str] = None) -> bool:
        src = path or self.weights_path
        if not os.path.exists(src):
            return False
        try:
            data = np.load(src)
            self.w1 = data["w1"].astype(np.float32)
            self.b1 = data["b1"].astype(np.float32)
            self.w2 = data["w2"].astype(np.float32)
            self.b2 = data["b2"].astype(np.float32)
            self.w3 = data["w3"].astype(np.float32)
            self.b3 = data["b3"].astype(np.float32)
            if "v_w" in data and "v_b" in data:
                self.v_w = data["v_w"].astype(np.float32)
                self.v_b = data["v_b"].astype(np.float32)
            self.w_skip = data["w_skip"].astype(np.float32)
            if "trained_episodes" in data:
                self.trained_episodes = int(data["trained_episodes"][0])
            if "best_coverage_pct" in data:
                self.best_coverage_pct = float(data["best_coverage_pct"][0])
            if "last_mean_reward" in data:
                self.last_mean_reward = float(data["last_mean_reward"][0])
            if "reward_history" in data:
                self.reward_history = [round(float(v), 2) for v in data["reward_history"].tolist()]
            return True
        except Exception:
            return False

    def metadata(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "architecture": f"MLP({self.INPUT_DIM}->{self.H1_DIM}->{self.H2_DIM}->1)+Skip",
            "trained_episodes": int(self.trained_episodes),
            "best_coverage_pct": round(float(self.best_coverage_pct), 2),
            "last_mean_reward": round(float(self.last_mean_reward), 2),
            "reward_history": list(self.reward_history[-24:]),
            "weights_saved": os.path.exists(self.weights_path),
            "weights_path": self.weights_path,
        }


def build_frontier_features(
    candidates_xy: np.ndarray,
    info_gains: np.ndarray,
    voronoi_w: np.ndarray,
    robot_pos: np.ndarray,
    robot_yaw: float,
    reserved_targets: List[np.ndarray],
    min_sep: float,
    arena_half: float,
    role_range_factor: float = 1.0,
    late_stage: bool = False,
) -> np.ndarray:
    """Construct (M, 8) normalized state-action feature matrix for candidate frontiers."""
    m = len(candidates_xy)
    if m == 0:
        return np.zeros((0, RLFrontierPolicy.INPUT_DIM), dtype=np.float32)

    diffs = candidates_xy - robot_pos[None, :]
    dists = np.linalg.norm(diffs, axis=1).astype(np.float32)
    inv_dist = 1.0 / (0.35 + dists)
    norm_gain = np.clip(info_gains / 4.0, 0.0, 3.0).astype(np.float32)
    norm_vor = np.clip(voronoi_w / 2.75, 0.0, 1.2).astype(np.float32)

    if reserved_targets:
        res_arr = np.asarray(reserved_targets, dtype=np.float32).reshape(-1, 2)
        d_mat = np.linalg.norm(candidates_xy[:, None, :] - res_arr[None, :, :], axis=2)
        min_d_res = np.min(d_mat, axis=1)
        sep_factor = np.clip(min_d_res / max(0.5, float(min_sep)), 0.0, 1.5).astype(np.float32)
    else:
        sep_factor = np.ones((m,), dtype=np.float32)

    angles = np.arctan2(diffs[:, 1], diffs[:, 0])
    heading_align = (0.5 * (1.0 + np.cos(angles - float(robot_yaw)))).astype(np.float32)

    border_clear = np.minimum(
        np.maximum(0.0, float(arena_half) - np.abs(candidates_xy[:, 0])),
        np.maximum(0.0, float(arena_half) - np.abs(candidates_xy[:, 1])),
    )
    norm_clear = np.clip(border_clear / max(1.0, float(arena_half) * 0.5), 0.0, 1.2).astype(np.float32)

    role_col = np.full((m,), float(role_range_factor), dtype=np.float32)
    late_col = np.full((m,), 1.0 if late_stage else 0.0, dtype=np.float32)

    return np.stack(
        [inv_dist, norm_gain, norm_vor, sep_factor, heading_align, norm_clear, role_col, late_col],
        axis=1,
    ).astype(np.float32)
