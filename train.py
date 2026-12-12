import argparse
import csv
import json
import random
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from fight_env import ACTION, FightGridEnv


class QNetwork(nn.Module):
    def __init__(self, n_actions, frame_stack=1, move_to_reload=False, tactical=False):
        super().__init__()
        self.frame_stack = frame_stack
        self.move_to_reload = move_to_reload
        self.tactical = tactical
        self.network = nn.Sequential(
            nn.Conv2d(3 * frame_stack, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3), nn.ReLU(), nn.Flatten(),
            nn.Linear(64 * 8 * 8, 512), nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, observation):
        return self.network(observation.float() / 255.0)


def device():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    return torch.device("cuda")


def make_env(*, enemy_shoots=True, move_to_reload=False, tactical=False):
    env = FightGridEnv(render_mode="rgb_array", enemy_shoots=enemy_shoots, move_to_reload=move_to_reload, tactical=tactical)
    cell_size = 48
    scale = cell_size / env.cell_size
    for name, texture in vars(env).copy().items():
        if isinstance(texture, Image.Image):
            size = tuple(max(1, round(side * scale)) for side in texture.size)
            setattr(env, name, texture.resize(size, Image.Resampling.LANCZOS))
    env.cell_size = cell_size
    return env


def read_frame(env):
    image = Image.fromarray(env.render()).resize((96, 96), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8).transpose(2, 0, 1).copy()


def stack_frame(env, frame_stack, previous=None):
    frame = read_frame(env)
    if frame_stack == 1:
        return frame
    if previous is None:
        return np.concatenate([frame] * frame_stack)
    return np.concatenate((previous[3:], frame))


OPPOSITE = {
    ACTION.LEFT: ACTION.RIGHT,
    ACTION.RIGHT: ACTION.LEFT,
    ACTION.TOP: ACTION.DOWN,
    ACTION.DOWN: ACTION.TOP,
}


def shot_is_ready(states):
    return states[..., -2, 2, 2] > states[..., -3, 2, 2]


def mask_unavailable_shot(values, states, move_to_reload):
    if move_to_reload:
        values = values.clone()
        values[..., ACTION.SHOT] = values[..., ACTION.SHOT].masked_fill(~shot_is_ready(states), -torch.inf)
    return values


def visible_actions(states):
    columns = (14, 26, 38, 50, 62)
    return states[..., -2, 2, columns] > states[..., -3, 2, columns]


def action_values(model, states):
    values = model(states)
    if model.tactical:
        available = visible_actions(states)
        return values.masked_fill(~available, -torch.inf)
    return mask_unavailable_shot(values, states, model.move_to_reload)


@torch.no_grad()
def next_values(algorithm, online, target, states):
    values = action_values(target, states)
    if algorithm == "double_dqn":
        # Если double_dqn - то выбираем действие по online_network, а оцениваем его по target_network
        online_values = action_values(online, states)
        actions = online_values.argmax(dim=1, keepdim=True)
        return values.gather(1, actions).squeeze(1)
    # если обычный dqn, то выбрали действие и оценили его по target network, так и возвращаем
    return values.max(dim=1).values


def greedy_action(model, frame, recent_actions=()):
    model_device = next(model.parameters()).device
    state = torch.as_tensor(frame[None], device=model_device)
    values = action_values(model, state)[0]
    if len(recent_actions) >= 2:
        previous, last = recent_actions[-2], recent_actions[-1]
        if OPPOSITE.get(last) == previous:
            values = values.clone()
            values[previous] = -torch.inf
            if not torch.isfinite(values).any():
                return previous
    return values.argmax().item()


def remember_action(history, action, only_movement):
    if not only_movement or action in OPPOSITE:
        history.append(action)


class EpisodeExploration:
    def __init__(self, env):
        start = env.main_tank_x, env.main_tank_y
        self.visited = {start}
        self.positions = deque([start], maxlen=2)

    def update(self, env, bonus, reversal_penalty):
        position = env.main_tank_x, env.main_tank_y
        if position == self.positions[-1]:
            return 0.0
        adjustment = bonus if position not in self.visited else 0.0
        if len(self.positions) == 2 and position == self.positions[0]:
            adjustment -= reversal_penalty
        self.positions.append(position)
        self.visited.add(position)
        return adjustment


@torch.inference_mode()
def evaluate(model, seeds, env=None, *, guard=False, guard_across_shots=False):
    owns_env = env is None
    if owns_env:
        env = make_env(move_to_reload=model.move_to_reload, tactical=model.tactical)
    scores = []
    wins = []
    for seed in seeds:
        env.reset(seed=seed)
        score = 0.0
        obs = stack_frame(env, model.frame_stack)
        recent_actions = deque(maxlen=2)
        while True:
            action = greedy_action(model, obs, recent_actions)
            if guard:
                remember_action(recent_actions, action, guard_across_shots)
            _, reward, terminated, truncated, info = env.step(action)
            score += reward
            if terminated or truncated:
                scores.append(score)
                wins.append(info.get("outcome") == "win")
                break
            obs = stack_frame(env, model.frame_stack, obs)
    if owns_env:
        env.close()
    return float(np.mean(scores)), float(np.mean(wins))


class NStepReplay:
    def __init__(self, n_step, gamma):
        self.n_step = n_step
        self.gamma = gamma
        self.pending = deque()

    def _pop(self):
        state, _, action, _, _ = self.pending[0]
        reward = 0.0
        discount = 1.0
        for _, next_state, _, step_reward, terminated in self.pending:
            reward += discount * step_reward
            discount *= self.gamma
            if terminated:
                discount = 0.0
                break
        self.pending.popleft()
        return state, next_state, action, np.float32(reward), np.float32(discount)

    def append(self, transition, flush=False):
        self.pending.append(transition)
        if flush or transition[-1]:
            while self.pending:
                yield self._pop()
        elif len(self.pending) == self.n_step:
            yield self._pop()


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    cuda = device()
    print(f"{args.algorithm}: {torch.cuda.get_device_name(cuda)}", flush=True)
    move_to_reload = not args.stationary_fire
    env = make_env(enemy_shoots=not args.passive_enemy, move_to_reload=move_to_reload, tactical=args.tactical)
    validation_env = make_env(enemy_shoots=not args.passive_enemy, move_to_reload=move_to_reload, tactical=args.tactical)
    env.action_space.seed(args.seed)
    online = QNetwork(env.action_space.n, args.frame_stack, move_to_reload, args.tactical).to(cuda)
    target = QNetwork(env.action_space.n, args.frame_stack, move_to_reload, args.tactical).to(cuda)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=1e-4)
    replay = deque(maxlen=5000)
    n_step = NStepReplay(args.n_step, gamma=0.99)
    env.reset(seed=args.seed)
    obs = stack_frame(env, args.frame_stack)
    previous_action = None
    exploration = EpisodeExploration(env) if args.exploration_bonus else None
    recent_actions = deque(maxlen=2)
    guard_across_shots = args.guard_across_shots or exploration is not None
    movement_actions = tuple(OPPOSITE)
    episode = episode_steps = 0
    score = 0.0
    best_win_rate = -1.0
    args.output.mkdir(parents=True, exist_ok=False)
    with (
        (args.output / "training.csv").open("w", newline="") as file,
        (args.output / "episodes.csv").open("w", newline="") as episode_file,
    ):
        writer = csv.writer(file)
        writer.writerow(("steps", "validation_mean_reward", "validation_win_rate"))
        episode_writer = csv.writer(episode_file)
        episode_writer.writerow(("episode", "steps", "episode_steps", "episode_reward", "won"))
        for steps in range(1, args.total_steps + 1):
            epsilon = max(0.05, 1 - 0.95 * (steps - 1) / 50000)
            if random.random() < epsilon:
                if args.tactical:
                    action = random.choice(np.flatnonzero(visible_actions(obs)))
                elif move_to_reload and not shot_is_ready(obs):
                    action = random.choice(movement_actions)
                else:
                    action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = greedy_action(online, obs, recent_actions)
            if move_to_reload:
                remember_action(recent_actions, action, guard_across_shots)
            _, reward, terminated, truncated, info = env.step(action)
            next_obs = stack_frame(env, args.frame_stack, obs)
            if exploration is None:
                adjustment = -args.reversal_penalty if OPPOSITE.get(previous_action) == action else 0.0
            else:
                adjustment = exploration.update(env, args.exploration_bonus, args.reversal_penalty)
            replay.extend(n_step.append(
                (obs, next_obs, action, np.float32(reward + adjustment), terminated),
                flush=truncated or steps == args.total_steps,
            ))
            previous_action = action
            score += reward
            episode_steps += 1
            if terminated or truncated:
                episode += 1
                episode_writer.writerow((episode, steps, episode_steps, score, int(info.get("outcome") == "win")))
                episode_file.flush()
                episode_steps = 0
                score = 0.0
                env.reset()
                obs = stack_frame(env, args.frame_stack)
                previous_action = None
                recent_actions.clear()
                if exploration is not None:
                    exploration = EpisodeExploration(env)
            else:
                obs = next_obs
            if steps >= 256 and steps % 4 == 0:
                states, next_states, actions, rewards, discounts = [
                    torch.as_tensor(np.stack(column), device=cuda)
                    for column in zip(*random.sample(replay, 32))
                ]
                td_target = rewards + discounts * next_values(args.algorithm, online, target, next_states)
                chosen = online(states).gather(1, actions.long()[:, None]).squeeze(1)
                loss = F.mse_loss(chosen, td_target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if steps % 1000 == 0:
                target.load_state_dict(online.state_dict())
            if steps % args.eval_every == 0 or steps == args.total_steps:
                scores = evaluate(online, range(100000, 100000 + args.eval_episodes), validation_env, guard=move_to_reload,
                                  guard_across_shots=guard_across_shots)
                mean_reward, win_rate = scores
                writer.writerow((steps, mean_reward, win_rate))
                file.flush()
                if win_rate > best_win_rate:
                    best_win_rate = win_rate
                    torch.save(online.state_dict(), args.output / "best_checkpoint.pt")
                    best = dict(algorithm=args.algorithm, steps=steps, validation_win_rate=win_rate,
                                validation_mean_reward=mean_reward, validation_episodes=args.eval_episodes,
                                frame_stack=args.frame_stack, reversal_penalty=args.reversal_penalty,
                                move_to_reload=move_to_reload, exploration_bonus=args.exploration_bonus,
                                n_step=args.n_step, seed=args.seed, guard_across_shots=guard_across_shots,
                                tactical=args.tactical)
                    (args.output / "best_checkpoint.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
                print(f"{args.algorithm} {steps}: reward={mean_reward:.3f}, wins={win_rate:.0%}", flush=True)
    torch.save(online.state_dict(), args.output / "checkpoint.pt")
    env.close()
    validation_env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("dqn", "double_dqn"), default="dqn")
    parser.add_argument("--tactical", action="store_true")
    parser.add_argument("--stationary-fire", action="store_true")
    parser.add_argument("--passive-enemy", action="store_true")
    parser.add_argument("--n-step", type=int, default=1)
    parser.add_argument("--guard-across-shots", action="store_true")
    parser.add_argument("--frame-stack", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--exploration-bonus", type=float, default=0.0)
    parser.add_argument("--reversal-penalty", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--total-steps", type=int, default=100000)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.total_steps, args.eval_every, args.eval_episodes, args.n_step) < 1 or args.n_step > 225:
        parser.error("step counts and eval episodes must be positive, and n-step must be at most 225")
    if not np.isfinite(args.reversal_penalty) or args.reversal_penalty < 0:
        parser.error("--reversal-penalty must be finite and nonnegative")
    if not np.isfinite(args.exploration_bonus) or args.exploration_bonus < 0:
        parser.error("--exploration-bonus must be finite and nonnegative")
    if args.output is None:
        args.output = Path("runs/comparison") / args.algorithm
    train(args)


if __name__ == "__main__":
    main()
