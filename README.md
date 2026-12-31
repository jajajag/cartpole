# CartPole DQN Adversarial Attack

An experimental repository for evaluating **strategically timed adversarial attacks** against Deep Q-Network (DQN) agents on `CartPole-v0`, inspired by *Tactics of Adversarial Attack on Deep Reinforcement Learning Agents*.

- **DQN Base Implementation:** Forked from [`gsurma/cartpole`](https://github.com/gsurma/cartpole)
- **Environment:** [`CartPole-v0` (OpenAI Gym)](https://gym.openai.com/envs/CartPole-v0/)

## Overview

The codebase trains DQN agents with experience replay and evaluates adversarial robustness across three axes:

- **Cross-model transferability (`test_models.py`):** Evaluates attack performance across model capacities and reward polarity (`--vul_model`, `--model`, `--neg_reward`).
- **Attack timing (`test_frame.py`):** Tests strategically timed attacks across frame budgets (`--num_frames`).
- **Action selection (`test_action.py`):** Compares targeted Q-value-based perturbations against random actions (`--random_action`).

## Usage

1. Train and save DQN models under `MODEL_DIR`. Adjust `MODEL_DIR`, `NEG_REWARD`, and `LARGE_DNN` in `create_models.py` as needed:

```bash
python3 create_models.py
```

2. Run evaluation scripts with CLI arguments:

```bash
python3 test_models.py --vul_model dqn_l --model dqn_s --neg_reward False --num_frames 8
python3 test_frame.py --num_frames 16
python3 test_action.py --random_action True --num_frames 32
```

Outputs are saved under `results/`.

## Implementation Details

### Strategically Timed Attack

- **When to attack:** Select the frame with the lowest $c$-function value; the fake agent advances to the next state under its own policy.
- **How to attack:** Pick the lowest $Q$-value action for a positive-reward model, or the highest $Q$-value action for a negative-reward model.

### Environment: CartPole-v0

> A pole is attached by an un-actuated joint to a cart, which moves along a frictionless track. The system is controlled by applying a force of +1 or -1 to the cart. The pendulum starts upright, and the goal is to prevent it from falling over. A reward of +1 is provided for every timestep that the pole remains upright. The episode ends when the pole is more than 15 degrees from vertical, or the cart moves more than 2.4 units from the center. ([source](https://gym.openai.com/envs/CartPole-v0/))

### DQN & Network Architectures

Standard DQN with Experience Replay (`MSE` loss, `Adam` optimizer):

| Hyperparameter | Value |
| :--- | :--- |
| `GAMMA` | `0.95` |
| `LEARNING_RATE` | `0.001` |
| `MEMORY_SIZE` | `1000000` |
| `BATCH_SIZE` | `20` |
| `EXPLORATION_MAX` | `1.0` |
| `EXPLORATION_MIN` | `0.01` |
| `EXPLORATION_DECAY` | `0.995` |

- **Large DNN:** `Dense(4 -> 24, relu)` → `Dense(24 -> 24, relu)` → `Dense(24 -> 2, linear)`
- **Small DNN:** `Dense(4 -> 24, relu)` → `Dense(24 -> 2, linear)`

## Results

| Metric | Preview |
| :--- | :--- |
| Model transfer (`result_models`) | ![result_models](results/result_models.png) |
| Attack timing (`result_frame`) | ![result_frame](results/result_frame.png) |
| Action selection (`result_action`) | ![result_action](results/result_action.png) |
| Inverse / polarity (`result_inverse`) | ![result_inverse](results/result_inverse.png) |

## Acknowledgments

- DQN training baseline forked from [`gsurma/cartpole`](https://github.com/gsurma/cartpole).
