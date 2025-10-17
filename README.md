# Lux AI S3 – Reinforcement Learning Agents (Default + DQN)

This project runs and (optionally) trains two Lux AI S3 agents head‑to‑head. It includes:
- a simple baseline "DefaultAgent" (rule-based)
- a DQN agent (PyTorch) that learns online step by step

Games are recorded and can be viewed in the Lux S3 web viewer.


## Table of contents
- [Project structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation (Windows/cmd.exe)](#installation-windowscmdexe)
- [Quick start](#quick-start)
- [Training vs. Evaluation](#training-vs-evaluation)
- [View replays](#view-replays)
- [Implement your own agents](#implement-your-own-agents)


## Project structure
Excerpt (simplified):

```
main.py
agents/
  default/
    default.py              # Rule-based example agent
  hochstein/
    DQN/
      DQN.py               # DQN agent (PyTorch)
      feat_generator.py    # Feature extraction from observations
      dqn_v1.pth           # Example checkpoint (optional to load)
lux/
  kit.py, utils.py         # Helpers/wrappers for the Lux env
```

The central entry point is `main.py`. It instantiates two agents, creates the environment, and runs multiple games in a row.


## Prerequisites
- Python 3.10+ (tested with 3.12)
- Windows (development happened on Windows; other OS should work similarly)
- Optional: NVIDIA GPU + CUDA for faster PyTorch training

Core Python packages:
- numpy
- torch (PyTorch)
- luxai-s3 (Gym wrapper and tools for Lux AI S3)

Note: The import in `main.py` is `from luxai_s3.wrappers import ...`. On PyPI the package is published as `luxai-s3`.


## Installation (Windows/cmd.exe)
1) Create a virtual environment (optional, recommended):

```
python -m venv .venv
.venv\Scripts\activate
```

2) Install dependencies:

```
pip install --upgrade pip
pip install numpy
pip install luxai-s3
pip install torch
```

- For GPU-enabled PyTorch, see the official installation guide: https://pytorch.org/get-started/locally/
- If `luxai-s3` isn’t found, try `pip install luxai_s3` as an alternative.

3) Optional: quick check that imports work:

```
python -c "import numpy, torch; import luxai_s3; print('OK')"
```


## Quick start
`main.py` is set up so a DefaultAgent plays against the DQN agent. You can run it directly:

```
python main.py
```

Key spots in `main.py`:
- Agent creation:
  - `agent_0 = agents.default.default.DefaultAgent("player_0")`
  - `agent_1 = agents.hochstein.DQN.DQN.DQNAgent("player_1", save_path='agents/hochstein/DQN/dqn_v1.pth')`
- Execution/training:
  - `run_agents(agent_0, agent_1, replay_save_dir=..., train=True, games_to_play=10000)`

Be sure to set `replay_save_dir` to a valid path on your system. The folder is created if it doesn’t exist. By default, trained agents may be saved periodically during training (if the agent implements `save_agent()`).


## Training vs. Evaluation
- Toggle training via the `train` flag in `run_agents(...)`. When `train=True`, `update()` is called on agents if available.
- When `train=False`, `set_to_eval_mode()` is called on agents if available (e.g., set `epsilon=0.0`).
- DQN model load/save:
  - Load: `agents.hochstein.DQN.DQN.DQNAgent(..., load_path='agents/hochstein/DQN/dqn_v1.pth')`
  - Save: the DQN saves its `state_dict` via `save_agent()` to `save_path`.

Example (pure evaluation without training):

```
# in main.py
agent_1 = agents.hochstein.DQN.DQN.DQNAgent(
    "player_1",
    load_path='agents/hochstein/DQN/dqn_v1.pth',
    save_path='agents/hochstein/DQN/dqn_v1.pth'
)
run_agents(agent_0, agent_1, replay_save_dir="C:/path/to/replays", train=False, games_to_play=20)
```


## View replays
- Replays are saved as `.json` files in the specified `replay_save_dir`. `main.py` stamps the player names into the replay metadata so the viewer shows them.
- Viewer: https://s3vis.lux-ai.org/
  - Upload the JSON file and play it back.


## Implement your own agents
An agent should provide at least:
- `set_env_cfg(env_cfg)`: called once per episode; contains observable environment parameters (map size, max steps, …).
- `act(step: int, obs) -> np.ndarray`: returns an array of shape `(max_units, 3)` with per-unit actions. In these agents, slot 0 is the move direction `0..4`, slots 1 and 2 are set to `0`.
- Optional (for training): `update(step, obs, reward, action, terminated, next_obs)` is called after each env step.
- Optional (persistence): `save_agent()` and `set_to_eval_mode()`.

References:
- See `agents/default/default.py` for a simple rule-based implementation.
- See `agents/hochstein/DQN/DQN.py` + `feat_generator.py` for a learning policy including feature generation.

