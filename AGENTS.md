## Cursor Cloud specific instructions

### Codebase overview

This is a personal Python learning repository containing:
- **Python exercises** (`ex1.py`–`ex42.py`): standalone scripts from "Learn Python the Hard Way 3" (笨办法学Python3)
- **Reinforcement learning scripts**: `A2C.py` (Advantage Actor-Critic), `sarsa_maze.py` (SARSA maze solver), `pytorch_DQN.py` (Deep Q-Network)
- **Jupyter notebooks**: `DQN_CarPole_Pytorch.ipynb`, `Untitled-1.ipynb`
- **CycleGAN snippet**: `cycle_gan_model.py` (not runnable standalone — missing relative imports)

There is no formal project structure, no `requirements.txt`, no test framework, no linting config, and no build system.

### Running scripts

All `.py` files are standalone. Run with `python3 <filename>.py`. Some exercise scripts (e.g. `ex14.py`) require command-line arguments or interactive input.

### Dependencies

- `numpy` (must be <2.0 for gym compatibility — use `numpy==1.26.4`)
- `matplotlib`
- `torch` (CPU-only is sufficient — install via `--index-url https://download.pytorch.org/whl/cpu`)
- `gym==0.25.2` (older API required by the RL scripts; `CartPole-v0` environment)

### Known gotchas

- **NumPy version**: `gym==0.25.2` uses `np.bool8` which was deprecated in NumPy 1.24 and removed in NumPy 2.0. You must use `numpy<2` (e.g. `1.26.4`).
- **`pytorch_DQN.py`**: Imports `JSAnimation.IPython_display` and `IPython.display`, designed for Jupyter only. Will not run as a standalone script.
- **`cycle_gan_model.py`**: Imports `.base_model` and `util.image_pool` which are not present in this repo. Not runnable.
- **`CartPole-v0`**: Deprecated in newer gym versions; `gym==0.25.2` still supports it.
- **No linting or tests**: This repo has no configured linter or test framework. You can run `python3 -m py_compile <file>.py` to syntax-check individual files.
