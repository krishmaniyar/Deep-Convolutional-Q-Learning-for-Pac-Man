# Deep Convolutional Q-Learning for Pac-Man

A reinforcement learning project that implements Deep Convolutional Q-Network (DCQN) to train an AI agent to play Ms. Pac-Man using PyTorch and Gymnasium.

## Overview

This project demonstrates the application of Deep Q-Learning with Convolutional Neural Networks to solve the classic Atari game Ms. Pac-Man. The agent learns to play the game through trial and error using a combination of experience replay and target networks.

## Features

- **Deep Convolutional Q-Network (DCQN)**: Custom CNN architecture optimized for Atari game frames
- **Experience Replay**: Uses a replay buffer to store and sample past experiences for stable learning
- **Target Network**: Implements a separate target network to stabilize Q-value updates
- **Epsilon-Greedy Exploration**: Balances exploration and exploitation during training
- **Frame Preprocessing**: Resizes and preprocesses game frames for efficient neural network processing

## Architecture

The neural network consists of:
- **4 Convolutional Layers** with Batch Normalization:
  - Conv1: 3 → 32 channels (kernel: 8x8, stride: 4)
  - Conv2: 32 → 64 channels (kernel: 4x4, stride: 2)
  - Conv3: 64 → 64 channels (kernel: 3x3, stride: 1)
  - Conv4: 64 → 128 channels (kernel: 3x3, stride: 1)
- **3 Fully Connected Layers**:
  - FC1: 12800 → 512
  - FC2: 512 → 256
  - FC3: 256 → action_size

## Requirements

### Python Packages
- `gymnasium` (with Atari support)
- `torch` (PyTorch)
- `numpy`
- `PIL` (Pillow)
- `torchvision`
- `ale-py`
- `imageio`

### System Requirements
- Python 3.7+
- CUDA-capable GPU (optional, for faster training)
- `swig` (for Box2D environments)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/krishmaniyar/Deep-Convolutional-Q-Learning-for-Pac-Man.git
cd Deep-Convolutional-Q-Learning-for-Pac-Man
```

2. Install the required packages:
```bash
pip install gymnasium
pip install "gymnasium[atari, accept-rom-license]"
pip install ale-py
pip install torch torchvision
pip install imageio
```

3. For Box2D environments (if needed):
```bash
apt-get install -y swig
pip install gymnasium[box2d]
```

## Usage

Open and run the Jupyter notebook `Deep_Convolutional_Q_Learning_for_Pac_Man.ipynb`:

```bash
jupyter notebook Deep_Convolutional_Q_Learning_for_Pac_Man.ipynb
```

The notebook is organized into three main parts:
1. **Part 0**: Installing packages and importing libraries
2. **Part 1**: Building the AI (Neural Network architecture)
3. **Part 2**: Training the AI agent
4. **Part 3**: Visualizing the results

## Training Parameters

- **Learning Rate**: 5e-4
- **Minibatch Size**: 64
- **Discount Factor (γ)**: 0.99
- **Replay Buffer Size**: 10,000
- **Epsilon Decay**: 0.995 (from 1.0 to 0.01)
- **Maximum Episodes**: 2000
- **Maximum Timesteps per Episode**: 10,000

## Results

The agent successfully learns to play Ms. Pac-Man and achieves an average score of 500+ over 100 consecutive episodes. The environment is typically solved within 200-300 episodes of training.

## Project Structure

```
Deep-Convolutional-Q-Learning-for-Pac-Man/
├── Deep_Convolutional_Q_Learning_for_Pac_Man.ipynb  # Main training notebook
├── README.md                                          # This file
└── LICENSE                                            # License file
```

## Author

**Krish Maniyar**
- GitHub: [@krishmaniyar](https://github.com/krishmaniyar)

## License

This project is licensed under the terms specified in the LICENSE file.

## Acknowledgments

- OpenAI Gym / Gymnasium for providing the Atari environments
- PyTorch team for the deep learning framework
- The reinforcement learning community for research and insights on DQN

## References

- Mnih, V., et al. (2015). "Human-level control through deep reinforcement learning." Nature, 518(7540), 529-533.
- Van Hasselt, H., Guez, A., & Silver, D. (2016). "Deep Reinforcement Learning with Double Q-learning." AAAI.
