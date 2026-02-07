"""
Configuration file for Nash-MADDPG training
Centralized parameter management for reproducibility

This file contains all hyperparameters and settings referenced in the paper.
Modify values here rather than in individual files for consistent experiments.
"""

# =============================================================================
# ENVIRONMENT PARAMETERS (Section 7.1, Table 3)
# =============================================================================

# FMS Configuration
N_MACHINES = 4                    # Number of production machines
N_ROBOTS = 2                      # Number of mobile robots (gantries)
N_PRODUCT_TYPES = 2              # Number of product types (2 for baseline, 3 for full)
N_BUFFERS = 3                     # Number of intermediate buffers

# Production Routing (Flexible sequences)
# Product 1: M1 -> skip M2 -> M3 -> M4
# Product 2: M1 -> M2 -> skip M3 -> M4
OPERATION_SEQUENCES = [
    [1, 0, 1, 1],  # Product 1
    [1, 1, 0, 1],  # Product 2
]

# Buffer Capacities
BUFFER_CAPACITY = [15, 15, 15]    # Units per buffer

# Processing Times (minutes per operation)
PROCESS_TIME = [4, 5, 4, 5]       # Time for each machine operation

# Load/Unload Times (minutes)
LOAD_TIME = [2, 2, 2, 2]          # Robot loading time per machine
UNLOAD_TIME = [2, 2, 2, 2]        # Robot unloading time per machine

# Machine Reliability
MTBF = [100, 120, 125, 150]       # Mean Time Between Failures (minutes)
MTTR = [20, 30, 25, 25]           # Mean Time To Repair (minutes)

# Market Demand (units per week)
MARKET_DEMAND = [50, 70]          # Target production for each product type

# Cost Rates (Equations 9-11)
OMEGA_D = [1.0, 1.0]              # ζ_d: Delay cost rate (underproduction penalty)
OMEGA_S = [0.5, 0.5]              # ζ_s: Surfeit cost rate (overproduction penalty)


# =============================================================================
# TRAINING PARAMETERS (Section 7.1)
# =============================================================================

# Episode Configuration
N_EPISODES = 20                   # Number of training episodes (paper: 100 for full training)
EPISODE_LENGTH = 3000             # Time steps per episode (1 week: 5 days × 10 hrs × 60 min)
TIME_STEP_DURATION = 1            # Minutes per time step

# MADDPG Hyperparameters
ACTOR_LEARNING_RATE = 0.0005      # εa: Actor network learning rate
CRITIC_LEARNING_RATE = 0.001      # εc: Critic network learning rate
GAMMA = 0.95                      # Discount factor
TAU = 0.01                        # Soft update parameter for target networks

# Nash DQN Hyperparameters
NASH_LEARNING_RATE = 0.1          # ε: DQN learning rate for Nash strategies

# Exploration
EPSILON = 0.2                     # Constant exploration rate (paper specifies 0.2)

# Network Architecture (Section 7.1)
HIDDEN_DIM = 64                   # Hidden layer size (2 layers × 64 units)
N_HIDDEN_LAYERS = 2               # Number of hidden layers

# Training Configuration
BATCH_SIZE = 64                   # Minibatch size for updates
UPDATE_FREQUENCY = 50             # Update networks every N steps
WARMUP_STEPS = 1000              # Minimum replay buffer size before training
REPLAY_BUFFER_SIZE = 100000      # Maximum replay buffer capacity


# =============================================================================
# NASH GAME PARAMETERS (Section 6.2, Equation 13)
# =============================================================================

# Collaboration Cost Constants (Definition 1)
# Q_i ∈ (0, 1): Disagreement cost weight
# k_i = 1 - Q_i: State change cost weight
# 
# Lower Q_i → More independent exploration
# Higher Q_i → Stronger cooperation pressure
# Standard range: 0.3-0.4 for balanced exploration-cooperation

Q_VALUES = [0.4, 0.4]             # Disagreement cost weights per robot
# k_values automatically calculated as: k_i = 1 - Q_i = [0.6, 0.6]


# =============================================================================
# VISUALIZATION PARAMETERS
# =============================================================================

RENDER_TRAINING = False           # Enable real-time visualization during training
RENDER_FREQUENCY = 1              # Render every N episodes
VISUALIZATION_WIDTH = 1200        # Pygame window width
VISUALIZATION_HEIGHT = 800        # Pygame window height


# =============================================================================
# OUTPUT PARAMETERS
# =============================================================================

MODEL_SAVE_PATH = "nash_maddpg_model.pth"         # Trained model checkpoint
RESULTS_PLOT_PATH = "training_results.png"        # Training results plot
CHECKPOINT_DIR = "tmp/nash_maddpg/"               # Directory for checkpoints
SAVE_FREQUENCY = 10                                # Save model every N episodes


# =============================================================================
# COMPUTATIONAL PARAMETERS
# =============================================================================

DEVICE = "cuda"                   # 'cuda' for GPU, 'cpu' for CPU
RANDOM_SEED = None                # Set to integer for reproducibility (None for random)


# =============================================================================
# REWARD NORMALIZATION (Implementation Detail)
# =============================================================================

# Raw rewards are ~-270/step, normalize to ~-2.7/step for stable learning
# This keeps critic loss in reasonable range (<10 instead of 60k+)
REWARD_SCALE = 100.0              # Divide raw reward by this value


# =============================================================================
# ADVANCED PARAMETERS (Fine-tuning)
# =============================================================================

# Gradient Clipping (optional, not in paper)
GRADIENT_CLIP_VALUE = None        # Set to float to enable (e.g., 10.0)

# Learning Rate Scheduling (optional, not in paper)
USE_LR_SCHEDULER = False          # Enable learning rate decay
LR_DECAY_RATE = 0.99              # Multiply LR by this each episode
LR_DECAY_FREQUENCY = 10           # Decay every N episodes

# Target Network Update
USE_HARD_UPDATE = False           # True: periodic copy, False: soft update (τ)
HARD_UPDATE_FREQUENCY = 100       # If hard update, copy every N steps


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_k_values():
    """Calculate k_i = 1 - Q_i for each robot"""
    return [1.0 - q for q in Q_VALUES]


def validate_config():
    """Validate configuration consistency"""
    assert len(Q_VALUES) == N_ROBOTS, "Q_VALUES length must match N_ROBOTS"
    assert all(0 < q < 1 for q in Q_VALUES), "Q_VALUES must be in (0, 1)"
    assert len(MARKET_DEMAND) == N_PRODUCT_TYPES, "MARKET_DEMAND length must match N_PRODUCT_TYPES"
    assert len(OPERATION_SEQUENCES) == N_PRODUCT_TYPES, "OPERATION_SEQUENCES must match N_PRODUCT_TYPES"
    assert all(len(seq) == N_MACHINES for seq in OPERATION_SEQUENCES), "Each sequence must have N_MACHINES elements"
    assert GAMMA > 0 and GAMMA <= 1, "GAMMA must be in (0, 1]"
    assert TAU > 0 and TAU <= 1, "TAU must be in (0, 1]"
    print("✓ Configuration validated successfully")


def print_config_summary():
    """Print configuration summary for logging"""
    print("\n" + "=" * 70)
    print("NASH-MADDPG CONFIGURATION SUMMARY")
    print("=" * 70)
    print(f"\nEnvironment:")
    print(f"  Machines: {N_MACHINES}, Robots: {N_ROBOTS}, Products: {N_PRODUCT_TYPES}")
    print(f"  Market Demand: {MARKET_DEMAND}")
    print(f"\nTraining:")
    print(f"  Episodes: {N_EPISODES} × {EPISODE_LENGTH} steps")
    print(f"  Actor LR: {ACTOR_LEARNING_RATE}, Critic LR: {CRITIC_LEARNING_RATE}")
    print(f"  Nash DQN LR: {NASH_LEARNING_RATE}")
    print(f"  Epsilon: {EPSILON}, Gamma: {GAMMA}, Tau: {TAU}")
    print(f"\nNash Game:")
    print(f"  Q (disagreement): {Q_VALUES}")
    print(f"  k (state change): {get_k_values()}")
    print(f"\nOutput:")
    print(f"  Model: {MODEL_SAVE_PATH}")
    print(f"  Results: {RESULTS_PLOT_PATH}")
    print(f"  Device: {DEVICE}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    # Validate and print configuration when run directly
    validate_config()
    print_config_summary()
