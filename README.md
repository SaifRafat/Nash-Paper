# Nash-MADDPG for Multi-Product Flexible Manufacturing Systems

Multi-agent deep reinforcement learning approach integrating Nash game theory with MADDPG for collaborative mobile robot control in flexible manufacturing systems.

## 📄 Paper Reference

This implementation is based on the research paper on Nash equilibrium integration with Multi-Agent Deep Deterministic Policy Gradient (MADDPG) for optimizing production in multi-product flexible manufacturing systems with mobile robot coordination.

**Key Contributions:**
- Integration of Nash game theory with MADDPG for cooperative multi-agent learning
- Decentralized Partially Observable Markov Decision Process (Dec-POMDP) framework
- Centralized Training with Decentralized Execution (CTDE) architecture
- DQN-based Nash equilibrium strategy learning

## 🏗️ System Architecture

### Environment: Multi-Product Flexible Manufacturing System (FMS)
- **Machines:** 4 production machines with flexible routing
- **Mobile Robots:** 2 gantry robots for part transportation
- **Products:** 2 product types with different operation sequences
- **Buffers:** 3 intermediate buffers between machines
- **Objective:** Maximize production while meeting market demand

### Production Routing (Flexible)
```
Product 1: M1 → (skip M2) → M3 → M4
Product 2: M1 → M2 → (skip M3) → M4
```

### Agent Architecture

#### 1. **MADDPG Component**
- **Actor Network:** Maps local observations to action probabilities
  - Input: Local observation (machine states, buffer levels, demand)
  - Output: Action distribution over (product, machine) pairs
  - Architecture: 2 hidden layers × 64 units (ReLU activation)
  
- **Critic Network:** Centralized value function
  - Input: Global state + all agent actions
  - Output: Q-value estimate
  - Architecture: 2 hidden layers × 64 units (ReLU activation)

#### 2. **Nash Game Component**
- **DQN Networks:** One per robot for Nash strategy learning
  - Input: Global state
  - Output: Q-values for each action
  - Purpose: Calculate Nash equilibrium strategies for collaboration
  
- **Collaboration Cost Function (Equation 13):**
  ```
  C_i = k_i‖π_i^t - π_i^{t-1}‖² + Σ_{j≠i} Q_i‖π_i^t - π_j^t‖²
  ```
  - First term: State change cost (stability)
  - Second term: Disagreement cost (cooperation)

#### 3. **Action Selection (Algorithm 1)**
```
a_k(t) = [μ_k(t) + π_k^t] / 2
```
- `μ_k(t)`: MADDPG policy output
- `π_k^t`: Nash DQN strategy
- Final action: Weighted combination encouraging both optimality and cooperation

### Reward Function (Equation 7)
```
r_i = -PPL(t) - CT - C_i
```

Where:
- **PPL(t):** Permanent Production Loss (machine 1 starvation/blocking)
- **CT:** Cost of demand dissatisfaction
  - CoD(t): Cost of delay (underproduction penalty)
  - CoS(t): Cost of surfeit (overproduction penalty)
- **C_i:** Collaboration cost (encourages robot coordination)

## 🚀 Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (optional, for faster training)

### Setup

1. **Clone the repository:**
```bash
git clone <repository-url>
cd <repository-name>
```

2. **Create virtual environment (recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## 📊 Usage

### Training

**Basic training with default parameters:**
```bash
python nash_maddpg_train.py
```

**Custom training configuration:**
```python
# Edit config.py to modify:
# - Number of episodes
# - Episode length
# - Learning rates
# - Network architecture
# - Environment parameters
```

### Training Parameters (Paper Section 7.1)
- **Episodes:** 100 (default: 20 for quick testing)
- **Episode Length:** 3000 time steps (represents one production week)
- **Time Step:** 1 minute
- **Discount Factor (γ):** 0.95
- **Actor Learning Rate (εa):** 0.0005
- **Critic Learning Rate (εc):** 0.001
- **Nash DQN Learning Rate (ε):** 0.1
- **Exploration (ε):** 0.2 (constant)
- **Batch Size:** 64
- **Replay Buffer:** 100,000 transitions

### Visualization

Enable real-time visualization during training:
```python
# In nash_maddpg_train.py main():
nash_maddpg.train(
    render=True,
    render_freq=1  # Render every episode
)
```

## 📁 Project Structure

```
.
├── nash_maddpg_train.py     # Main training script
├── maddpg.py                # MADDPG implementation (Actor-Critic)
├── nash_game.py             # Nash game with DQN strategies
├── fms_environment.py       # FMS environment (Dec-POMDP)
├── fms_visualizer.py        # Pygame visualization
├── NASH.py                  # Environment parameters (Table 3)
├── config.py                # Centralized configuration
├── requirements.txt         # Python dependencies
├── README.md               # This file
└── LICENSE                 # MIT License
```

## 🔬 Key Implementation Details

### 1. **Dec-POMDP Framework**
Each robot observes:
- All machine states (shared monitoring)
- Local buffer levels (assigned zone)
- Processing progress (local machines)
- Market demand (global information)
- Other robots' activity indicators

The critic uses the full global state for centralized training, while actors use local observations for decentralized execution.

### 2. **Nash Equilibrium Calculation (Theorem 1, Equation 15)**

For 2 robots:
```
π_1^* = (1-p)π_1^{t-1} + p·π_2^{t-1}
π_2^* = Ω·π_1^{t-1} + (1-Ω)π_2^{t-1}
```

Where `p` and `Ω` are collaboration constants derived from cost weights `k_i` and `Q_i`.

### 3. **Flexible Routing**

The environment supports flexible operation sequences. Products can skip machines based on their routing requirements defined in `p_sequence`.

### 4. **Machine Failures**

Stochastic machine failures modeled with:
- **MTBF:** Mean Time Between Failures
- **MTTR:** Mean Time To Repair
- Geometric distributions for realistic downtime

## 📈 Expected Results

The system learns to:
1. **Coordinate robots** to minimize conflicts and maximize throughput
2. **Balance production** across multiple product types
3. **Meet market demand** while minimizing costs
4. **Handle machine failures** through adaptive policies

### Performance Metrics
- **Demand Satisfaction Rate:** Percentage of demand met for each product
- **Average Reward per Step:** Normalized reward (×100 for raw scale)
- **Production Count:** Units produced per product type
- **Critic/Actor Loss:** Convergence indicators

## 🧪 Experimental Notes

### Configuration Trade-offs

**2-Product vs. 3-Product:**
- Current config: 2 products for baseline convergence
- 3-product version requires longer training (100+ episodes)

**Market Demand:**
- Product 1: 50 units/week
- Product 2: 70 units/week
- Adjust in `config.py` or `NASH.py`

### Hyperparameter Sensitivity

**Critical parameters:**
- `Q_i` (disagreement cost weight): 0.4 (balanced cooperation)
- `k_i` (state change cost weight): 0.6 (1 - Q_i)
- Learning rates: Lower for stability, higher for faster learning
- Epsilon: 0.2 provides good exploration-exploitation balance
