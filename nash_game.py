"""
Nash Game for Mobile Robot Collaboration - FIXED VERSION
Properly implements equations from the paper:
- Equation 13: Collaboration cost
- Theorem 1 & Equation 15: Nash equilibrium
- Algorithm 1: DQN-based strategy learning
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random


class NashDQN(nn.Module):
    """
    DQN network for Nash strategy learning
    
    Paper Section 7.1: "two fully connected hidden layers, each containing 64 hidden units"
    """
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(NashDQN, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)
    
    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class NashReplayBuffer:
    """Replay buffer for storing transitions in Nash DQN"""
    def __init__(self, capacity=100000):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self, state, actions, rewards, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, actions, rewards, next_state, done)
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)


class NashGame:
    """
    Nash game for mobile robot interaction with DQN-based strategy learning
    
    Implements:
    - Definition 1: Collaboration cost function (Equation 13)
    - Definition 2: Nash equilibrium condition
    - Theorem 1: Unique Nash equilibrium (Equation 15)
    - Algorithm 1: Nash-MADDPG with DQN
    """
    
    def __init__(self, n_robots, action_dim, state_dim, learning_rate=0.1, gamma=0.95):
        self.n_robots = n_robots
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.gamma = gamma
        
        # Collaboration constants (Definition 1, Section 6.2)
        # Q_i ∈ (0, 1) and k_i = 1 - Q_i
        # Paper uses these to balance state change vs disagreement costs
        # Q_i controls disagreement cost - lower allows more independent exploration
        # Standard Nash games use Q_i around 0.3-0.4 for exploration-cooperation balance
        self.Q = np.ones(n_robots) * 0.4  # Disagreement cost weight - balanced for paper-faithful behavior
        self.k = 1 - self.Q  # State change cost weight (k_i = 1 - Q_i)
        
        # Previous and current strategies (action probabilities π^t)
        self.prev_strategies = [np.ones(action_dim) / action_dim 
                               for _ in range(n_robots)]
        self.current_strategies = [np.ones(action_dim) / action_dim 
                                   for _ in range(n_robots)]
        
        # DQN networks for each robot (Algorithm 1)
        self.dqn_networks = []
        self.dqn_target_networks = []
        self.dqn_optimizers = []
        
        for i in range(n_robots):
            dqn = NashDQN(state_dim, action_dim, hidden_dim=64)
            dqn_target = NashDQN(state_dim, action_dim, hidden_dim=64)
            dqn_target.load_state_dict(dqn.state_dict())
            optimizer = optim.Adam(dqn.parameters(), lr=learning_rate)
            
            self.dqn_networks.append(dqn)
            self.dqn_target_networks.append(dqn_target)
            self.dqn_optimizers.append(optimizer)
        
        # Global replay buffer D (Algorithm 1)
        self.replay_buffer = NashReplayBuffer(capacity=100000)
        
        # Soft update parameter
        self.tau = 0.01
    
    def calculate_collaboration_cost(self, robot_id):
        """
        Calculate collaboration cost for a specific robot (Equation 13)
        
        C_i(π_i^t, π_{-i}^t) = k_i||π_i^t - π_i^{t-1}||^2 + Σ_{j≠i} Q_i||π_i^t - π_j^t||^2
        
        Components:
        1. State change cost: k_i * ||π_i^t - π_i^{t-1}||^2
           Penalizes frequent strategy changes (stability)
        
        2. Disagreement cost: Σ_{j≠i} Q_i * ||π_i^t - π_j^t||^2
           Penalizes disagreement with other robots (cooperation)
        
        Args:
            robot_id: ID of the robot
        
        Returns:
            collaboration cost C_i (negative since we minimize cost in reward)
        """
        current_strategy = self.current_strategies[robot_id]
        prev_strategy = self.prev_strategies[robot_id]
        
        # State change cost: k_i * ||π_i^t - π_i^{t-1}||^2
        state_change_cost = self.k[robot_id] * np.sum(
            (current_strategy - prev_strategy) ** 2
        )
        
        # Disagreement cost: Σ_{j≠i} Q_i * ||π_i^t - π_j^t||^2
        disagreement_cost = 0.0
        for j in range(self.n_robots):
            if j != robot_id:
                other_strategy = self.current_strategies[j]
                disagreement_cost += self.Q[robot_id] * np.sum(
                    (current_strategy - other_strategy) ** 2
                )
        
        total_cost = state_change_cost + disagreement_cost
        
        # Return negative cost as penalty
        # Usage in reward: agent_reward = base_reward + (-C_i) from Equation 7
        # Where base_reward = -PPL - CT from environment
        # Final: agent_reward = -PPL - CT - C_i (complete Equation 7)
        return -total_cost
    
    def calculate_all_collaboration_costs(self):
        """
        Calculate collaboration costs for all robots
        
        Returns:
            list of collaboration costs for each robot
        """
        return [self.calculate_collaboration_cost(i) 
                for i in range(self.n_robots)]
    
    def calculate_nash_equilibrium(self, base_strategies=None):
        """
        Calculate Nash equilibrium strategies using Theorem 1 (Equation 15)
        
        For n robots, the equilibrium is:
        π_1^* = (1-p)π_1^{t-1} + pπ_2^{t-1} + ... + pπ_n^{t-1}
        π_2^* = Ωπ_1^{t-1} + (1-Ω)π_2^{t-1} + ... + Ωπ_n^{t-1}
        ...
        π_n^* = φπ_1^{t-1} + φπ_2^{t-1} + ... + (1-φ)π_n^{t-1}
        
        Where collaboration constants p, Ω, φ are calculated from k and Q values
        """
        equilibrium_strategies = []

        strategies = self.prev_strategies if base_strategies is None else base_strategies
        
        if self.n_robots == 2:
            # For 2 robots (Equation 15 from paper)
            k1, k2 = self.k[0], self.k[1]
            Q1, Q2 = self.Q[0], self.Q[1]
            
            # Calculate collaboration constants
            denominator1 = k1 + k2 * Q1
            p = (k2 * Q1) / denominator1 if denominator1 > 0 else 0.5
            
            denominator2 = k2 + k1 * Q2
            omega = (k1 * Q2) / denominator2 if denominator2 > 0 else 0.5
            
            # Robot 1 equilibrium: π_1^* = (1-p)π_1^{t-1} + pπ_2^{t-1}
            eq1 = (1 - p) * strategies[0] + p * strategies[1]
            eq1 = eq1 / np.sum(eq1)  # Normalize
            equilibrium_strategies.append(eq1)
            
            # Robot 2 equilibrium: π_2^* = Ωπ_1^{t-1} + (1-Ω)π_2^{t-1}
            eq2 = omega * strategies[0] + (1 - omega) * strategies[1]
            eq2 = eq2 / np.sum(eq2)  # Normalize
            equilibrium_strategies.append(eq2)
            
        else:
            # For n > 2 robots, use generalized formula from Equation 15
            # π_i^* = (k_i/(Σk_j))π_i^{t-1} + Σ_{j≠i}(k_jQ_j/(Σk_j))π_j^{t-1}
            
            sum_k = np.sum(self.k)
            
            for i in range(self.n_robots):
                eq_i = (self.k[i] / sum_k) * strategies[i]
                
                for j in range(self.n_robots):
                    if j != i:
                        weight = (self.k[j] * self.Q[j]) / sum_k
                        eq_i = eq_i + weight * strategies[j]
                
                eq_i = eq_i / np.sum(eq_i)  # Normalize
                equilibrium_strategies.append(eq_i)
        
        return equilibrium_strategies
    
    def estimate_strategies_from_dqn(self, state, epsilon=0.1):
        """
        Estimate strategies π_k from DQN (Algorithm 1)
        
        Uses DQN Q-values to compute strategy probabilities
        
        Args:
            state: current global state
            epsilon: exploration rate for epsilon-greedy
        
        Returns:
            list of strategy probabilities for each robot
        """
        strategies = []
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        
        for i in range(self.n_robots):
            with torch.no_grad():
                q_values = self.dqn_networks[i](state_tensor).squeeze(0).numpy()
            
            if random.random() < epsilon:
                strategy = np.random.dirichlet(np.ones(self.action_dim))
            else:
                # Softmax over Q-values to get strategy probabilities
                # Use temperature to control exploration
                temperature = 1.0
                exp_q = np.exp((q_values - np.max(q_values)) / temperature)
                strategy = exp_q / np.sum(exp_q)
            
            strategies.append(strategy)
        
        return strategies
    
    def train_dqn(self, batch_size=64):
        """
        Train DQN networks (Algorithm 1)
        
        Updates DQN networks using experiences from replay buffer D
        
        Args:
            batch_size: size of training batch
        
        Returns:
            list of losses for each robot
        """
        if len(self.replay_buffer) < batch_size:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        losses = []
        
        # Update each robot's DQN
        for i in range(self.n_robots):
            # Convert to tensors
            state_t = torch.FloatTensor(states)
            action_t = torch.LongTensor(actions[:, i])
            reward_t = torch.FloatTensor(rewards[:, i]).unsqueeze(1)
            next_state_t = torch.FloatTensor(next_states)
            done_t = torch.FloatTensor(dones[:, i]).unsqueeze(1)
            
            # Current Q values
            current_q_values = self.dqn_networks[i](state_t)
            current_q = current_q_values.gather(1, action_t.unsqueeze(1))
            
            # Target Q values (Double DQN)
            with torch.no_grad():
                next_q = self.dqn_target_networks[i](next_state_t).max(1)[0].unsqueeze(1)
                target_q = reward_t + (1 - done_t) * self.gamma * next_q
            
            # Loss
            loss = F.mse_loss(current_q, target_q)
            
            # Update
            self.dqn_optimizers[i].zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.dqn_networks[i].parameters(), 1.0)
            self.dqn_optimizers[i].step()
            
            losses.append(loss.item())
            
            # Soft update target network
            for target_param, param in zip(self.dqn_target_networks[i].parameters(),
                                          self.dqn_networks[i].parameters()):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )
        
        return losses

    def update_dqn(self, batch_size=64):
        """Compatibility wrapper for training DQN networks"""
        return self.train_dqn(batch_size)
    
    def get_nash_adjusted_actions(self, maddpg_action_probs, state, epsilon=0.1):
        """
        Combine MADDPG action probabilities with Nash strategies (Algorithm 1)
        
        Algorithm 1: "Select action a_k(t) = [μ_k(t) + π_k^t]/2"
        
        Args:
            maddpg_action_probs: action probabilities μ_k from MADDPG
            state: current state for DQN strategy estimation
            epsilon: exploration rate
        
        Returns:
            adjusted action probabilities combining MADDPG and Nash
        """
        # Estimate Nash strategies from DQN
        dqn_strategies = self.estimate_strategies_from_dqn(state, epsilon)

        # Track previous strategies for collaboration cost
        self.prev_strategies = [s.copy() for s in self.current_strategies]

        # Apply Nash equilibrium step to DQN strategies (Theorem 1 / Equation 15)
        equilibrium_strategies = self.calculate_nash_equilibrium(
            base_strategies=dqn_strategies
        )

        # Update current strategies for collaboration cost calculation
        self.current_strategies = equilibrium_strategies

        # Average MADDPG and Nash equilibrium strategies (Algorithm 1)
        # a_k(t) = [μ_k(t) + π_k^t] / 2
        adjusted_probs = []
        for i in range(self.n_robots):
            adjusted = (maddpg_action_probs[i] + equilibrium_strategies[i]) / 2.0
            # Normalize
            adjusted = adjusted / np.sum(adjusted)
            adjusted_probs.append(adjusted)
        
        return adjusted_probs
    
    def store_transition(self, state, actions, rewards, next_state, done):
        """
        Store transition in global replay buffer D (Algorithm 1)
        
        Args:
            state: current state
            actions: discrete actions for each robot
            rewards: rewards including collaboration cost for each robot
            next_state: next state
            done: whether episode is done
        """
        self.replay_buffer.push(state, actions, rewards, next_state, done)
    
    def set_collaboration_weights(self, k_values=None, Q_values=None):
        """
        Set custom collaboration weights
        
        Args:
            k_values: state change cost weights (if None, use default)
            Q_values: disagreement cost weights (if None, use default)
        """
        if k_values is not None:
            self.k = np.array(k_values)
            if Q_values is None:
                self.Q = 1 - self.k
        
        if Q_values is not None:
            self.Q = np.array(Q_values)
            if k_values is None:
                self.k = 1 - self.Q