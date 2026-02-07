"""
Multi-Agent Deep Deterministic Policy Gradient (MADDPG)
Fixed implementation based on the paper
Based on: https://arxiv.org/abs/1706.02275
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque
import random


class Actor(nn.Module):
    """Actor network for MADDPG
    
    Paper Section 7.1: "two fully connected hidden layers, each containing 64 hidden units"
    """
    
    def __init__(self, obs_dim, action_dim, hidden_dim=64):
        super(Actor, self).__init__()
        
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)
        
    def forward(self, obs):
        x = F.relu(self.ln1(self.fc1(obs)))
        x = F.relu(self.ln2(self.fc2(x)))
        # Output probabilities for discrete actions
        action_probs = F.softmax(self.fc3(x), dim=-1)
        return action_probs


class Critic(nn.Module):
    """Critic network for MADDPG
    
    Paper Section 7.1: "two fully connected hidden layers, each containing 64 hidden units"
    """
    
    def __init__(self, total_obs_dim, total_action_dim, hidden_dim=64):
        super(Critic, self).__init__()
        
        # Critic takes all agents' observations and actions
        input_dim = total_obs_dim + total_action_dim
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)
        
    def forward(self, obs, actions):
        x = torch.cat([obs, actions], dim=-1)
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        q_value = self.fc3(x)
        return q_value


class ReplayBuffer:
    """Experience replay buffer for MADDPG"""
    
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, observations, actions, rewards, next_observations, dones, 
             state=None, next_state=None):
        """
        Store experience
        
        Args:
            observations: list of observations for each agent
            actions: list of actions for each agent
            rewards: list of rewards for each agent
            next_observations: list of next observations for each agent
            dones: list of done flags for each agent
            state: global state (for Dec-POMDP CTDE)
            next_state: next global state (for Dec-POMDP CTDE)
        """
        self.buffer.append((observations, actions, rewards, 
                          next_observations, dones, state, next_state))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        
        # Handle both old format (5 elements) and new format (7 elements with states)
        if len(batch[0]) == 7:
            observations, actions, rewards, next_observations, dones, states, next_states = zip(*batch)
            return (
                np.array(observations),
                np.array(actions),
                np.array(rewards),
                np.array(next_observations),
                np.array(dones),
                np.array(states),
                np.array(next_states)
            )
        else:
            observations, actions, rewards, next_observations, dones = zip(*batch)
            return (
                np.array(observations),
                np.array(actions),
                np.array(rewards),
                np.array(next_observations),
                np.array(dones),
                None,
                None
            )
    
    def __len__(self):
        return len(self.buffer)


class MADDPGAgent:
    """Single agent in MADDPG framework"""
    
    def __init__(self, agent_id, obs_dim, action_dim, n_agents,
                 total_obs_dim, total_action_dim,
                 actor_lr=0.0005, critic_lr=0.001,
                 gamma=0.95, tau=0.01):
        
        self.agent_id = agent_id
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_agents = n_agents
        self.gamma = gamma
        self.tau = tau
        
        # Actor networks (Paper Section 7.1: εa = 0.0005)
        self.actor = Actor(obs_dim, action_dim, hidden_dim=64)
        self.actor_target = Actor(obs_dim, action_dim, hidden_dim=64)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        
        # Critic networks (Paper Section 7.1: εc = 0.001)
        self.critic = Critic(total_obs_dim, total_action_dim, hidden_dim=64)
        self.critic_target = Critic(total_obs_dim, total_action_dim, hidden_dim=64)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)
    
    def select_action(self, obs, epsilon=0.0):
        """
        Select action using actor network
        
        Args:
            obs: observation for this agent
            epsilon: exploration rate (Paper Section 7.1: ε = 0.2)
        
        Returns:
            action probabilities
        """
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action_probs = self.actor(obs_tensor).squeeze(0).numpy()
        
        if random.random() < epsilon:
            action_probs = np.random.dirichlet(np.ones(self.action_dim))
        
        return action_probs
    
    def update(self, batch, all_actors, all_critics, use_global_state=False):
        """
        Update actor and critic networks
        
        Args:
            batch: batch of experiences
            all_actors: list of all actor target networks
            all_critics: list of all critic target networks
        """
        # Support both 5-tuple and 7-tuple batches (with global states)
        if len(batch) == 7:
            observations, actions, rewards, next_observations, dones, states, next_states = batch
        else:
            observations, actions, rewards, next_observations, dones = batch
            states, next_states = None, None
        
        # Convert to tensors
        obs = torch.FloatTensor(observations[:, self.agent_id])
        if use_global_state and states is not None:
            all_obs = torch.FloatTensor(states)
        else:
            all_obs = torch.FloatTensor(observations.reshape(observations.shape[0], -1))
        all_actions = torch.FloatTensor(actions.reshape(actions.shape[0], -1))
        reward = torch.FloatTensor(rewards[:, self.agent_id]).unsqueeze(1)
        next_obs = torch.FloatTensor(next_observations[:, self.agent_id])
        if use_global_state and next_states is not None:
            all_next_obs = torch.FloatTensor(next_states)
        else:
            all_next_obs = torch.FloatTensor(
                next_observations.reshape(next_observations.shape[0], -1)
            )
        done = torch.FloatTensor(dones[:, self.agent_id]).unsqueeze(1)
        
        # Update critic
        with torch.no_grad():
            # Get next actions from target actors
            next_actions_list = []
            for i, actor in enumerate(all_actors):
                next_obs_i = torch.FloatTensor(next_observations[:, i])
                next_action_probs = actor(next_obs_i)
                next_actions_list.append(next_action_probs)
            
            all_next_actions = torch.cat(next_actions_list, dim=-1)
            
            # Compute target Q-value
            target_q = self.critic_target(all_next_obs, all_next_actions)
            target_value = reward + (1 - done) * self.gamma * target_q
        
        # Current Q-value
        current_q = self.critic(all_obs, all_actions)
        
        # Critic loss
        critic_loss = F.mse_loss(current_q, target_value)
        
        # Update critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_optimizer.step()
        
        # Update actor
        # Get current actions from all actors
        current_actions_list = []
        for i in range(self.n_agents):
            if i == self.agent_id:
                current_action_probs = self.actor(obs)
                current_actions_list.append(current_action_probs)
            else:
                obs_i = torch.FloatTensor(observations[:, i])
                with torch.no_grad():
                    action_probs = all_actors[i](obs_i)
                current_actions_list.append(action_probs.detach())
        
        all_current_actions = torch.cat(current_actions_list, dim=-1)
        
        # Actor loss (negative Q-value to maximize Q)
        actor_loss = -self.critic(all_obs, all_current_actions).mean()
        
        # Update actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()
        
        return critic_loss.item(), actor_loss.item()
    
    def soft_update(self):
        """Soft update target networks"""
        for target_param, param in zip(self.actor_target.parameters(), 
                                       self.actor.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
        
        for target_param, param in zip(self.critic_target.parameters(), 
                                       self.critic.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )


class MADDPG:
    """Multi-Agent DDPG with Dec-POMDP CTDE support
    
    Supports Centralized Training Decentralized Execution:
    - Actors use local observations (obs_dim) for decentralized execution
    - Critic uses global state (state_dim) for centralized training
    """
    
    def __init__(self, n_agents, obs_dim, action_dim,
                 actor_lr=0.0005, critic_lr=0.001,
                 gamma=0.95, tau=0.01, buffer_size=100000,
                 state_dim=None):
        
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        # Dec-POMDP CTDE: Use state_dim for critic if provided, else concatenate observations
        if state_dim is not None:
            # Use global state for centralized critic
            total_obs_dim = state_dim
            self.use_global_state = True
        else:
            # Use concatenated observations (original MADDPG)
            total_obs_dim = n_agents * obs_dim
            self.use_global_state = False
            
        total_action_dim = n_agents * action_dim
        
        # Create agents
        self.agents = []
        for i in range(n_agents):
            agent = MADDPGAgent(
                agent_id=i,
                obs_dim=obs_dim,
                action_dim=action_dim,
                n_agents=n_agents,
                total_obs_dim=total_obs_dim,
                total_action_dim=total_action_dim,
                actor_lr=actor_lr,
                critic_lr=critic_lr,
                gamma=gamma,
                tau=tau
            )
            self.agents.append(agent)
        
        # Shared replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)
    
    def select_actions(self, observations, epsilon=0.0):
        """
        Select actions for all agents
        
        Args:
            observations: list of observations for each agent
            epsilon: exploration rate
        
        Returns:
            list of action probabilities for each agent
        """
        actions = []
        for i, agent in enumerate(self.agents):
            action_probs = agent.select_action(observations[i], epsilon)
            actions.append(action_probs)
        
        return actions
    
    def store_transition(self, observations, actions, rewards, 
                        next_observations, dones, state=None, next_state=None):
        """Store transition in replay buffer
        
        Args:
            observations: list of local observations for each agent
            actions: list of actions for each agent
            rewards: list of rewards for each agent
            next_observations: list of next local observations for each agent
            dones: list of done flags for each agent
            state: global state (for Dec-POMDP CTDE)
            next_state: next global state (for Dec-POMDP CTDE)
        """
        self.replay_buffer.push(observations, actions, rewards, 
                               next_observations, dones, state, next_state)
    
    def update(self, batch_size=64, warmup_steps=1000):
        """Update all agents"""
        # Wait for sufficient samples before training
        if len(self.replay_buffer) < max(batch_size * 10, warmup_steps):
            return None
        
        # Sample batch
        batch = self.replay_buffer.sample(batch_size)
        
        # Get all actor and critic target networks
        all_actors = [agent.actor_target for agent in self.agents]
        all_critics = [agent.critic_target for agent in self.agents]
        
        # Update each agent
        losses = []
        for agent in self.agents:
            critic_loss, actor_loss = agent.update(batch, all_actors, all_critics, 
                                                   use_global_state=self.use_global_state)
            losses.append((critic_loss, actor_loss))
            
            # Soft update target networks
            agent.soft_update()
        
        return losses
    
    def save(self, filepath):
        """Save all agent models"""
        checkpoint = {
            'agents': [
                {
                    'actor': agent.actor.state_dict(),
                    'critic': agent.critic.state_dict(),
                    'actor_target': agent.actor_target.state_dict(),
                    'critic_target': agent.critic_target.state_dict(),
                }
                for agent in self.agents
            ]
        }
        torch.save(checkpoint, filepath)
    
    def load(self, filepath):
        """Load all agent models"""
        checkpoint = torch.load(filepath)
        for i, agent_dict in enumerate(checkpoint['agents']):
            self.agents[i].actor.load_state_dict(agent_dict['actor'])
            self.agents[i].critic.load_state_dict(agent_dict['critic'])
            self.agents[i].actor_target.load_state_dict(agent_dict['actor_target'])
            self.agents[i].critic_target.load_state_dict(agent_dict['critic_target'])