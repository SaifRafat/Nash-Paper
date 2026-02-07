"""
Nash-MADDPG: Integration of Nash Game and MADDPG
Main training script
"""

import numpy as np
from fms_environment import Multiproduct
from fms_visualizer import FMSVisualizer
from maddpg import MADDPG
from nash_game import NashGame
import matplotlib.pyplot as plt
import time
import pygame

# Import NASH parameters for environment initialization
from NASH import (
    T, n, ptypes, p_sequence, parts, mp, n_wait, n_SB,
    B, b, Tp, MTTR, ng, MTBF, gs, ms, Tl, Tu, null_part
)


class NashMADDPG:
    """
    Nash integrated MADDPG (Algorithm 1 from paper)
    Combines Nash game theory with MADDPG for cooperative multi-agent control
    
    Reference: Section 6 - "Proposed Nash-MADDPG method"
    
    Key components:
    1. Nash game for mobile robot collaboration (Section 6.1, 6.2)
    2. MADDPG for learning (Section 6.3)
    3. Integration via collaboration cost in reward (Equation 7)
    4. Joint action selection from averaged strategies
    """
    
    def __init__(self, env, n_robots, obs_dim, action_dim,
                 actor_lr=0.0005, critic_lr=0.001,
                 gamma=0.95, tau=0.01):
        
        self.env = env
        self.n_robots = n_robots
        
        # Dec-POMDP CTDE: actors use local obs, critic/Nash use global state
        state_dim = len(self.env.get_state())
        
        # MADDPG component with Dec-POMDP CTDE
        self.maddpg = MADDPG(
            n_agents=n_robots,
            obs_dim=obs_dim,
            action_dim=action_dim,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            tau=tau,
            state_dim=state_dim  # Enable Dec-POMDP: centralized critic uses global state
        )
        
        # Nash game component with DQN (Algorithm 1)
        # Uses global state for collaboration cost calculation
        self.nash_game = NashGame(n_robots, action_dim, state_dim, learning_rate=0.1)
        
        # Training statistics
        self.episode_rewards = []
        self.episode_production = []
        self.episode_demand_satisfaction = []
    
    def select_actions(self, observations, state, epsilon=0.0, use_nash=True):
        """
        Select actions using Nash-MADDPG (Algorithm 1)
        
        Algorithm 1: "Select action a_k(t) = [μ_k(t) + π_k^t]/2"
        
        Args:
            observations: list of observations for each agent
            state: global state for Nash DQN
            epsilon: exploration rate
            use_nash: whether to use Nash adjustment
        
        Returns:
            list of discrete actions, action probabilities for each agent
        """
        try:
            # Get action probabilities from MADDPG (μ_k)
            maddpg_action_probs = self.maddpg.select_actions(observations, epsilon)
            
            if use_nash:
                # Adjust with Nash DQN strategies (π_k from DQN)
                # Algorithm 1: a_k(t) = [μ_k(t) + π_k^t]/2
                action_probs = self.nash_game.get_nash_adjusted_actions(
                    maddpg_action_probs, state, epsilon
                )
            else:
                action_probs = maddpg_action_probs
            
            # Demand-aware weighting to encourage underproduced products
            action_list = None
            demand_weights = None
            try:
                action_list = self.env.get_alist()
                demand = np.array(self.env.market_demand, dtype=np.float32)
                produced = np.array(self.env.production_count, dtype=np.float32)
                remaining = np.maximum(demand - produced, 0.0)
                demand_weights = np.array(
                    [remaining[action_list[idx][0]] for idx in range(len(action_list))],
                    dtype=np.float32
                )
                if np.all(demand_weights <= 0):
                    demand_weights = None
                else:
                    demand_weights = demand_weights + 1e-6
            except Exception:
                demand_weights = None

            # Sample discrete actions from probabilities
            actions = []
            for i, probs in enumerate(action_probs):
                probs = np.array(probs, dtype=np.float32)
                probs = np.nan_to_num(probs)
                probs = np.clip(probs, 0, 1)
                if demand_weights is not None and len(demand_weights) == len(probs):
                    probs = probs * demand_weights
                probs = probs / (np.sum(probs) + 1e-8)
                action = np.random.choice(len(probs), p=probs)
                actions.append(action)
            
            return actions, action_probs
        except Exception as e:
            print(f"Error in select_actions: {e}")
            # Fall back to random actions
            n_actions = self.maddpg.agents[0].action_dim if self.maddpg.agents else 12
            actions = [np.random.randint(0, n_actions) for _ in range(self.n_robots)]
            action_probs = [np.ones(n_actions) / n_actions for _ in range(self.n_robots)]
            return actions, action_probs
    
    def train(self, n_episodes=20, episode_length=3000, 
              batch_size=64, update_freq=50, warmup_steps=1000,
              render=False, render_freq=1, epsilon_start=0.2):
        """
        Train Nash-MADDPG
        
        Training configuration from paper Section 7.1:
        - 20 episodes total
        - Episode length: 3000 time steps (one week: 5 days × 10 hrs/day × 60 min/hr)
        - Each time step = 1 minute
        - Discount factor γ = 0.95
        - DQN learning rate ε = 0.1
        - Actor learning rate εa = 0.0005
        - Critic learning rate εc = 0.001
        - Epsilon (exploration) ε = 0.2
        - Neural network: 2 hidden layers × 64 units
        - Game restarts each episode
        - Mobile robots randomly assigned each episode (robot locations randomized)
        - Q-values preserved across episodes (networks not reset)
        
        Args:
            n_episodes: number of training episodes (default: 20)
            episode_length: length of each episode in time steps (default: 3000)
            batch_size: batch size for updates (default: 64)
            update_freq: how often to update networks (default: 50)
            warmup_steps: minimum replay buffer size before training (default: 1000)
            render: whether to render environment
            render_freq: how often to render (in episodes)
            epsilon_start: initial epsilon for exploration (default: 0.2)
        """
        visualizer = None
        if render:
            visualizer = FMSVisualizer(self.env)
        
        for episode in range(n_episodes):
            print(f"\n{'='*50}")
            print(f"Episode {episode + 1}/{n_episodes}")
            print(f"{'='*50}")
            
            # Reset environment
            state = self.env.reset()  # Global state for Nash DQN
            observations = self.env.get_agent_observations()
            
            # Log operation sequences for this episode (randomly generated as per paper)
            if episode == 0 or episode % 5 == 0:  # Log every 5 episodes
                print(f"\n{self.env.get_operation_sequences_summary()}")
            
            episode_reward = 0
            episode_steps = 0
            losses = []
            nash_losses = []  # For DQN losses
            successful_updates = 0
            successful_nash_updates = 0
            
            # Initialize info to prevent UnboundLocalError
            info = {'production_count': np.zeros(self.env.n_product_types)}
            
            # Constant epsilon (paper Section 7.1: ε = 0.2)
            epsilon = epsilon_start
            
            for step in range(episode_length):
                # Get current state for Nash DQN
                current_state = self.env._get_observation()
                
                # Select actions (Algorithm 1)
                # "Observe action values μ_k(t) from MADDPG"
                # "Select action a_k(t) = [μ_k(t) + π_k^t]/2"
                try:
                    actions, action_probs = self.select_actions(
                        observations, current_state, epsilon, use_nash=True
                    )
                except Exception as e:
                    print(f"Warning: Error in action selection at step {step}: {e}")
                    # Use random actions as fallback
                    n_actions = self.maddpg.agents[0].action_dim
                    actions = [np.random.randint(0, n_actions) for _ in range(self.n_robots)]
                    action_probs = [np.ones(n_actions) / n_actions for _ in range(self.n_robots)]
                
                # Convert to environment action format
                # Environment expects list of (product_type, machine_id) tuples
                try:
                    env_actions = self._map_actions_to_env(actions)
                    # Validate has correct number of actions for all robots
                    if not (isinstance(env_actions, list) and len(env_actions) == self.n_robots):
                        raise ValueError(f"Expected {self.n_robots} actions, got {len(env_actions)}")
                except Exception as e:
                    print(f"Warning: Error in action mapping at step {step}: {e}")
                    continue
                
                # Execute action in environment
                try:
                    next_state, reward, done, info = self.env.step(env_actions)
                except Exception as e:
                    print(f"Warning: Error in environment step at step {step}: {e}")
                    break
                
                # Calculate collaboration cost C_k (Equation 13 from paper)
                # C_i = k_i||π_i^t - π_i^{t-1}||^2 + Σ_{j≠i} Q_i||π_i^t - π_j^t||^2
                collaboration_costs = self.nash_game.calculate_all_collaboration_costs()
                
                # Individual rewards for each agent (Equation 7 from paper)
                # r_i = -PPL(t) - CT - C_i
                # where:
                #   - reward from env = -PPL(t) - CT (base reward, Equations 8-9)
                #   - collaboration_costs[i] = -C_i (negative cost penalty)
                #   - agent_reward = reward + collab_cost = -PPL - CT - C_i
                # Algorithm 1: "Collect payoff r_k(t)"
                agent_rewards = [reward + collab_cost 
                                for collab_cost in collaboration_costs]
                
                # Get next observations for all agents
                next_observations = self.env.get_agent_observations()
                
                # Algorithm 1: Store transition in global buffer D for Nash DQN
                # "Store the transition (s_k(t), a(t), r_k(t), s_k(t+1)) into D"
                self.nash_game.store_transition(
                    current_state,
                    actions,
                    agent_rewards,
                    next_state,
                    [done] * self.n_robots
                )
                
                # Algorithm 1: Store transition in individual buffers D_k for MADDPG
                # "Store the transition (s_k(t), a(t), r_k(t), s_k(t+1)) into D_k"
                # Use one-hot actions to match discrete action space.
                one_hot_actions = []
                for action in actions:
                    one_hot = np.zeros(self.maddpg.action_dim, dtype=np.float32)
                    one_hot[int(action)] = 1.0
                    one_hot_actions.append(one_hot)

                # Store transition with global states for Dec-POMDP CTDE
                self.maddpg.store_transition(
                    observations,
                    one_hot_actions,
                    agent_rewards,
                    next_observations,
                    [done] * self.n_robots,
                    state=current_state,  # Global state for centralized critic
                    next_state=next_state  # Next global state for centralized critic
                )
                
                # Update networks (Algorithm 1)
                if step % update_freq == 0 and step > 0:
                    # Algorithm 1: "Update the critic network by minimizing the loss"
                    # "Update the actor policy using the sampled policy gradient"
                    # "Update the target networks"
                    update_losses = self.maddpg.update(batch_size, warmup_steps)
                    if update_losses is not None:
                        losses.append(update_losses)
                        successful_updates += 1
                    
                    # Algorithm 1: "Estimate new strategies π_k from the DQN"
                    # Update Nash DQN networks
                    nash_update_losses = self.nash_game.update_dqn(batch_size)
                    if nash_update_losses is not None:
                        nash_losses.append(nash_update_losses)
                        successful_nash_updates += 1
                
                # Update state
                observations = next_observations
                
                # Accumulate per-step average reward (for paper-style plotting)
                # Paper Figure 5 shows "Average reward" per timestep per agent
                step_avg_reward = np.mean(agent_rewards)
                episode_reward += step_avg_reward
                episode_steps += 1
                
                # Render
                if render and episode % render_freq == 0:
                    visualizer.render()
                    key = visualizer.handle_events()
                    
                    # Pause with space bar
                    if key == pygame.K_SPACE:
                        paused = True
                        while paused:
                            key = visualizer.handle_events()
                            if key == pygame.K_SPACE:
                                paused = False
                            time.sleep(0.1)
                
                if done:
                    break
            
            # Episode statistics
            buffer_size = len(self.maddpg.replay_buffer)
            nash_buffer_size = len(self.nash_game.replay_buffer)
            is_training = buffer_size >= max(batch_size * 10, warmup_steps)
            is_nash_training = nash_buffer_size >= batch_size
            
            # Store per-step average for paper-style convergence plot
            avg_reward_per_step = episode_reward / episode_steps if episode_steps > 0 else 0
            self.episode_rewards.append(avg_reward_per_step)
            self.episode_production.append(info['production_count'].copy())
            
            demand_satisfaction = np.mean(
                np.minimum(info['production_count'] / (self.env.market_demand + 1e-8), 1.0)
            )
            self.episode_demand_satisfaction.append(demand_satisfaction)
            
            # Compute episode metrics (based on MAPPO pattern)
            episode_metrics = compute_episode_metrics(
                [episode_reward],
                [info['production_count']],
                self.env.market_demand
            )
            
            # Print episode summary (improved logging based on MAPPO style)
            print(f"\nEpisode {episode + 1} Summary:")
            print(f"  Total Reward: {episode_reward:.2f} (normalized)")
            print(f"  Avg Reward/Step: {avg_reward_per_step:.2f} (norm, ×100={avg_reward_per_step*100:.1f} raw)")
            print(f"  Steps: {episode_steps}")
            print(f"  Epsilon: {epsilon:.4f}")
            print(f"  Buffers - MADDPG: {buffer_size}/{warmup_steps}, Nash: {nash_buffer_size}")
            print(f"  Training Status:")
            print(f"    MADDPG: {'Yes' if is_training else 'No (warming up)'}")
            print(f"    Nash DQN: {'Yes' if is_nash_training else 'No'}")
            print(f"  Updates - MADDPG: {successful_updates}, Nash: {successful_nash_updates}")
            print(f"  Demand Satisfaction: {demand_satisfaction:.2%}")
            print(f"  Production Count:")
            for i, (count, demand) in enumerate(zip(info['production_count'], self.env.market_demand)):
                satisfaction = min(count / (demand + 1e-8), 1.0)
                print(f"    Product {i+1}: {count:.0f} / {demand} ({satisfaction:.1%})")
            
            if losses and is_training:
                avg_critic_loss = np.mean([l[0][0] for l in losses])
                avg_actor_loss = np.mean([l[0][1] for l in losses])
                print(f"  Avg Critic Loss: {avg_critic_loss:.4f}")
                print(f"  Avg Actor Loss: {avg_actor_loss:.4f}")
                
                # Print learning rates
                actor_lr = self.maddpg.agents[0].actor_optimizer.param_groups[0]['lr']
                critic_lr = self.maddpg.agents[0].critic_optimizer.param_groups[0]['lr']
                print(f"  Actor LR: {actor_lr:.6f}, Critic LR: {critic_lr:.6f}")
                
                # Check if loss is reducing
                if len(losses) > 1:
                    first_half_critic = np.mean([l[0][0] for l in losses[:len(losses)//2]])
                    second_half_critic = np.mean([l[0][0] for l in losses[len(losses)//2:]])
                    if second_half_critic < first_half_critic:
                        print(f"  [OK] Critic loss improving within episode")
                    else:
                        print(f"  ⚠ Critic loss not improving within episode")
            
            if nash_losses and is_nash_training:
                # Average Nash DQN loss across all robots
                avg_nash_loss = np.mean([np.mean(l) for l in nash_losses])
                print(f"  Avg Nash DQN Loss: {avg_nash_loss:.4f}")
                
                if len(nash_losses) > 1:
                    first_half_nash = np.mean([np.mean(l) for l in nash_losses[:len(nash_losses)//2]])
                    second_half_nash = np.mean([np.mean(l) for l in nash_losses[len(nash_losses)//2:]])
                    if second_half_nash < first_half_nash:
                        print(f"  [OK] Nash DQN loss improving within episode")
                    else:
                        print(f"  ⚠ Nash DQN loss not improving within episode")
        
        if visualizer:
            visualizer.close()
        
        return self.episode_rewards, self.episode_production
    
    def _map_actions_to_env(self, actions):
        """
        Map agent actions to environment action format
        
        Environment format: list of [product_type, machine_id] tuples
        Input actions: integer indices that need to be converted to valid (product, machine) pairs
        """
        # Get valid actions from environment (these are (product_type, machine_id) tuples)
        valid_actions = self.env.get_alist()
        
        env_actions = []
        for action_idx in actions:
            # Clamp action index to valid range
            if isinstance(action_idx, (np.ndarray, float)):
                action_idx = int(action_idx)
            action_idx = max(0, min(action_idx, len(valid_actions) - 1))
            
            # Get actual (product, machine) tuple from valid actions
            env_actions.append(valid_actions[action_idx])
        
        # Environment expects actions for all robots
        if len(env_actions) < self.n_robots:
            env_actions.extend([valid_actions[0]] * (self.n_robots - len(env_actions)))
        
        return env_actions[:self.n_robots]  # Return correct number of actions
    
    def save(self, filepath):
        """Save model"""
        self.maddpg.save(filepath)
    
    def load(self, filepath):
        """Load model"""
        self.maddpg.load(filepath)


def compute_episode_metrics(rewards, production_counts, market_demand):
    """
    Compute episode metrics
    
    Args:
        rewards: list of episode rewards
        production_counts: list of production count arrays for each episode
        market_demand: target demand for each product
    
    Returns:
        dict with computed metrics
    """
    metrics = {
        'avg_reward': np.mean(rewards) if rewards else 0,
        'avg_production': np.mean(production_counts, axis=0) if production_counts else np.zeros(len(market_demand)),
        'demand_satisfaction': np.mean(
            np.minimum(np.array(production_counts) / (np.array(market_demand) + 1e-8), 1.0)
        ) if production_counts else 0
    }
    return metrics


def plot_training_results(rewards, production, demand):
    """Plot average agent reward convergence to stable state"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    
    # Plot all agents' average rewards
    episodes = np.arange(1, len(rewards) + 1)
    ax.plot(episodes, rewards, 'o-', alpha=0.6, color='steelblue', 
            label='Average Agent Reward', linewidth=2, markersize=4)
    
    # Add moving average for convergence visualization
    window = 3
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        moving_episodes = np.arange(window, len(rewards) + 1)
        ax.plot(moving_episodes, moving_avg, 'r-', linewidth=3, label=f'Moving Average (window={window})')
    
    # Fill area under curve
    ax.fill_between(episodes, rewards, alpha=0.2, color='steelblue')
    
    ax.set_xlabel('Episode', fontsize=13, fontweight='bold')
    ax.set_ylabel('Average Reward (All Agents)', fontsize=13, fontweight='bold')
    ax.set_title('Multi-Agent Average Reward Convergence to Stable State', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.4, linestyle='--')
    
    # Calculate convergence metrics
    first_half = np.mean(rewards[:len(rewards)//2])
    second_half = np.mean(rewards[len(rewards)//2:])
    final_reward = rewards[-1]
    final_avg = np.mean(rewards[-3:]) if len(rewards) >= 3 else rewards[-1]
    
    # Add text box with convergence info
    info_text = f'Final Reward: {final_reward:.2f}\nFinal Avg (last 3): {final_avg:.2f}\nImprovement: {second_half-first_half:+.2f}'
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
    print("\n[OK] Training results saved to training_results.png")
    print(f"\nConvergence Summary:")
    print(f"  Episodes: {len(rewards)}")
    print(f"  Final Reward: {final_reward:.2f}")
    print(f"  Final Avg (last 3 episodes): {final_avg:.2f}")
    print(f"  Improvement (2nd half - 1st half): {second_half-first_half:+.2f}")


def main():
    """Main training function"""
    print("Initializing Nash-MADDPG for Multi-Product FMS")
    print("=" * 60)
    
    # Environment parameters
    n_machines = 4
    n_buffers = 3  # One buffer per machine for input/output
    n_robots = 2
    n_product_types = 3
    
    # Create environment with NASH.py parameters
    # The Multiproduct class uses parameters directly from NASH.py
    env = Multiproduct(
        ptypes=ptypes,
        n=n,
        b=b,
        B=B,
        Tp=Tp,
        ng=ng,
        MTTR=MTTR,
        MTBF=MTBF,
        T=T,
        Tl=Tl,
        Tu=Tu
    )
    
    # Get environment dimensions from initialized environment
    n_machines = n
    n_buffers = len(b)
    n_product_types = ptypes
    n_robots = ng  # Number of gantry robots
    
    print(f"\nEnvironment Configuration:")
    print(f"  Machines: {n_machines}")
    print(f"  Buffers: {n_buffers}")
    print(f"  Mobile Robots: {n_robots}")
    print(f"  Product Types: {n_product_types}")
    
    # Agent parameters - observation is agent-specific partial observation (Dec-POMDP)
    sample_obs = env.get_agent_observations()[0]  # Get one agent's observation
    obs_dim = len(sample_obs)
    # Action: (product_type, machine_id) - simplified action space
    action_dim = len(env.get_alist())
    
    print(f"\nAgent Configuration (Dec-POMDP):")
    print(f"  Observation Dimension (Local): {obs_dim}")
    print(f"  Global State Dimension: {len(env.get_state())}")
    print(f"  Action Dimension: {action_dim}")
    
    # Create Nash-MADDPG
    nash_maddpg = NashMADDPG(
        env=env,
        n_robots=n_robots,
        obs_dim=obs_dim,
        action_dim=action_dim,
        actor_lr=0.0005,
        critic_lr=0.001,
        gamma=0.95
    )
    
    # Train
    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)
    
    rewards, production = nash_maddpg.train(
        n_episodes=100,  # Paper Section 7.1: 100 episodes for full training
        episode_length=3000,  # Paper Section 7.1: 3000 steps (one week)
        batch_size=64,
        update_freq=50,
        warmup_steps=1000,
        render=False,
        render_freq=1,
        epsilon_start=0.2  # Paper Section 7.1: ε = 0.2
    )
    
    # Save model
    nash_maddpg.save('nash_maddpg_model.pth')
    print("\nModel saved to nash_maddpg_model.pth")
    
    # Plot results
    plot_training_results(rewards, production, env.market_demand)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
