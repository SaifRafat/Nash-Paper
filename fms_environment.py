"""
Flexible Manufacturing System (FMS) Environment
Refactored to match ProductionLine.py structure
Multi-agent robot coordination for production line control
"""

import sys
import os
import random
import copy
import numpy as np


from NASH import (
    T, n, ptypes, p_sequence, parts, mp, n_wait, n_SB,
    B, b, Tp, ng, MTTR, MTBF, gs, ms, Tl, Tu, null_part,
    D, omega_d, omega_s  # Import market demand and cost rates (Table 3 and paper Section 7.1)
)


class Multiproduct:
    """
    Multi-product Flexible Manufacturing System
    Matches ProductionLine.py structure for robot coordination
    """

    def __init__(self, ptypes, n, b, B, Tp, ng, MTTR, MTBF, T, Tl, Tu):
        """Initialize FMS with parameters from NASH.py"""
        # Store parameters
        self.ptypes = ptypes  # product_types
        self.n = n  # n_machines
        self.b = b  # buffer_level
        self.B = B  # buffer_capacity
        self.Tp = Tp  # process_time
        self.Tl = Tl  # load_time
        self.Tu = Tu  # unload_time
        self.ng = ng  # n_gantries (mobile robots)
        self.MTTR = MTTR  # Mean Time To Repair
        self.MTBF = MTBF  # Mean Time Between Failures
        self.ms = ms  # machine_state
        self.gs = gs  # gantry_state
        self.T = T  # simulation time horizon
        self.t = 0  # current time step

        # Initialize state variables
        self.n_SB = n_SB  # starved/blocked
        self.n_wait = n_wait  # waiting state
        self.processing = [False] * n  # machine busy indicator
        self.p_sequence = p_sequence  # operation sequence
        self.mp = mp  # parts on machines
        self.parts = parts  # part types
        self.prod_count = np.zeros([n, ptypes])  # production count
        self.prev_prod_count = np.zeros([n, ptypes])  # for reward calculation
        self.cum_parts = np.zeros(n)  # cumulative parts produced
        
        # Time tracking
        self.TBF = copy.deepcopy(MTBF)  # Time Before Failure
        self.TTR = copy.deepcopy(MTTR)  # Time To Repair
        self.status = True  # machine status
        self.W = np.zeros(n)  # downtime tracking
        self.terminated = False
        self.Tr = np.zeros(n)  # time remaining
        self.waiting_time = np.zeros(n)  # waiting duration
        
        # Machine states
        self.mready = [False] * n  # ready to process
        self.mprogress = np.zeros(n)  # processing progress
        self.downtime = np.zeros(n)  # downtime per machine
        self.total_downtime = np.zeros(n)  # cumulative downtime
        
        # Gantry/robot states
        self.g_load = np.zeros(n)  # loading assignment
        self.g_unload = np.zeros(n)  # unloading assignment
        self.loading = np.zeros(n)  # loading progress
        self.unloading = np.zeros(n)  # unloading progress
        self.unload_check = [False] * n
        
        # Agent identifiers
        self.agents = [0, 1]  # robot IDs
    
    # ===== Compatibility wrapper properties for training scripts =====
    @property
    def n_buffers(self):
        """Get number of buffers for compatibility"""
        return len(self.b) if isinstance(self.b, (list, np.ndarray)) else 3
    
    @property
    def n_machines(self):
        """Get number of machines for compatibility"""
        return self.n
    
    @property
    def n_product_types(self):
        """Get number of product types for compatibility"""
        return self.ptypes
    
    @property
    def n_robots(self):
        """Get number of robots (gantries) for compatibility"""
        return self.ng
    
    @property
    def market_demand(self):
        """Get market demand from NASH.py (Table 3)"""
        return np.array(D, dtype=float)  # Use D from NASH.py: [50, 70, 150]
    
    @property
    def raw_material_inventory(self):
        """Get raw material inventory for visualization"""
        return np.zeros(self.ptypes)  # Empty - products start from machine 0
    
    @property
    def production_count(self):
        """Get production count for visualization"""
        return self.prod_count[self.n - 1] if hasattr(self, 'prod_count') else np.zeros(self.ptypes)
    
    def get_agent_observations(self):
        """Get local partial observations for each agent (Dec-POMDP)
        
        Each robot observes:
        - Full machine states (all robots monitor all machines)
        - Local buffer zones (assigned machines' input/output buffers)
        - Products on nearby machines
        - Market demand (global shared info)
        - Other robots' approximate state (for coordination)
        
        This implements Dec-POMDP: agents have partial observability
        but critic uses full state for centralized training.
        """
        observations = []
        
        for agent_id in range(self.ng):
            local_obs = self._get_local_observation(agent_id)
            observations.append(local_obs)
        
        return observations
    
    def _get_local_observation(self, agent_id):
        """Get partial observation for specific agent (Dec-POMDP)
        
        Agent observes:
        1. All machine states (monitoring) - 4 values
        2. Local machine progress (assigned zone) - 2 values
        3. Local buffer levels (per product) - varies by zone
        4. Products on local machines - varies by zone
        5. Market demand (shared global info) - ptypes values
        6. Other agent's activity indicator - 1 value
        """
        obs = []
        
        # 1. All machine states (all agents monitor all machines for coordination)
        obs.extend([self.ms[j] for j in range(self.n)])
        
        # 2. Machine assignment zones (each robot focuses on a subset)
        # Split machines evenly across robots (contiguous blocks)
        machines_per_robot = int(np.ceil(self.n / self.ng))
        start_idx = agent_id * machines_per_robot
        end_idx = min(self.n, start_idx + machines_per_robot)
        zone_machines = list(range(start_idx, end_idx))
        if not zone_machines:
            zone_machines = [self.n - 1]
        
        # 3. Local machine processing progress
        for m in zone_machines:
            obs.append(self.mprogress[m])
        
        # 4. Local buffer levels (per-product for assigned zone)
        # Pad with zeros when a buffer does not exist to keep obs size consistent.
        for m in zone_machines:
            if m < len(self.b):  # Check buffer exists
                obs.extend(self.b[m])  # Per-product buffer levels
            else:
                obs.extend([0] * self.ptypes)
        
        # 5. Products on local machines (one-hot per product type)
        for m in zone_machines:
            obs.extend(self.mp[m])  # Product vector for this machine
        
        # 6. Market demand (shared global information - both robots need this)
        market_demand = np.array(D, dtype=float)
        obs.extend(market_demand)
        
        # 7. Current production progress (shared via communication)
        current_production = self.prod_count[-1]
        obs.extend(current_production)
        
        # 8. Other agent activity indicator (coordination signal)
        # Simple indicator: how many gantries are active
        other_agent_active = float(np.sum(self.gs) > 0)
        obs.append(other_agent_active)
        
        return np.array(obs, dtype=np.float32)
    
    def _get_observation(self):
        """Get observation (compatibility wrapper)"""
        return np.array(self.get_state(), dtype=np.float32)
    
    def get_operation_sequences_summary(self):
        """Get operation sequences summary for logging"""
        return f"Operation sequences: {self.p_sequence}"

    def get_alist(self):
        self.actionList = []
        for i in range(self.ptypes):
            for j in range(self.n):
                if self.p_sequence[i][j] == 1:
                    self.actionList.append((i, j))
        return self.actionList

    def run_machine(self, j):
        if np.any(self.mp[j] > np.zeros(self.ptypes)):  # machine has a part
            if self.ms[j] == 1:  # machine is running
                self.downtime[j] = 0
                if self.mready[j]:  # part is loaded
                    if self.Tr[j] == 0:
                        self.processing[j] = True
                        self.mprogress[j] += 1 / self.Tp[j]
                        self.Tr[j] += 1
                    else:
                        self.mprogress[j] += 1 / self.Tp[j]
                        self.Tr[j] += 1
                        if self.mprogress[j] >= 1 or self.Tr[j] == self.Tp[j]:
                            self.mprogress[j] = 0
                            self.Tr[j] = 0
                            self.cum_parts[j] += 1
                            self.processing[j] = False
                            self.n_wait[j] = 1
                            self.mready[j] = False
                            self.waiting_time[j] += 1
                else:
                    if self.n_wait[j] == 0 and self.processing[j]:
                        self.loading[j] += 1
                        self.g_load[j] = 1
                        if self.loading[j] == self.Tl[j]:
                            self.loading[j] = 0
                            self.gs[j] = 0
                            self.g_load[j] = 0
                            self.mready[j] = True
            else:
                self.downtime[j] += 1
                self.total_downtime[j] += 1
        else:
            self.n_wait[j] = 1  # waiting to be loaded
            self.processing[j] = False
            self.waiting_time[j] += 1
            self.mready[j] = False

        return self.Tr[j], self.cum_parts[j], self.waiting_time[j], self.downtime[j], self.n_wait[j]

    def load_machine(self, j):
        if self.n_wait[j] == 1:
            if np.sum(self.mp[j]) == 0:
                if j != 0:
                    if np.sum(self.b[j - 1]) > 0:
                        self.gs[j] = 1
                        self.g_load[j] = 1
                    else:
                        self.n_SB[j] = 1
                else:
                    self.gs[j] = 1
                    self.g_load[j] = 1

    def unload_machine(self, j):
        if self.n_wait[j] == 1:
            if np.sum(self.mp[j]) > 0:
                if j != (self.n - 1):
                    if self.next_buffer_has_space(j):
                        self.gs[j] = 1
                    else:
                        self.n_SB[j] = 1
                else:
                    self.gs[j] = 1

    def run_gantry(self, action):
        part, machine = action
        if (np.sum(self.gs) < self.ng) and self.gs[machine] == 0:
            if self.ms[machine] == 1:  # machine is up
                if np.sum(self.mp[machine]) == 0:  # machine empty
                    if not self.processing[machine] and not self.mready[machine]:
                        if machine != 0 and np.sum(self.b[machine - 1]) > 0:
                            self.load_machine(machine)
                            self.n_wait[machine] = 0
                            self.run_buffer(action)
                            self.processing[machine] = True
                            self.Tr[machine] = 0
                        if machine == 0:
                            self.load_machine(machine)
                            self.n_wait[machine] = 0
                            self.run_buffer(action)
                            self.processing[machine] = True
                            self.Tr[machine] = 0
                            self.mp[machine][part] = self.parts[part][part]
                elif (not self.processing[machine] and not self.mready[machine] and 
                      self.n_wait[machine] == 1 and self.Tr[machine] == 0 and 
                      (machine != (self.n - 1) and np.sum(self.b[machine]) < self.B[machine] and 
                       np.sum(self.b[machine - 1]) > 0 or machine == 0)):
                    self.unload_machine(machine)
                    self.plus_buffer(action)
                    self.mp[machine] = [0] * self.ptypes
                    self.unload_check[machine] = True
                    self.load_machine(machine)
                    self.n_wait[machine] = 0
                    self.processing[machine] = True
                    self.waiting_time[machine] += 1
                    if machine != 0:
                        self.minus_buffer(action)
                    else:
                        self.mp[machine][part] = 1
                elif machine == (self.n - 1) and np.sum(self.b[machine - 1]) > 0:
                    self.unload_machine(machine)
                    self.plus_buffer(action)
                    self.mp[machine] = [0] * self.ptypes
                    self.unload_check[machine] = True
                    self.load_machine(machine)
                    self.n_wait[machine] = 0
                    self.processing[machine] = True
                    self.waiting_time[machine] += 1
                    if machine != 0:
                        self.minus_buffer(action)
                    else:
                        self.mp[machine][part] = 1

        elif (np.sum(self.gs) == self.ng):
            self.n_wait[machine] = 1
            self.processing[machine] = False
            self.mready[machine] = False

        return self.gs, self.mp

    def minus_buffer(self, action):
        """Remove part from buffer for loading"""
        part, machine = action
        if np.all(self.mp[machine] == np.zeros(self.ptypes)):
            if np.all(self.b[machine - 1] >= self.parts[part]):
                self.b[machine - 1][part] -= 1
                self.mp[machine][part] = 1
            else:
                idxs = []
                sp = []
                for idx, val in enumerate(self.b[machine - 1]):
                    if val != 0:
                        idxs.append(idx)
                        sp.append(val)
                if len(sp) > 0:
                    selected_part = self.b[machine - 1].index(sp[0])
                    self.mp[machine][selected_part] = 1
                    self.b[machine - 1][selected_part] -= 1

    def plus_buffer(self, action):
        """Add processed part to buffer - FIXED for flexible routing"""
        part, machine = action
        if np.any(self.mp[machine] > np.zeros(self.ptypes)) and machine != (self.n - 1):
            part_to_unload = list(self.mp[machine]).index(1)
            part_to_unload_sequence = list(self.p_sequence[part_to_unload])
            
            # Dynamically find next required machine in product sequence
            # This replaces hardcoded machine indices with flexible routing
            next_machine = None
            for offset in range(1, self.n - machine):
                if part_to_unload_sequence[machine + offset] == 1:
                    next_machine = machine + offset
                    break
            
            if next_machine is not None:
                # Route to buffer before next required machine
                target_buffer_idx = next_machine - 1
                if target_buffer_idx < len(self.b) and self.B[target_buffer_idx] > np.sum(self.b[target_buffer_idx]):
                    self.b[target_buffer_idx][part_to_unload] += self.parts[part_to_unload, part_to_unload]
                    self.prod_count[machine, part_to_unload] += self.parts[part_to_unload, part_to_unload]

        if machine == (self.n - 1) and np.any(self.mp[machine] > np.zeros(self.ptypes)):
            part_to_unload = list(self.mp[machine]).index(1)
            self.prod_count[machine][part_to_unload] += 1

    def next_buffer_has_space(self, machine):
        """Check if next buffer has space"""
        if np.sum(self.mp[machine]) > 0 and machine != (self.n - 1):
            part_to_unload = list(self.mp[machine]).index(1)
            part_to_unload_sequence = list(self.p_sequence[part_to_unload])

            if part_to_unload_sequence[machine + 1] == 1:
                if self.B[machine] > np.sum(self.b[machine]):
                    return True
                else:
                    return False
            elif machine != 2 and part_to_unload_sequence[machine + 2] == 1:
                if self.B[machine + 1] > np.sum(self.b[machine + 1]):
                    return True
                else:
                    return False
            elif machine == 0 and part_to_unload_sequence[machine + 3] == 1:
                if self.B[machine + 2] > np.sum(self.b[machine + 2]):
                    return True
                else:
                    return False
            else:
                return False
        if machine == (self.n - 1) and np.sum(self.mp[machine]) > 0:
            return True

        return False

    def run_buffer(self, action):
        """Execute buffer operations for action"""
        part, machine = action
        if machine == 0:
            self.plus_buffer(action)
        if machine != 0 and machine != (self.n - 1):
            self.plus_buffer(action)
            self.minus_buffer(action)
        if machine == (self.n - 1):
            self.minus_buffer(action)

        return self.b, self.mp, self.prod_count

    def reset(self):
        """Reset environment to initial state"""
        self.Tr = [0] * self.n
        self.processing = [False] * self.n
        self.gs = [0] * self.n
        self.mp = [[0] * self.ptypes for _ in range(self.n)]
        self.n_SB = [0] * self.n
        self.n_wait = [1] * self.n
        self.t = 0
        self.ms = [1] * self.n
        self.ppl_total = 0
        self.b = [[0] * self.ptypes for _ in range(len(b))]
        self.mprogress = np.zeros(self.n)
        self.downtime = np.zeros(self.n)
        self.waiting_time = np.zeros(self.n)
        self.mready = [False] * self.n
        return tuple(self.get_state())

    def get_state(self):
        """Get current system state"""
        s = [self.ms[j] for j in range(self.n)]
        # Product context vector P_t: per-machine product presence (one-hot-like)
        for j in range(self.n):
            s.extend(list(self.mp[j]))
        s += [self.mprogress[j] for j in range(self.n)]
        # Buffer levels per product type (not just totals)
        for j in range(len(self.b)):
            s.extend(list(self.b[j]))
        s += [self.gs[j] for j in range(len(self.gs))]
        
        a = tuple(s)
        mstates = tuple(y for x in a for y in (x if isinstance(x, list) else (x,)))
        return mstates

    def get_obs_space(self):
        """Get observation space"""
        obs = self.get_state()
        return np.array(obs)

    def get_action_space(self):
        """Get action space"""
        actions = self.get_alist()
        return np.array(actions)

    def get_reward(self):
        """
        Calculate reward according to Equation 7 from paper:
        r_i = -PPL(t) - CT - C_i
        
        Where:
        - PPL(t): Permanent Production Loss (machine 1 waiting)
        - CT: Cost of demand dissatisfaction = CoD(t) - CoS(t)
        - C_i: Collaboration cost (added during training)
        
        This method returns: -PPL - CT (collaboration cost added in training)
        """
        # Component 1: Calculate PPL(t) - Equation 8
        # PPL occurs when slowest critical machine (Machine 1) is starved/blocked
        ppl = self.n_wait[0]  # Machine 1 waiting count
        if self.ms[0] == 0:  # Machine 1 is down
            ppl += 1
        
        self.ppl_total += ppl
        
        # Component 2: Calculate CT - Cost of Demand Dissatisfaction (Equations 9-11)
        # CT = ∑(CoD_l(t) - CoS_l(t)) for ALL product types l=1 to K
        # CoD(t) = cost of delay (penalty when production < demand)
        # CoS(t) = cost of surfeit (penalty when production > demand)
        
        current_production = self.prod_count[-1]  # Production count at last machine
        
        # Market demand (Table 3 from paper - cumulative target over episode)
        # Weekly demand: [50, 70, 150] for products 1, 2, 3
        # Episode represents full week, so these are cumulative targets
        market_demand = np.array(D, dtype=float)  # Direct cumulative demand [50, 70, 150]
        
        # Cost rates from NASH parameters (Section 7.1 and Equations 9-11)
        # omega_d (ζ_d): delay cost rate - HIGH penalty for underproduction
        # omega_s (ζ_s): surfeit cost rate - LOWER penalty for overproduction  
        zeta_d = np.array(omega_d, dtype=float)
        zeta_s = np.array(omega_s, dtype=float)
        
        # CRITICAL: Calculate CoD and CoS for EACH product separately
        # Then sum to ensure ALL products contribute to reward signal
        CoD_total = 0.0
        CoS_total = 0.0
        
        for product_idx in range(self.ptypes):
            prod_count = current_production[product_idx]
            demand = market_demand[product_idx]
            
            # CESSATION OF OPERATION: Stop rewarding once demand is met
            if prod_count >= demand:
                # Only apply surfeit cost, no more delay penalties
                surplus = prod_count - demand
                CoS_total += zeta_s[product_idx] * surplus
            else:
                # Product still needs production - apply delay penalty
                deficit = demand - prod_count
                CoD_total += zeta_d[product_idx] * deficit
        
        # Total demand cost (Equation 9) - sum over ALL products
        CT = CoD_total - CoS_total
        
        # Final reward (Equation 7, without collaboration cost C_i which is added during training)
        # r_i = -PPL(t) - CT - C_i
        raw_reward = -ppl - CT
        
        # Normalize reward to neural network scale
        # Raw rewards are ~-270/step, normalize to ~-2.7/step for stable learning
        # This brings critic loss from 60k range to <10 range
        reward = raw_reward / 100.0
        
        return reward

    def get_info(self):
        """Get environment info"""
        return {
            "Prod_counts": self.prod_count[self.n - 1],
            "production_count": self.prod_count[self.n - 1],  # Alternative key for compatibility
            "Gantry_state": self.gs,
            "Machine_state": self.ms,
            "Parts_with_machine": self.mp,
            "demand_satisfaction": np.minimum(self.prod_count[self.n - 1] / (np.ones(self.ptypes) * 10 + 1e-8), 1.0)
        }

    def get_W(self):
        """Update machine failure states"""
        for j in range(self.n):
            if self.W[j] == 0:
                if self.TBF[j] == 0:
                    self.W[j] = 1
                    self.ms[j] = 0  # down
                    self.TBF[j] = np.random.geometric(1 / self.MTBF[j])
                else:
                    self.TBF[j] -= 1
            if self.W[j] == 1:
                if self.TTR[j] == 0:
                    self.W[j] = 0
                    self.ms[j] = 1  # up
                    self.TTR[j] = np.random.geometric(1 / self.MTTR[j])
                else:
                    self.TTR[j] -= 1

    def mp_has_nullPart(self):
        """Check if any machine has null part"""
        null_part = [0] * self.ptypes
        result = []
        for i in self.mp:
            if np.all(i == null_part):
                result.append(1)
            else:
                result.append(0)
        return True if np.sum(result) > 0 else False

    def select_action(self, machine_index):
        """Select random action for machine"""
        feasible_actions = []
        for i in self.actionList:
            if i[1] == machine_index:
                feasible_actions.append(i)
        return random.choice(feasible_actions)

    def machine_to_be_unloaded(self):
        """Find machine ready to be unloaded"""
        machine_to_be_unload = None
        indxs_mprogress = [i for i, j in enumerate(self.mprogress) if j == 0]
        indxs_Tr = [l for l, m in enumerate(self.Tr) if m == 0]
        
        for i in indxs_mprogress:
            for j in indxs_Tr:
                if i == j and self.processing[i] == False and self.mready[i] == False:
                    machine_to_be_unload = i

        return machine_to_be_unload

    def next_machine_to_be_unloaded(self):
        """Find next machine ready to be unloaded"""
        next_machine_to_be_unload = None
        for i in range(len(self.b)):  # Use actual buffer count
            if i < len(self.b) - 1:
                if self.next_buffer_has_space(i + 1) == True:
                    if (np.sum(self.b[i]) > 0 and self.processing[i + 1] == False and 
                        self.mready[i + 1] == False and self.mprogress[i + 1] == 0):
                        next_machine_to_be_unload = (i + 1)
                        break
                    else:
                        if self.next_buffer_has_space(0) == True:
                            if self.processing[0] == False and self.mready[0] == False and self.mprogress[0] == 0:
                                next_machine_to_be_unload = 0
                                break
                else:
                    if self.next_buffer_has_space(0) == True:
                        if self.processing[0] == False and self.mready[0] == False and self.mprogress[0] == 0:
                            next_machine_to_be_unload = 0
                            break
            elif np.sum(self.b[i]) > 0 and self.processing[i + 1] == False and self.mready[i + 1] == False and self.mprogress[i + 1] == 0:
                next_machine_to_be_unload = (i + 1)
                break

        return next_machine_to_be_unload

    def get_done(self):
        """Check if episode is done"""
        return False

    def step(self, actions):
        """Execute one environment step"""
        try:
            if not (isinstance(actions, list) and len(actions) == self.ng and
                    all(isinstance(action, tuple) and len(action) == 2 for action in actions)):
                raise ValueError(f"Actions must be a list of {self.ng} tuples.")

            [self.run_machine(k) for k in range(self.n)]
            actionList = self.get_alist()

            for action in actions:
                null_part_array = [0] * self.ptypes
                if any(np.array_equal(sublist, null_part_array) for sublist in self.mp):
                    part, machine = action
                    if np.all(self.mp[machine] == null_part_array):
                        self.get_W()
                        if self.W[machine] == 0:
                            self.run_gantry(action)
                            self.run_machine(machine)
                        else:
                            self.downtime[machine] += 1
                            self.total_downtime[machine] += 1
                    else:
                        if (self.mprogress[machine] == 0 and self.Tr[machine] == 0 and
                                not self.processing[machine] and self.n_wait[machine] == 1 and
                                not self.mready[machine]):
                            self.run_gantry(action)
                            self.run_machine(machine)
                else:
                    if (np.any(self.mprogress == 0) and np.any(self.Tr == 0) and
                            np.any(self.processing == False) and np.any(self.n_wait == 1) and
                            np.any(self.mready == False)):
                        part, machine = action
                        self.run_gantry(action)
                        self.run_machine(machine)

            return self.get_state(), self.get_reward(), self.get_done(), self.get_info()

        except ValueError as e:
            print(f"Error: {e}")
            return None, None, None, None
