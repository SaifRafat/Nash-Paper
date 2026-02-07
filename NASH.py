# Paper Configuration - 4 machines, 2 robots, 2 products
# Matches paper Section 7.1 and Table 3

import numpy as np
import random

# =============================================================================
# MACHINE CONFIGURATION
# =============================================================================
machines = [1, 2, 3, 4]           # Machine IDs in the FMS
n = len(machines)                 # Number of machines (4)

# =============================================================================
# BUFFER CONFIGURATION
# =============================================================================
b = np.array([[0, 0], [0, 0], [0, 0]]).tolist()  # Buffer levels (3 buffers × 2 product types)
B = np.array([15, 15, 15]).tolist()              # Buffer capacities (max units per buffer)

# =============================================================================
# PRODUCT CONFIGURATION
# =============================================================================
parts = np.array([[1, 0], [0, 1]])  # Part types (one-hot encoding: [Product1, Product2])
ptypes = len(parts)                 # Number of product types (2)
null_part = [0, 0]                  # Empty part indicator (no product)

# Operation sequences (flexible routing)
# 1 = operation required at this machine, 0 = skip this machine
p_sequence = np.array([
    [1, 0, 1, 1],  # Product 1: M1 -> skip M2 -> M3 -> M4
    [1, 1, 0, 1]   # Product 2: M1 -> M2 -> skip M3 -> M4
]).tolist()

# =============================================================================
# PROCESSING TIME PARAMETERS
# =============================================================================
Tp = np.array([4, 5, 4, 5]).tolist()  # Processing time per machine (minutes)
Tl = [2, 2, 2, 2]                     # Load time per machine (minutes)
Tu = [2, 2, 2, 2]                     # Unload time per machine (minutes)

# =============================================================================
# ROBOT (GANTRY) CONFIGURATION
# =============================================================================
ng = 2                                # Number of gantry robots (mobile robots)
gs = np.array([0, 0, 0, 0]).tolist() # Gantry state (0=idle, 1=active) per machine

# =============================================================================
# MACHINE RELIABILITY PARAMETERS
# =============================================================================
MTTR = np.array([20, 30, 25, 25]).tolist()  # Mean Time To Repair (minutes) per machine
MTBF = np.array([100, 120, 125, 150]).tolist()  # Mean Time Between Failures (minutes) per machine

# =============================================================================
# MACHINE STATE VARIABLES
# =============================================================================
ms = np.array([1, 1, 1, 1]).tolist()      # Machine state (1=operational, 0=down)
n_wait = np.array([0, 0, 0, 0]).tolist()  # Waiting state per machine (1=waiting, 0=not waiting)
n_SB = np.array([0, 0, 0, 0]).tolist()    # Starved/Blocked state per machine
mp = [[0, 0], [0, 0], [0, 0], [0, 0]]     # Machine parts (product on each machine)

# =============================================================================
# SIMULATION PARAMETERS
# =============================================================================
T = 1000                              # Total simulation time horizon (minutes)
t = 0                                 # Current time step

# =============================================================================
# MARKET DEMAND (Table 3 from paper)
# =============================================================================
D = np.array([50, 70]).tolist()       # Market demand per product type (units per week)
s_criticalIndx = 3                    # Critical machine index (slowest/bottleneck)

# =============================================================================
# COST PARAMETERS (Equations 9-11 from paper)
# =============================================================================
omega_d = np.array([1.0, 1.0]).tolist()  # ζ_d: Delay cost rate (underproduction penalty)
omega_s = np.array([0.5, 0.5]).tolist()  # ζ_s: Surfeit cost rate (overproduction penalty)


