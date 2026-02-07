# WORKING Configuration - 4 machines, 2 robots, 2 products
# This gave 100% demand satisfaction in previous runs

import numpy as np
import random

machines = [1, 2, 3, 4]
n = len(machines)
b = np.array([[0, 0], [0, 0], [0, 0]]).tolist()
parts = np.array([[1, 0], [0, 1]])
ptypes = len(parts)
null_part= [0,0]

# FMS routing with flexibility
p_sequence = np.array([
    [1, 0, 1, 1],  # Product 1: M1 -> skip M2 -> M3 -> M4
    [1, 1, 0, 1]   # Product 2: M1 -> M2 -> skip M3 -> M4
]).tolist()

B = np.array([15, 15, 15]).tolist()
Tp = np.array([4, 5, 4, 5]).tolist()
ng = 2
MTTR = np.array([20, 30, 25, 25]).tolist()
MTBF = np.array([100, 120, 125, 150]).tolist()
ms = np.array([1, 1, 1, 1]).tolist()
gs = np.array([0, 0, 0, 0]).tolist()
n_wait = np.array([0, 0, 0, 0]).tolist()
n_SB = np.array([0, 0, 0, 0]).tolist()
T = 1000
t=0
mp=[[0,0],[0,0],[0,0],[0,0]]
D= np.array([50, 70]).tolist()
s_criticalIndx= 3
Tl= [2,2,2,2]
Tu= [2,2,2,2]
omega_d= np.array([1.0, 1.0]).tolist()
omega_s= np.array([0.5, 0.5]).tolist()






















# Parameters

import numpy as np
import random

machines = [1, 2, 3, 4, 5, 6]  # machines, it is just for downtime as it needs a list
n = len(machines)
# b = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 1]]).tolist()
b = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]).tolist()
# print(type(b))
# print(b)
parts = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])  #.tolist()
# print(type(parts))
ptypes = len(parts)
# print(type(ptypes))
null_part= [0,0,0]
# print(null_part)
# FMS operation sequences: each product has unique routing through machines
p_sequence = np.array([
    [1, 1, 0, 1, 1, 1],  # Product 1 routing
    [1, 1, 1, 0, 1, 1],  # Product 2 routing
    [1, 0, 1, 1, 1, 1]   # Product 3 routing
]).tolist() #[1, 0, 1, 1], [1, 1, 0, 1]
# print(type(p_sequence))
# Buffer capacity: Fixed at 15 units (paper Section 7.1)
B = np.array([15, 15, 15, 15, 15]).tolist()
# print(type(B))
# Processing times per machine (Table 2): S1=4, S2=5, S3=4, S4=5
Tp = np.array([4, 5, 4, 5, 4, 5]).tolist()
# print(type(Tp))
# Load and unload times: 2 mins each (paper Section 7.1: "loading and unloading time on each machine are constant and is equal to 2 mins")
# Tl= np.array([1,1,1,1])
# Tu= np.array([1,1,1,1])
ng = 3
# Mean Time To Repair (Table 2): S1=20, S2=30, S3=25, S4=25
MTTR = np.array([20, 30, 25, 25, 30, 25]).tolist()
# print(type(MTTR))
# Mean Time Between Failures (Table 2): S1=100, S2=120, S3=125, S4=150
MTBF = np.array([100, 120, 125, 150, 110, 130]).tolist()
# print(type(MTBF))
ms = np.array([1, 1, 1, 1, 1, 1]).tolist()  # either 0/1 machine on/off
# print(type(ms))
gs = np.array([0, 0, 0, 0, 0, 0]).tolist()  # either 0/1 depends on which machine it is assigned to
# print(type(gs))
n_wait = np.array([0, 0, 0, 0, 0, 0]).tolist()  # either 0/1 depends on if machine is waiting or not
# print(type(n_wait))
n_SB = np.array([0, 0, 0, 0, 0, 0]).tolist()  # either 0/1 depends on if machine is starved or blocked
# print(type(n_SB))
T = 1000
t=0
# mp = np.zeros([n, ptypes])  # part type on each machine
mp=[[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0]]
# print(type(mp))
# if any(np.array_equal(sublist, [0, 0, 0]) for sublist in mp):
#     print("yes")
# Market demand per episode (Table 3 - Weekly): Product 1=50, Product 2=70, Product 3=150
# Each episode simulates 3000 steps (one week: 5 days × 10 hrs/day × 60 min/hr)
# paper Section 7.1: "Each episode lasts for 3000-time steps (One week time with 5 days a week and 10 h a day) and each time step represents 1 min"
D= np.array([50, 70, 150]).tolist()  # Table 3: Weekly demand for each product type

s_criticalIndx= 3
# m=[[]]*n
# Load time: 2 mins per machine (paper Section 7.1)
Tl= [2,2,2,2,2,2]
# Unload time: 2 mins per machine (paper Section 7.1)
Tu= [2,2,2,2,2,2]

# Delay cost rates ζ_d (Equation 10): penalty for underproduction
# From paper: "the agent is punished when the production is less than the corresponding demand at time t"
omega_d= np.array([1.0, 1.0, 1.0]).tolist()  # Symmetric cost for all product types
# print(type(omega_d))

# Surfeit cost rates ζ_s (Equation 11): penalty for overproduction  
# From paper: "Similarly, the agent is rewarded when the demand is satisfied"
# Lower penalty for surpluses than delays (asymmetric design)
omega_s= np.array([0.5, 0.5, 0.5]).tolist()  # Lower than delay cost to favor meeting demand
# print(type(omega_s))
# if all(mp[0]==np.zeros(3)):
    # print('yes working')
# print(type(np.zeros([n,ptypes])))