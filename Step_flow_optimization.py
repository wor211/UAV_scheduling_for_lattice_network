# -*- coding: utf-8 -*-
"""
Created on Thu Sep 18 18:53:44 2025

@author: user
"""

import numpy as np
import gurobipy as gp
from gurobipy import Model, GRB, quicksum
from collections import defaultdict


#def optimize_slot_alignment(c, C, T, delta_min, O_k, O_l,delta_min):
    
def optimize_slot_alignment(
    # the structure of network
    KR_of_i,        # number of pairs connected to path fRi
    LD_of_j,        # number of pairs connected to path fDj
    # Cost
    c_R,           # dict {(i,k): c_R[i,k]}
    c_D,           # dict {(j,l): c_D[j,l]}
    # Upper bound(eq 6, 7)'s per-pair capacity
    C_R,           # dict {(i,k): C_R[i,k]}. Currently, set it as infinity
    C_D,           # dict {(j,l): C_D[j,l]}. Currently, set it as infinity
    # Expected amount of orders to the depot-customer pair k, l
    O_k,           # dict {k: O_k(r)}   # Σ_i N_R[i,k] ≥ O_k
    O_l,           # dict {l: O_l(r)}   # Σ_j N_D[j,l] ≥ O_l
    delta_min,     # minimum window misalignment
    C,            #intersection's capacity
    T,            # time window length
    # common paramters
    integer=True,  # True==>integer(Z+), False=>continuous(R+)
    output=False,
):
    """
    Implements equations (2)–(9) with N_R(r), N_D(r) as optimization variables:

    Vars:
      N_R[i,k] ≥ 0, N_D[j,l] ≥ 0     
      N_R_var ≥ 0, N_D_var ≥ 0       

    Obj (2) + regularization:
      min Σ c_R[i,k] N_R[i,k] + Σ c_D[j,l] N_D[j,l] 

    S.t.
      (3) Σ_{i,k} N_R[i,k] + Σ_{j,l} N_D[j,l] ≤ C(T-delta_min)
      (4) ∀i: Σ_{k∈K(i)} N_R[i,k] ≤ N_R_var
      (5) ∀j: Σ_{l∈L(j)} N_D[j,l] ≤ N_D_var
      (6) ∀(i,k): 0 ≤ N_R[i,k] ≤ C_R[i,k]*(T-delta_min)
      (7) ∀(j,l): 0 ≤ N_D[j,l] ≤ C_D[j,l]*(T-delta_min)
      (8) ∀k: Σ_{i∈I(k)} N_R[i,k] ≥ O_k
      (9) ∀l: Σ_{j∈J(l)} N_D[j,l] ≥ O_l
    """

    vtype = GRB.INTEGER if integer else GRB.CONTINUOUS

    I = list(KR_of_i.keys())
    J = list(LD_of_j.keys())
    R_pairs = [(i, k) for i in I for k in KR_of_i[i]]
    D_pairs = [(j, l) for j in J for l in LD_of_j[j]]

    # variables introduced to implement (8), (9)
    I_of_k = defaultdict(list)
    for i in I:
        for k in KR_of_i[i]:
            I_of_k[k].append(i)

    J_of_l = defaultdict(list)
    for j in J:
        for l in LD_of_j[j]:
            J_of_l[l].append(j)

    m = gp.Model("slot_assignment_var_ubs")
    # m.setParam("OutputFlag", 1 if output else 0)
    #[i,k] element of N_R is N_{R,i,k(r)} of eq (4)-(7)
    #[j,l] element of N_D is N_{D,j,kl(r)} of eq (4)-(7)
    N_R = m.addVars(R_pairs, lb=0.0, vtype=vtype, name="N_R")
    N_D = m.addVars(D_pairs, lb=0.0, vtype=vtype, name="N_D")

    # upper bounds of (6), (7)
    for (i, k) in R_pairs:
        N_R[i, k].UB = C_R * (T-delta_min)
    for (j, l) in D_pairs:
        N_D[j, l].UB = C_D * (T-delta_min)
        
    # upper bound of eq (4)-(5) 
    #N_R_ub corresponds to N_R of eq(4)
    #N_D_ub corresponds to N_D of eq(5)    
    N_R_ub = m.addVar(lb=0.0, ub=C*(T-delta_min), vtype=vtype, name="N_R_ub")
    N_D_ub = m.addVar(lb=0.0, ub=C*(T-delta_min), vtype=vtype, name="N_D_ub")

    # eq (2) 
    obj = gp.quicksum(c_R[i][k] * N_R[i, k] for (i, k) in R_pairs) \
        + gp.quicksum(c_D[j][l] * N_D[j, l] for (j, l) in D_pairs)
        
    m.setObjective(obj, GRB.MINIMIZE)

    # # eq (3) 

    m.addConstr(N_R_ub+N_D_ub<=C*(T-delta_min), name = 'capacit_at_intersection')

    # eq(4) ∀i: Σ_k N_R[i,k] ≤ N_R_var
    for i in I:
        m.addConstr(gp.quicksum(N_R[i, k] for k in KR_of_i[i]) <= N_R_ub, name=f"cap_R[{i}]")

    # eq(5) ∀j: Σ_l N_D[j,l] ≤ N_D_var
    for j in J:
        m.addConstr(gp.quicksum(N_D[j, l] for l in LD_of_j[j]) <= N_D_ub, name=f"cap_D[{j}]")

    # eq(8) ∀k: Σ_i N_R[i,k] ≥ O_k
    for k, involved_i in I_of_k.items():
        if involved_i:  # k가 실제로 흐르는 i가 있을 때만
            m.addConstr(gp.quicksum(N_R[i, k] for i in involved_i) >= float(O_k.get(k, 0.0)),
                        name=f"demand_R_k[{k}]")

    # eq(9) ∀l: Σ_j N_D[j,l] ≥ O_l
    for l, involved_j in J_of_l.items():
        if involved_j:
            m.addConstr(gp.quicksum(N_D[j, l] for j in involved_j) >= float(O_l.get(l, 0.0)),
                        name=f"demand_D_l[{l}]")

    m.optimize()
    print("status:", m.Status, "solCount:", m.SolCount)
    
    if m.Status == GRB.INFEASIBLE:
        m.computeIIS()
        m.write("model.ilp")
        print("IIS written to model.ilp")

    
    sol = {
        "status": m.Status,
        "obj": None if m.Status != GRB.OPTIMAL else m.ObjVal,
        "N_R": {
            i: {k: N_R[i, k].X for k in KR_of_i[i]} for i in I
        } if m.Status == GRB.OPTIMAL else {},
        "N_D": {
            j: {l: N_D[j, l].X for l in LD_of_j[j]} for j in J
        } if m.Status == GRB.OPTIMAL else {},
        "N_R_ub": None if m.Status != GRB.OPTIMAL else N_R_ub.X,
        "N_D_ub": None if m.Status != GRB.OPTIMAL else N_D_ub.X,
    }    
    
    return sol