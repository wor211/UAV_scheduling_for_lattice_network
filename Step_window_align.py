import numpy as np
from gurobipy import Model, GRB, quicksum

def optimize_win_alignment(a, b, T_s, n, m):
    model = Model("WindowAlignment")

    # Define variables
    T = model.addVar(lb=0, name="T")  # 1 round Time window length
    g = model.addVar(lb=0, name="g")  # Max gap
    tRi = {i: model.addVar(lb=0, name=f"tR_{i}") for i in range(n)}
    tDj = {j: model.addVar(lb=0, name=f"tD_{j}") for j in range(m)}
    ts = {}
    delta1 ={}
    delta2 ={}
    delta1_bar =0
    delta2_bar =0
    
    model.update()

    # Constraints
    for i in range(n):
        for j in range(m):
            sum_a = sum(a.get((i,l+1), 0) for l in range(j))
            sum_b = sum(b.get((k+1,j), 0) for k in range(i))

            model.addConstr(tDj[j] + sum_b + T <= tRi[i] + sum_a + (T + g), name=f"eq15_{i}_{j}")
            model.addConstr(tRi[i] + sum_a + T <= tDj[j] + sum_b + (T + g), name=f"eq16_{i}_{j}")
            model.addConstr(tRi[i] + sum_a <= tDj[j] + sum_b + T, name=f"eq18_{i}_{j}")
            model.addConstr(tDj[j] + sum_b <= tRi[i] + sum_a + T, name=f"eq19_{i}_{j}")

    model.addConstr(2 * T_s <= T, name="eq17")  # eq 17

    # objective function for each round
    model.setObjective(g, GRB.MINIMIZE)

    model.optimize()
    
    for i in range(n):
        for j in range(m):
            ts[f"{i+1}_{j+1}_R_{i+1}"] = tRi[i].X + sum(a.get((i,l+1), 0) for l in range(j))
            ts[f"{i+1}_{j+1}_D_{j+1}"] = tDj[j].X + sum(b.get((k+1,j), 0) for k in range(i))
            delta1[(i,j)] = ts[f"{i+1}_{j+1}_R_{i+1}"] - ts[f"{i+1}_{j+1}_D_{j+1}"]
            delta2[(i,j)] = - delta1[(i,j)]
    
    delta1_bar = max(max(delta1.values()),0)
    delta2_bar = max(max(delta2.values()),0)
    
    # Results
    result = {
        "T": T.X,
        "g": g.X,
        "tRi": {key: var.X for key, var in tRi.items()},
        "tDj": {key: var.X for key, var in tDj.items()},
        "ts": ts,
        "delta1" : delta1,
        "delta2" : delta2,
        "delta1_bar": delta1_bar,
        "delta2_bar": delta2_bar,
        
    }

    return result
