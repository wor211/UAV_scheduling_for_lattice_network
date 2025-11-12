# -*- coding: utf-8 -*-
"""
Created on Tue Nov  4 17:36:36 2025

@author: user
"""

import Main_for_iteration
import matplotlib.pyplot as plt
import numpy as np
import math

def plot_curve(pair_match, type_of_arr):
    n_keys = len(pair_match)
    n_cols = 2  # Arrange plots on 2columns
    n_rows = math.ceil(n_keys / n_cols)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 3), sharex=True, sharey=True)
    axes = axes.flatten()  
    
    colors = plt.cm.tab10(np.linspace(0, 1, n_keys))
    
    for i, (key, records) in enumerate(pair_match.items()):
        ax = axes[i]
        # arrival/departure extraction
        arrival_times = sorted([arr for (arr, _, _) in records])
        departure_times = sorted([dep for (_, dep, _) in records])
        
        arrival_y = list(range(1, len(arrival_times) + 1))
        departure_y = list(range(1, len(departure_times) + 1))
        
        ax.plot(arrival_times, arrival_y, color=colors[i], linestyle='-', label='Arrival')
        ax.plot(departure_times, departure_y, color=colors[i], linestyle='--', label='Departure')
        
        ax.set_title(f'{key}', fontsize=10)
        ax.grid(True)
        ax.legend(fontsize=8)
    
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
        
    plt.tight_layout(rect=[0.03, 0.05, 1, 0.95])   
    fig.subplots_adjust(top=0.9, left=0.08, bottom=0.1)    
    fig.suptitle(f'Arrival and Departure Curves for Each (Depot, Customer) Pair for {type_of_arr}', fontsize=14)
    fig.text(0.5, 0.04, 'Time (s)', ha='center', fontsize=12)
    fig.text(0.04, 0.5, 'Cumulative Number of Orders', va='center', rotation='vertical', fontsize=12)
    
    plt.show()


no_statistics = 10   #total number of simulations

################################ This file is to extract result from simulation codes ##################

############hyper parameters#######################
r_max = 2                   # round number for each simulation
time_stable = 0             # Difference between the order arrival time window and UAV departure time window
latt_type = 0               # 0: regular lattice, 1: irregular lattice
arr_type = [0,1]            # 0: regular arrival, 1: random arrival
arr_rate_min = [0.06,0.04]  # minimum arrival rate for each round
arr_rate_max = [0.06,0.06]  # maximum arrival rate for each round
conflict_check = 0          # 1: conflict check on, 0: conflict check off

for a in range(len(arr_type)):
    avg_arrival = 0
    avg_unmatched_arrivals = 0
    avg_delay_mean = 0
    max_delay_worst = 0 
    avg_total_cost_pre = 0
    avg_total_cost_scheduled = 0
    max_execution_time = 0
    min_conflict_dist_min =1e9    
    for i in range(no_statistics):
        
        no_arrivals, no_unmatched_arrivals, delay_mean, delay_worst, total_cost_pre, total_cost_scheduled,\
            execution_time, conflict_dist_min,pair_match \
                = Main_for_iteration.Algorithm(r_max,time_stable,latt_type,arr_type[a],arr_rate_min[a],arr_rate_max[a],conflict_check)
        
        avg_arrival = avg_arrival+no_arrivals 
        avg_unmatched_arrivals = avg_unmatched_arrivals + no_unmatched_arrivals
        avg_delay_mean = avg_delay_mean + delay_mean
        max_delay_worst = delay_worst if max_delay_worst<delay_worst else max_delay_worst
        avg_total_cost_pre = avg_total_cost_pre+ total_cost_pre
        avg_total_cost_scheduled = avg_total_cost_scheduled+ total_cost_scheduled
        max_execution_time = execution_time if max_execution_time<execution_time else max_execution_time
        min_conflict_dist_min = conflict_dist_min if conflict_dist_min<min_conflict_dist_min else min_conflict_dist_min
    if arr_type[a] == 0:
        pair_match_reg = pair_match
    else:
        pair_match_rand = pair_match        
    
    avg_arrival = avg_arrival/no_statistics     # the average number of order arrivals from each simulation

    avg_unmatched_arrivals = avg_unmatched_arrivals/no_statistics  #the number of unscheduled orders among the arrived orders
    avg_delay_mean = avg_delay_mean/no_statistics  #the average value of the mean delay from each simulation
    avg_total_cost_pre = avg_total_cost_pre/no_statistics  #the average value of the cost from step2(flow optimization O, slot assignment X)
    avg_total_cost_scheduled = avg_total_cost_scheduled/no_statistics  #the average value of the cost from step4(flow optimization O, slot assignment O)
    
    
    print(f" average arrival is {avg_arrival}")
    print()
    
    print(f" average avg_unmatched_arrivals is {avg_unmatched_arrivals}")   
    print()
    
    print(f" average avg_total_cost_pre is {avg_total_cost_pre}")   
    print()
    
    print(f" average avg_total_cost_scheduled is {avg_total_cost_scheduled}")  
    print()
    
    print(f" average avg_delay_mean is {avg_delay_mean}")   
    print()
    
    print(f"Worst delay is {max_delay_worst}") 
    print()
    
    print(f"worst execution time is {max_execution_time}")
    print()
    
    print(f"worst distance between UAVs is {min_conflict_dist_min}")




if 'pair_match_reg' in locals():
    plot_curve(pair_match_reg,'regular arrival rate')   # plot figure for the case of the regular arrival rate
if 'pair_match_rand' in locals():
    plot_curve(pair_match_rand, 'random arrival rate')   # plot figure for the case of the regular arrival rate