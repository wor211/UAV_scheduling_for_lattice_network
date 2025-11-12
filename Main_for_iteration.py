# -*- coding: utf-8 -*-
"""
Created on Fri Oct 24 09:43:28 2025

@author: user
"""

# -*- coding: utf-8 -*-

import numpy as np
from gurobipy import Model, GRB, quicksum
import matplotlib.pyplot as plt
import Step_window_align as winalign
import Step_flow_optimization as flopt
# import Step_slotnumber_optimize as slotno
from collections import defaultdict
import random
import re
from collections import deque
import time
import itertools
import bisect
import os
import winsound


def coord_and_path_generation(n, m,latt_type):
    coord = {}
    path_len = {}

    # 교차로 좌표 생성
    for i in range(n):
        for j in range(m):
            y = 500 * (m + 1) - i * 500 + 300 * (np.random.rand() - 0.5)*latt_type
            x = j * 400 + 200 * (np.random.rand() - 0.5)*latt_type
            coord[f"{i+1}_{j+1}"] = np.array([x, y])

    # f_R_i (i 고정, j 증가) 경로 길이
    for i in range(n):
        path_len[f"f_R_{i+1}"] = sum(
            np.linalg.norm(coord[f"{i+1}_{j+1}"] - coord[f"{i+1}_{j}"])
            for j in range(1, m)
        )

    # f_D_j (j 고정, i 증가) 경로 길이
    for j in range(m):
        path_len[f"f_D_{j+1}"] = sum(
            np.linalg.norm(np.array(coord[f"{i+1}_{j+1}"] - coord[f"{i}_{j+1}"]))
            for i in range(1, n)
        )

    return coord, path_len

def edge_traveltime(coord, path_length,n,m, v_o):
    # speed for path length is calculated based on the length
    # each edge's travel time is computed by length of each edge divided by the speed on the path
    c_coeff =1 # coeffecient for cost
    a={}
    b={}
    c={}
    for i in range(n):
        for j in range(1,m):
            a[(i,j)] = np.linalg.norm(np.array(coord[f"{i+1}_{j+1}"] - coord[f"{i+1}_{j}"]))/v_o
    for j in range(m):
        for i in range(1,n):
            b[(i,j)] = np.linalg.norm(np.array(coord[f"{i+1}_{j+1}"] - coord[f"{i}_{j+1}"]))/v_o

    for path, length in path_length.items():
        c[path] = c_coeff*length/v_o
        
    return a, b, c

def plot_coord(coord,depot, customer):
    plt.figure(figsize=(8, 8))
    
    for k, (x, y) in coord.items():
        i,j = map(int, str(k).split("_"))
        plt.scatter(x, y, color='blue')
        plt.text(x + 10, y + 10, f'({i},{j})', fontsize=9)
        
    for (d), (x,y) in depot.items():
        plt.scatter(x,y, color = 'green')
        plt.text(x+10,y+10, f'({d})', fontsize =9)

    for (c), (x,y) in customer.items():
        plt.scatter(x,y, color = 'red')
        plt.text(x+10,y+10, f'({c})', fontsize =9)
    
    plt.title("Intersection and depot Coordinates")
    plt.xlabel("X position (meters)")
    plt.ylabel("Y position (meters)")
    plt.grid(True)
    plt.axis("equal")
    plt.show()



def plot_paths(depot_coord, customer_coord, paths_by_pair, path_waypoints, I_coord=None):
    """
    path_waypoints: {'fR1': [np.array([x,y]), ...], ...}
    I_coord: (optional) 교차점 좌표 딕셔너리, 점 찍기용
    """
    plt.figure(figsize=(8, 8))
    
        # Connect lines for each path between depot-customer
    for pair, paths in paths_by_pair.items():
        xd = [(depot_coord[pair[0]])[0]]
        yd = [(depot_coord[pair[0]])[1]]
        xc = [(customer_coord[pair[1]])[0]]
        yc = [(customer_coord[pair[1]])[1]]        
        for path in paths:
            xp = [p[0] for p in path_waypoints[path]]
            yp = [p[1] for p in path_waypoints[path]]
            xs = xd+xp+xc
            ys = yd+yp+yc
            plt.plot(xs, ys, marker='o', label=path)
            
            # on the last edge in a path
            plt.text((xs[-2]+xs[-3])/2, (ys[-2]+ys[-3])/2, path, fontsize=9, color='black')
            #depot labeling
            plt.text(xs[0]+10, ys[0]+10, pair[0], fontsize=9, color='black')
            plt.text(xs[-1]+10, ys[-1]+10, pair[1], fontsize=9, color='black')
            
            
    # Coordinates of each intersections
    if I_coord is not None:
        for key, val in I_coord.items():
            key_formatted = f"$I_{{{key.replace('_', ',')}}}$"

            plt.scatter(val[0], val[1], c='gray', s=10)
            plt.text(val[0]+10, val[1]+10, key_formatted, fontsize=11, color='black')
        
    plt.xlabel("X position (meters)")
    plt.ylabel("Y position (meters)")



def arrival_times(rate,start_time,end_time,SIMULATION_DURATION,arr_type):
        """Arrival time generation through poisson process"""
        arrival_times = np.array([])
        current_time = start_time

        while current_time < end_time and current_time < SIMULATION_DURATION:
            # Generate the next event interval according to a Poisson distribution
            if arr_type == 0:   # regular arrival
                interval = 1 / rate  
            else:               #random arrival
                interval = np.random.exponential(1 / rate)
            
            current_time += interval
            if current_time < end_time and current_time < SIMULATION_DURATION:
                arrival_times=np.append(arrival_times, round(current_time, 2))
        arrival_times = arrival_times[arrival_times>=0]
        return len(arrival_times), arrival_times



def pairs_in_path(KR_of_i,LD_of_j,pairs_by_path):
    for path_list,pair_list in pairs_by_path.items():
        if path_list[1] == 'R':
            KR_of_i[path_list] =  pairs_by_path[path_list]
        else:
            LD_of_j[path_list] =  pairs_by_path[path_list]
    return KR_of_i, LD_of_j


def order_expected(O_k, O_l, arrival_rate_by_pair,round_no,T,g, paths_by_pair, arr_type ):  #Estimate the order amount in advance
    for key1, round_rate in arrival_rate_by_pair.items():
        order_temp = arrival_rate_by_pair[key1]
        order_margin = (1+0.2*arr_type) #This variable is introduced to avoid infinite delay under random arrival due to arrival rate= departure rate
        if paths_by_pair[key1][0][1] == 'R':
            O_k[key1] = order_temp[round_no]*(T+g)*order_margin  #The order should be predicted over the interval T + g, rather than only over T.
        else:                                                    #During one round, the upper bound of departure slots represents the maximum possible number of slots within a time window of length T, excluding the buffer.
            O_l[key1] = order_temp[round_no]*(T+g)*order_margin
    return O_k, O_l

def slot_relative_position(no_slots):
    slot_assignments = {}
    
    for route, pair_dict in no_slots.items():
        # Generate a list of pairs to receive slots (only for values greater than 0)
        valid_pairs = []
        for pair, count in pair_dict.items():
            if count > 0:
                valid_pairs.append((pair, int(count)))  # Convert the number of slots to an integer
    
        # Convert to a queue structure (for Round Robin traversal)
        queues = {pair: deque([pair] * count) for pair, count in valid_pairs}
        
        slot_list = []
        slot_num = 1
        
        # Repeat until all queues are empty
        while any(queues.values()):
            for pair in list(queues.keys()):
                if queues[pair]:  # If there are still remaining slots
                    queues[pair].popleft()
                    slot_list.append((slot_num, pair))
                    slot_num += 1
        # Save the result
        slot_assignments[route] = slot_list
        
    return slot_assignments


def dep_time_slot(Relativ_slot, offset, abs_no, abs_time,T_s, departure_window):       
    for paths, slots in Relativ_slot.items():
        for slot, pair in slots:
            temp_no = slot
            temp_time = np.round((slot-1)*T_s + departure_window[pair][paths]+offset,3)
            if pair not in abs_time:
                abs_no[pair] = []
                abs_time[pair] = [] 
            abs_no[pair].append((temp_no,paths))
            abs_time[pair].append((temp_time, paths))
            # print(f" no  is {abs_no[pair]}")
            # print(f" abs time is{abs_time[pair]}")
            # print(f"arrival windiow is {arrival_window[pair]}")

###########Collision Detection and Animation


def simulate_positions(pair_match, path_waypoints, v_o, depot_coord, customer_coord, dt=0.5):
    """
    Calculate the positions of all UAVs over time
    pair_match: {pair: [(t_arr, t_dep, path_name), ...]}
    path_waypoints: {'fR1': [p1, p2, ...]}
    v_o: constant speed (m/s)
    dt: time step (seconds)
    """
    all_trajectories = []

    for pair, records in pair_match.items():
        for (t_arr, t_dep, path_name) in records:
            waypoints = path_waypoints[path_name]
            # The length of each interval
            dep_to_i_length = np.linalg.norm(waypoints[0]-depot_coord[pair[0]])
            i_to_cus_length = np.linalg.norm(waypoints[-1]-customer_coord[pair[1]])
            seg_lengths = []
            # depot to first intersection
            seg_lengths.append(dep_to_i_length)
            
            # Between intersections
            for i in range(len(waypoints) - 1):
                seg_lengths.append(np.linalg.norm(waypoints[i+1] - waypoints[i]))
            
            # Last intersection to customer
            seg_lengths.append(i_to_cus_length)
            
            total_length = sum(seg_lengths)
            total_time = total_length / v_o
            t_start = t_dep
            t_end = t_dep + total_time


            # Calculate positions over time based on cumulative travel distance
            t_points = np.arange(t_start, t_end, dt)
            positions = []
            
            nodes = [depot_coord[pair[0]]] + [wp for wp in waypoints] + [customer_coord[pair[1]]]  # All path nodes
            nodes = np.array(nodes)
            seg_vecs = nodes[1:] - nodes[:-1]  # Vectors of each segment
            
            cumlen = np.concatenate([[0.0], np.cumsum(seg_lengths)])
            
            for t in t_points:
                dist_traveled = (t - t_start) * v_o
                #Determine the segment index by finding the cumulative segment length that is less than the current traveled distance
                cur_idx = np.searchsorted(cumlen, dist_traveled, side='right') - 1
                cur_idx = max(0, min(cur_idx, len(seg_lengths) - 1))
            
                # Relative distance ratio within the segment (0–1)
                seg_dist = dist_traveled - cumlen[cur_idx]
                ratio = seg_dist / seg_lengths[cur_idx]
                ratio = np.clip(ratio, 0.0, 1.0)
            
                # Compute current position
                pos = nodes[cur_idx] + seg_vecs[cur_idx] * ratio
                positions.append((t, pos))


            # Calculate positions over time based on cumulative distance
            # t_points = np.arange(t_start, t_end, dt)
            # positions = []
            # dist_accum = 0
            # cur_idx = 0
            # for t in t_points:
            #     dist_traveled = (t - t_start) * v_o
            #     while cur_idx < len(seg_lengths)-1 and dist_traveled > sum(seg_lengths[:cur_idx+1]):
            #         cur_idx += 1
            #     # Ratio within the current segment
            #     if cur_idx >= len(waypoints)-1:
            #         pos = waypoints[-1]
            #     else:
            #         seg_start = waypoints[cur_idx]
            #         seg_end = waypoints[cur_idx+1]
            #         seg_len = seg_lengths[cur_idx]
            #         seg_dist = dist_traveled - sum(seg_lengths[:cur_idx])
            #         alpha = max(0, min(1, seg_dist / seg_len))
            #         pos = seg_start + alpha * (seg_end - seg_start)
            #     positions.append((t, pos))
            all_trajectories.append({
                'pair': pair,
                'path': path_name,
                't_start': t_start,
                't_end': t_end,
                'positions': positions
            })
    return all_trajectories



def detect_conflicts(trajectories, d_threshold=100):
    """
    Collision detection: check only potentially overlapping path pairs (candidate filtering)
    - fR_i vs fR_j (i != j): Skip
    - fD_i vs fD_j (i != j): Skip
    - fR_i vs fD_j or check only identical paths (e.g., fR_i vs fR_i, fD_j vs fD_j)
    """
    conflicts = []

    for tr1, tr2 in itertools.combinations(trajectories, 2):
        path1, path2 = tr1['path'], tr2['path']

        # candidate filtering
        # 1) fR_i vs fR_j (i != j) skip
        if path1.startswith("fR") and path2.startswith("fR") and path1 != path2:
            continue
        # 2) fD_i vs fD_j (i != j) skip
        if path1.startswith("fD") and path2.startswith("fD") and path1 != path2:
            continue
        # 3) Check only R vs D or identical paths (fR_i vs fD_j, fD_j vs fR_i, fR_i vs fR_i, fD_j vs fD_j)
        if not (path1.startswith("fR") and path2.startswith("fD") or
                path1.startswith("fD") and path2.startswith("fR") or
                path1 == path2):
            continue

        # Compare only time-overlapping intervals
        t_overlap_start = max(tr1['t_start'], tr2['t_start'])
        t_overlap_end = min(tr1['t_end'], tr2['t_end'])
        if t_overlap_start >= t_overlap_end:
            continue

        pos1 = np.array([p[1] for p in tr1['positions']])
        pos2 = np.array([p[1] for p in tr2['positions']])
        t1 = np.array([p[0] for p in tr1['positions']])
        t2 = np.array([p[0] for p in tr2['positions']])

        # Common time interval (sampled at 0.5-second intervals)
        t_common = np.arange(t_overlap_start, t_overlap_end, 0.5)

        for t in t_common:
            # Select the position at the closest time point
            idx1 = np.argmin(np.abs(t1 - t))
            idx2 = np.argmin(np.abs(t2 - t))
            time_diff = abs(t1[idx1] - t2[idx2])  # Actual time difference between the two samples

            # --- Add time difference condition ---
            if time_diff > 0.5:
                continue
            
            d = np.linalg.norm(pos1[idx1] - pos2[idx2])
            if d < d_threshold:
                conflicts.append({
                    'distance': round(d, 2),                    
                    'time': round(t, 2),
                    'pair1': tr1['pair'],
                    'pair2': tr2['pair'],
                    'path1': tr1['path'],
                    'path2': tr2['path'],
                    't1' : t1[idx1],
                    't2' : t2[idx2],
                    'pos1': pos1[idx1],
                    'pos2' : pos2[idx2]
                })
    return conflicts

    
def Algorithm(r_max,time_stable,latt_type, arr_type,arr_rate_min,arr_rate_max, conflict_check):    
    ######################## Basic network structure (line 380 - line 425) ########################
    n = 5   #  Intersections form nxm matrix
    m = 5   #
    T_s = 3 #sec. Slot time length
    v_o = 30 #vehicle speed. m/s
    
    
    I_coord, path_lengths = coord_and_path_generation(n, m, latt_type)
    a,b,c = edge_traveltime(I_coord, path_lengths,n,m, v_o)
    
    paths_by_pair= {("D1","C1"): ['fR1', 'fR2'],
                    ("D1","C2"): ['fR2'],
                    ("D2","C1"): ['fR2'],
                    ("D2","C2"): ['fR2','fR3','fR4'],
                    ("D3","C2"): ['fR4','fR5'],
                    ("D4","C3"): ['fD1', 'fD2'],
                    ("D4","C4"): ['fD2'],
                    ("D5","C3"): ['fD2'],
                    ("D5","C4"): ['fD2','fD3','fD4'],
                    ("D6","C4"): ['fD4','fD5']                
                    }
    
    pairs_by_path = defaultdict(list)
    
    for pair, path_list in paths_by_pair.items():
        for path in path_list:
            pairs_by_path[path].append(pair)
    
    # Path length print
    for path, length in path_lengths.items():
        print(f"{path}: {length:.2f} meters")
    
    depot_coord = {'D1': (I_coord["1_1"]+I_coord["2_1"])/2 + ([-500,0]),
               'D2': (I_coord["2_1"]+I_coord["3_1"]+I_coord["4_1"])/3 + [-500,0],
               'D3': (I_coord["4_1"]+I_coord["5_1"])/2 + [-500,0],
               'D4': (I_coord["1_1"]+I_coord["1_2"])/2 + [0,500],
               'D5': (I_coord["1_2"]+I_coord["1_3"]+I_coord["1_4"])/3 + [0,500],
               'D6': (I_coord["1_4"]+I_coord["1_5"])/2 + [0,500]        
                    }    
    
    customer_coord = {'C1': (I_coord["1_5"]+I_coord["2_5"])/2 + ([500,0]),
               'C2': (I_coord["3_5"]+I_coord["4_5"]+I_coord["5_5"])/3 + [500,0],
               'C3': (I_coord["5_1"]+I_coord["5_2"])/2 + [0,-500],
               'C4': (I_coord["5_3"]+I_coord["5_4"]+I_coord["5_4"])/3 + [0,-500],
     }
    
    ############## Coordinates of pathwaypoints for each path(line 426 -434) #########################
    
    path_waypoints = {}
    
    for i in range(1, n + 1):  
        path_waypoints[f"fR{i}"] = [I_coord[f"{i}_{k}"] for k in range(1, m + 1)]
    for j in range(1, m + 1):  
        path_waypoints[f"fD{j}"] = [I_coord[f"{k}_{j}"] for k in range(1, m + 1)]
      
    ################################ Step1: Window Alignment(line 435 - 447) ################################
    start = time.perf_counter()
    
    T_required = 20*T_s     # Set the minimal required window length as 20 time slots
    result = winalign.optimize_win_alignment(a,b,T_s,n,m )
    
    window_offset = result['ts']     
    g = result['delta1_bar'] 
    delta1_bar = result['delta1_bar'] 
    delta2_bar = result['delta2_bar'] 
    T = max(int(np.ceil(result['T']/T_s))*T_s, (T_required))
    delta_min = min(delta1_bar, delta2_bar)
    
    #########Setup the definition of arrival window, departur window, cost matrix (cost for each paths)   (line 448 - 578)
    I_edge =defaultdict(list)           #  the first (i.e., edge) intersection on the paths connecting a depot and customer
    for pair, path_list in paths_by_pair.items():
        for path in path_list:
            match = re.match(r'f([RD])(\d+)',path)
            if match:
                direction, num_str= match.groups()
                # num = int(num_str) -1
                num = int(num_str)         
                if direction == 'R':
                    first_int = f"{num}_1_R_{num}"
                else:
                    first_int = f"1_{num}_D_{num}"
            I_edge[pair].append(first_int)
    
    # The arrival window serves as the time interval within which arrivals are defined for each round.
    # Each depot-customer pair can include multiple paths. Based on the time windows defined at each intersection,
    # we determine the arrival window by subtracting the travel time from the intersection’s time window.
    # Among these values, the minimum one is chosen as the arrival window for the depot-customer pair.
    # When generating arrival times according to the arrival rate, this duration defines the time range in which arrivals occur.

    arrival_window_temp = {}
    arrival_window ={}
    for pair, windows in I_edge.items():
        offsets = [window_offset[win] for win in windows if win in window_offset]
        traveltime_d_to_i =[]
        for win in windows:
            i_coord = I_coord["_".join(win.split("_")[0:2])]
            d_index = pair[0]
            traveltime_d_to_i.append(np.linalg.norm(i_coord - depot_coord[d_index])/v_o)
            path_index = 'f' + "".join(win.split("_")[2:4])
        arrival_window_temp[pair] = np.array(offsets) - np.array(traveltime_d_to_i)      
        arrival_window[pair] = np.min(arrival_window_temp[pair])
        
    #Distance equations from depot to intersection and from intersection to customer
    
    dist_d_to_i ={}
    dist_c_to_i ={}
    for pair,paths in paths_by_pair.items():
        dist_temp_c ={}
        dist_temp_d ={}
        for path in paths:
            d_index = pair[0]
            c_index = pair[1]
            dist_temp_d[path]=(np.linalg.norm(path_waypoints[path][0] - depot_coord[d_index]))        
            dist_temp_c[path]=(np.linalg.norm(path_waypoints[path][-1] - customer_coord[c_index]))
        dist_d_to_i[pair] = dist_temp_d
        dist_c_to_i[pair] = dist_temp_c
    
    
    # Departure window: The time window assigned to each path connected to a given depot-customer pair.
    # The departure window differs across paths, even if they belong to the same depot-customer pair.
    # **The arrival window, however, is the same for all those paths.
    # The departure time window is obtained by shifting the time window at each intersection by the travel time to that intersection.
        
    departure_window =defaultdict(dict)
    for pair, windows in I_edge.items():
        for win in windows:
            i_coord_dep = I_coord["_".join(win.split("_")[0:2])]
            travel_time_d_to_i_dep = (np.linalg.norm(i_coord_dep - depot_coord[pair[0]]))/v_o
            path_index = 'f' + "".join(win.split("_")[2:4])
            departure_window[pair][path_index] = window_offset[win]-travel_time_d_to_i_dep
    
                      
    # Arrival time geneartion is based on the arrival rate. 
    # All arrival times are pre-generated in advance, but the scheduler is assumed not to know them beforehand.
    # During actual scheduling, the scheduler does not have prior knowledge of the arrival times.
    # When the corresponding time actually occurs, each depot matches the arrival time with the available slot.
    arrival_time_by_pair = defaultdict(list)    # Arrival time at the depot for each depot-customer pair
    arrival_rate_by_pair = defaultdict(dict)    # Arrival rate to the depot for each depot-customer pair
    dep_time_slot_entire = defaultdict(dict)    # All departure slots for each depot-customer pair (not actual departure times, but assigned slots)
    for r in range(r_max):
        for pair in paths_by_pair:
            arrival_rate_by_pair[pair][r] = round(random.uniform(arr_rate_min,arr_rate_min),2)
            no_arr,t_arr = arrival_times(arrival_rate_by_pair[pair][r],\
                                    arrival_window[pair]+r*T,arrival_window[pair]+(r+1)*T, r_max*T,arr_type )
            arrival_time_by_pair[pair].append(np.round(t_arr,2))        
    
    
    cost_matrix = {}    # cost for each path 
    power_coefficient=1 # cost를 에너지 소모로 전환할 때, 거리와 에너지 간의 비율을 적용. Illustrative Ex를 위해 도입
    for path_list, pair_list in pairs_by_path.items():
        cost_temp ={}
        for pair in pair_list:
            path_index = "_".join(path_list)
            cost_temp[pair] = (dist_d_to_i[pair][path_list] + path_lengths[path_index] +dist_c_to_i[pair][path_list])*power_coefficient 
        cost_matrix[path_list] = cost_temp
    
    ##### cost_matrix의 cost불러오기####
    
    c_R = {}    #cost for each Rightward direction paths
    c_D = {}    ##cost for each Downward direction paths
    C_R = {}    #Capacity
    C_D = {}
    for path_list, pair_list in cost_matrix.items():
            if path_list[1] == 'R':
                c_R[path_list] = cost_matrix[path_list]
                # C_R[path_list] = 1/T_s 
            else:
                c_D[path_list] = cost_matrix[path_list]
                # C_D[path_list] = 1/T_s
                
    KR_of_i, LD_of_j = pairs_in_path({}, {}, pairs_by_path )    
    
    C = 1/T_s
    C_R = 1/T_s
    C_D = 1/T_s
    N_R = {}
    N_D ={}
    N_R_ub = {}
    N_D_ub ={}
    cost ={}
    Departure_Slots ={}     #전체 타임슬롯
    pair_match = defaultdict(list)
    arrival_unmatched_dict = defaultdict(list)
    departure_unmatched_dict = defaultdict(list)
    # delta_min =0
    
    
    total_cost_pre =0         #The total sum of the objective function values obtained from step 2, summed over all rounds.
    total_cost_scheduled = 0  #The total sum of the cost obtained from step 4, summed over all rounds.
    
    ############################## Step2-Step4(line 570-XXX): Compute at each round #################################
    
    # 1. Arrival time generation: For the arrival time, first define the arrival window and then assign the arrival rate for each round.
    #    Within each round’s arrival window, generate arrival times based on either a Poisson distribution or a regular arrival rate.
    # 2. The arrival window is defined as the time obtained by subtracting the travel time from the depot to each path’s first intersection from the window offset of that path.
    #    In other words, among all such paths belonging to a given depot-customer pair, the smallest of these values is chosen as the arrival window for that pair.
    #    To compute this, calculate (offset at the first intersection – travel time between the depot and that intersection)
    #    for each path, and assign the minimum value as the arrival window of the depot-customer pair.
                              
    # Create arrival times as a dictionary and keep appending them for each round.
    # ==> Arrivals are generated for each round and continuously appended,
    # while departures are mapped to the corresponding arrival times.
    # ==> When generating arrivals, there is no need to handle them as a queue;
    # simply generate them, and then remove any arrivals with negative time values.
    
    for r in range (r_max):
    #Step 2(line 586-605)
    # We may evaluate O_k(r) and O_l(r) one of the three methods, which are the expected arrival number of orders for each round. 
    # O_k is for rightward paths, O_l is for downward paths
    # O_k and O_l is for each depot-customer pair not for each path
    #   method1: Arrival Rate for round rx T
    #   method2: Arrival Rate for round r x T + unmatched orders from the previous round
    #   method3: Perform scheduling with sufficient delay after the arrivals, and determine the scheduling based on the number of arrivals observed in each round.
    # We choose method 1
        O_k = {}
        O_l = {}     
        O_k, O_l = order_expected(O_k, O_l, arrival_rate_by_pair, r, T,g,paths_by_pair, arr_type)    
        sol = flopt.optimize_slot_alignment(KR_of_i, LD_of_j, c_R, c_D, C_R, C_D,O_k, O_l, delta_min, C, T ) #destination port의 capacity는 그냥 무한하다고 가정. 즉, (6)-(7)은 무시
        N_R[r] = sol["N_R"]
        N_D[r] = sol["N_D"]
        cost[r] = sol["obj"]
        N_R_ub[r] = sol["N_R_ub"]
        N_D_ub[r] = sol["N_D_ub"]
        N_R_cur = N_R[r]
        N_D_cur = N_D[r]
        total_cost_pre = total_cost_pre + cost[r]
    # Step3
    # 1) For each round, generate the start time of the departure window at the depot.
        arrival_window_round = {}
        for pair, initial in arrival_window.items():
            arrival_window_round[pair] = arrival_window[pair] + (r-1)*T
    # 2) For each route, assign the relative position of each slot for each depot in a round-robin manner.
    #    This is performed for both NR and ND.  
        Relative_slot_R = slot_relative_position(N_R_cur)   #Relative positions of slots within the window on the rightward path
        Relative_slot_D = slot_relative_position(N_D_cur)   #Relative positions of slots within the window on the downward path
    
    # 3)  # Determine each pair's departure slot time and path by adding the predefined relative position to the start time of each departure window.
          # This process should not be limited to a specific round, since we need to keep track of all rounds' time slots.
          # Therefore, create a complete set of time slots that includes all rounds, while distinguishing them so that the slots for each round can be identified.
          # Use the depot-customer pair as the key, and within it, use a nested dictionary where each path is a key and the corresponding departure times are stored as values.

        dep_slot_no_cur = {}
        dep_slot_time_cur = {}                  
        buf = np.minimum(delta1_bar,delta2_bar)
        round_time = r*(T+g) + time_stable # The variable is introduced for implementation. Which defines the initial time of each round on the traffic network
        
        if delta1_bar >delta2_bar:
            offset_R = N_D_ub[r]*T_s + buf +round_time
            offset_D = 0 +round_time      
        else:
            offset_R = 0 +round_time   #Starting point of the initial R slot within the window
            offset_D = N_R_ub[r]*T_s + buf +round_time   #Starting point of the initial D slot within the window
            
        dep_time_slot(Relative_slot_R, offset_R, dep_slot_no_cur, dep_slot_time_cur,T_s, departure_window)       # offset_R represents the offset of the first R-direction slot, excluding the position-related offset from its absolute time.  It reflects both the round time (x(T+g)) and the buffer time.

        dep_time_slot(Relative_slot_D, offset_D, dep_slot_no_cur, dep_slot_time_cur,T_s, departure_window)      # offset_D represents the offset of the first D-direction slot, ...
        
        print(f"current round's departure slots are {dep_slot_time_cur}")
        
        dep_time_slot_entire[r] = dep_slot_time_cur #This is the complete set of departure time slots
    
    
    # Step4
    # This process matches the assigned slots with the actual arrivals.
    # Matched arrivals are removed from the dictionary in a FIFO manner.
    # The final output is in the form of (depot, customer): {arrival_time, dep_time, path}.
    # The matching is performed in every round, and any unmatched arrivals
    # will participate again in the matching process in the next round.
    
   
    
    
        for pair, arr_list in arrival_time_by_pair.items():
            # 4-1) Reflect only new arrivals in this round
            new_arrivals = arr_list[r] if r < len(arr_list) else np.array([])
            if new_arrivals.size > 0:
                new_arrivals = np.sort(new_arrivals).tolist()
            else:
                new_arrivals = []
    
            # 4-2) Merge unmatched arrivals from the previous round
            if arrival_unmatched_dict[pair]:
                prev_unmatched_arr = list(np.concatenate(arrival_unmatched_dict[pair]))
            else:
                prev_unmatched_arr = []
    
            arrivals = sorted(prev_unmatched_arr + new_arrivals)
    
            # 4-3)Combine current round departures with unmatched departures from the previous round
            dep_all = []
            current_dep = dep_time_slot_entire[r].get(pair, [])
            if current_dep:
                dep_all.extend(current_dep)
    
            if departure_unmatched_dict[pair]:
                # [[(t, path), ...], ...] -> 평탄화
                for chunk in departure_unmatched_dict[pair]:
                    dep_all.extend(chunk)
    
            dep_all.sort(key=lambda x: x[0])         # (time, path)
            dep_times = [t for (t, _) in dep_all]    # For binary search
            dep_recs  = dep_all[:]                   # shallow copy
    
            # 4-4) FIFO Matching (Find the first departure greater than arr_time using bisect)
            i = 0
            used_dep_idx = set()
    
            while i < len(arrivals) and len(used_dep_idx) < len(dep_recs):
                arr_time = arrivals[i]
                j = bisect.bisect_right(dep_times, arr_time)
    
                # Skip departure indices that have already been used
                while j < len(dep_recs) and j in used_dep_idx:
                    j += 1
    
                if j >= len(dep_recs):
                    break  # No valid departures remaining
    
                dep_time, path = dep_recs[j]
                pair_match[pair].append((
                    round(float(arr_time), 2),
                    round(float(dep_time), 2),
                    path
                ))
                used_dep_idx.add(j)
                i += 1
    
            # 4-5) unmatched carry-over update
            # unmatched arrivals
            arrival_unmatched_dict[pair] = [np.array(arrivals[i:])] if i < len(arrivals) else []
    
            # unmatched departures
            if len(used_dep_idx) < len(dep_recs):
                dep_left = [dep_recs[k] for k in range(len(dep_recs)) if k not in used_dep_idx]
                departure_unmatched_dict[pair] = [dep_left]
            else:
                departure_unmatched_dict[pair] = []
    
    end = time.perf_counter()

    ############### From here, codes for simulation result extraction, conlfict check, plotting############
    # Step 5 Check Performance
    
    no_arrivals = []
    for pair, arr_list in arrival_time_by_pair.items():
        arrivals = np.concatenate([a for a in arr_list if a.size > 0]) if any(a.size > 0 for a in arr_list) else np.array([])
        no_arrivals.append(arrivals)
    no_arrivals = len(list(itertools.chain.from_iterable(no_arrivals)))
    
    # unmatched arrivals
    no_unmatched_arrivals = []
    for pair, arr_list in arrival_unmatched_dict.items():
        valid_arrays = [a for a in arr_list if isinstance(a, np.ndarray) and a.size > 0]
        if len(valid_arrays) == 0:
            continue
        unmatched_arrivals = np.concatenate(valid_arrays)
        no_unmatched_arrivals.append(unmatched_arrivals)
    no_unmatched_arrivals = len(list(itertools.chain.from_iterable(no_unmatched_arrivals)))
    
    # slots
    no_slots = 0
    for r in dep_time_slot_entire.values():
        for v in r.values():
            no_slots += len(v)
    
    # unmatched slots
    no_unmatched_slots = 0
    for r in departure_unmatched_dict.values():
        if len(r) > 0 and isinstance(r[0], list):
            no_unmatched_slots += len(r[0])
                    
    
    delay_vec = []
    for pair,v in pair_match.items():
        for i in range(len(v)):
            delay_vec.append((v[i][1]-v[i][0]))
    delay_mean = np.mean(delay_vec)
    delay_std = np.std(delay_vec)
    delay_worst = max(delay_vec)
    delay_min = min(delay_vec)
    
    
    # COST AFTER SCHEDULING
    for pairs, schedule in pair_match.items():
        for i in range(len(schedule)):
            path = schedule[i][2]
            cost_temp = cost_matrix[path][pairs]
            total_cost_scheduled = total_cost_scheduled+cost_temp
    
    execution_time = end - start
    print()
    print(f"Execution time: {execution_time:.3f} seconds")
    
    print()
    print(f"total number of arrival : {no_arrivals}")
    
    print()
    print(f"unmatched number of arrival : {no_unmatched_arrivals}")
    
    print()
    print(f"total number of slots : {no_slots}")
    
    print()
    print(f"unmatched number of slots : {no_unmatched_slots}")
    
    print()
    print(f"average delay is {delay_mean}, standard deviation is {delay_std},\
          worst delay is {delay_worst}, minimum delay is {delay_min}")
    
    print()
    print(f"Total cost before matching is {total_cost_pre} and Total cost after matching is {total_cost_scheduled} ")
    
     
    # Step 6: Conflict simulation
    trajectories = simulate_positions(pair_match, path_waypoints,v_o, depot_coord, customer_coord, dt=0.1)
    if conflict_check == 1:
        print("\n--- Running Conflict Simulation ---")
        d_threshold =87
        
        conflicts = detect_conflicts(trajectories, d_threshold)
        
        print(f"total number of conflicts: {len(conflicts)}")
        
        conflict_dist_min =d_threshold
        conflict_pos = []
        conflict_dist =[]
        for i in range(len(conflicts)):
            if conflicts[i]['distance'] < conflict_dist_min:
                conflict_dist_min = conflicts[i]['distance']
                conflict_pos.append({
                    'p1': conflicts[i]['pos1'],
                    'p2': conflicts[i]['pos2']})
                conflict_dist.append(conflicts[i]['distance'])
                
        conflicts_sorted = sorted(conflicts, key=lambda x: x['distance'])
    else:
        conflict_dist_min = -1000 
    
    
    plot_paths(depot_coord, customer_coord, paths_by_pair, path_waypoints, I_coord)
    
    # for _ in range(2):
    #     winsound.Beep(1000, 500)
    
    
    return no_arrivals, no_unmatched_arrivals, delay_mean, delay_worst,\
        total_cost_pre, total_cost_scheduled, execution_time, conflict_dist_min, pair_match
    
    
    
    # from matplotlib.animation import FuncAnimation
    
    # def animate_trajectories(trajectories, d_threshold=100, dt=0.5):
    #     t_min = min(tr['t_start'] for tr in trajectories)
    #     t_max = max(tr['t_end'] for tr in trajectories)
    #     t_range = np.arange(t_min, t_max, dt)
    
    #     plt.ion()  # interactive mode on
    #     fig, ax = plt.subplots(figsize=(8, 8))
    #     ax.set_title("UAV Trajectory Simulation with Collision Detection")
    #     ax.set_xlabel("X position (m)")
    #     ax.set_ylabel("Y position (m)")
    #     ax.grid(True)
    #     ax.axis("equal")
    
    #     ax.set_xlim(-1000, 4000)  # Xaxis range(m)
    #     ax.set_ylim(-1000, 4000)  # Yaxis range(m)
    
    #     colors = plt.cm.jet(np.linspace(0, 1, len(trajectories)))
    #     scatters = []
    #     for i, tr in enumerate(trajectories):
    #         sc, = ax.plot([], [], 'o', color=colors[i], label=f"{tr['pair'][0]}→{tr['pair'][1]}")
    #         scatters.append(sc)
    
    #     conflict_dots, = ax.plot([], [], 'ro', markersize=5)
    #     ax.legend(fontsize=8, loc='upper right')
    
    #     def update(frame_t):
    #         x_conflict, y_conflict = [], []
    
    #         for i, tr in enumerate(trajectories):
    #             t_list = np.array([p[0] for p in tr['positions']])
    #             pos_list = np.array([p[1] for p in tr['positions']])
    #             if len(pos_list) == 0:
    #                 continue
    #             idx = np.argmin(np.abs(t_list - frame_t))
    #             scatters[i].set_data(pos_list[idx, 0], pos_list[idx, 1])
    
    #         # Detect conflict
    #         for t1, tr1 in enumerate(trajectories):
    #             for t2, tr2 in enumerate(trajectories):
    #                 if t2 <= t1:
    #                     continue
    #                 if not (tr1['t_start'] <= frame_t <= tr1['t_end'] and tr2['t_start'] <= frame_t <= tr2['t_end']):
    #                     continue
    #                 tt1 = np.array([p[0] for p in tr1['positions']])
    #                 tt2 = np.array([p[0] for p in tr2['positions']])
    #                 pos1 = np.array([p[1] for p in tr1['positions']])
    #                 pos2 = np.array([p[1] for p in tr2['positions']])
    #                 idx1 = np.argmin(np.abs(tt1 - frame_t))
    #                 idx2 = np.argmin(np.abs(tt2 - frame_t))
    #                 d = np.linalg.norm(pos1[idx1] - pos2[idx2])
    #                 if d < d_threshold:
    #                     mid = (pos1[idx1] + pos2[idx2]) / 2
    #                     x_conflict.append(mid[0])
    #                     y_conflict.append(mid[1])
    
    #         conflict_dots.set_data(x_conflict, y_conflict)
    #         return scatters + [conflict_dots]
    
    #     # Spyder 호환: blit=False, repeat=True
    #     anim = FuncAnimation(fig, update, frames=t_range, interval=100, blit=False, repeat=True)
    #     plt.show(block=True)
    #     return anim
    
      
    # print("\n--- Running animated simulation ---")
    # trajectories = simulate_positions(pair_match, path_waypoints, v_o, dt=0.5)
    # animate_trajectories(trajectories, d_threshold=100, dt=0.5)
    

    
    
    # plot_coord(I_coord,depot_coord,customer_coord)
    
    # ##############meter Convert unit coordinates to latitude and longitude for use in BlueSky #########
    
    # BASE_LAT = 29.7604
    # BASE_LON = -95.3698
    
    # def to_latlon_simple(x_m: float, y_m: float, base_lat: float = BASE_LAT, base_lon: float = BASE_LON):
    #     """Simple conversion following BlueSky’s internal model (spherical Earth with local tangent plane)."""
    #     lat = base_lat + (y_m / 111_000.0)
    #     lon = base_lon + (x_m / (111_000.0 * np.cos(np.radians(base_lat))))
    #     return round(float(lat), 6), round(float(lon), 6)
    
    
    # def convert_coord_dict_to_latlon(coord_m_dict: dict, base_lat=BASE_LAT, base_lon=BASE_LON):
    #     """
    #     coord_m_dict: {"1_1": np.array([x, y]), ...} 
    #     return: {"1_1": (lat, lon), ...}
    #     """
    #     out = {}
    #     for k, xy in coord_m_dict.items():
    #         x, y = float(xy[0]), float(xy[1])
    #         out[k] = to_latlon_simple(x, y, base_lat, base_lon)
    #     return out
    
    # I_coord_latlon    = convert_coord_dict_to_latlon(I_coord)     # coordinate of intersections
    # depot_coord_latlon= {d: to_latlon_simple(float(x), float(y)) for d, (x,y) in depot_coord.items()}
    # customer_coord_latlon =  {c: to_latlon_simple(float(x), float(y)) for c, (x,y) in customer_coord.items()}
    
    # # ======================================================
    # # 1.  Automatically generate waypoints for each path
    # # ======================================================
    # path_waypoints = {}
    
    # # rightward path (fR)
    # for i in range(1, n + 1):
    #     path_waypoints[f"fR{i}"] = [I_coord[f"{i}_{k}"] for k in range(1, m + 1)]
    
    # # rightward path (fD)
    # for j in range(1, m + 1):
    #     path_waypoints[f"fD{j}"] = [I_coord[f"{i}_{j}"] for i in range(1, n + 1)]
    
    # path_waypoints_latlon = {}
    # for pname, pts in path_waypoints.items():
    #     path_waypoints_latlon[pname] = [to_latlon_simple(float(p[0]), float(p[1])) for p in pts]
        
        
    # # ===========================
    # # 2. BlueSky .scn file generation
    # # ===========================
    # scn_filename = "uav_scenario_with_conflict_and_color.scn"
    
    # with open(scn_filename, "w") as f:
    #     f.write("# ==================================================\n")
    #     f.write("#   BlueSky UAV Scheduling Simulation Scenario\n")
    #     f.write("#   Auto-generated by Hyunwook Jo's optimization\n")
    #     f.write("# ==================================================\n\n")
    
    #     # # Simulation settings
    #     # f.write("# --- Simulation Environment ---\n")
    #     # f.write("CREW CTL\n")                     # enable keyboard control
    #     # f.write("TIME 0\n")                       # start from time 0
    #     # f.write("DT 0.1\n")                       # simulation time step
    #     # f.write("SIMDT 0.1\n")                    # simulation time resolution
    #     # f.write("DETECTCONFLICTS ON\n")           # Activate automatic conflict detection 
    #     # f.write("SHOWCONFLICTS ON\n")             # Show conflict occurence
    #     # f.write("SEPARATION 50\n")                # separation threshold (meters)
    #     # f.write("ZOOM 0.5\n")                     # view zoom out
    #     # f.write("\n")
    #     f.write("00:00:00.00>TRAIL ON\n")
    #     f.write(f"00:00:00.00>PAN {BASE_LAT}, {BASE_LON}\n")
        
    #     acid_count = 1
    
    #     for pair, matches in pair_match.items():
    #         depot, customer = pair
    #         dep_x, dep_y = depot_coord_latlon[depot]
    #         arr_x, arr_y = customer_coord_latlon[customer]
    
    
    #         for (arr_time, dep_time, path_name) in matches:
    #             acid = f"UAV{acid_count:03d}"
    
    #             # # color for each path
    #             # if path_name.startswith("fR"):
    #             #     color = "BLUE"
    #             # elif path_name.startswith("fD"):
    #             #     color = "RED"
    #             # else:
    #             #     color = "WHITE"
    #             reach_time = dep_time +3000/30 # **************time at which reach to customer. need to modify **************
                
    #             dep_h = int(dep_time // 3600)
    #             dep_m = int((dep_time%3600)//60)
    #             dep_s = dep_time%60
                
    #             reach_h = int(reach_time // 3600)
    #             reach_m = int((reach_time%3600)//60)
    #             reach_s = reach_time%60
                
    #             t_create = f"{dep_h:02d}:{dep_m:02d}:{dep_s:05.2f}"
    #             t_reach = f"{reach_h:02d}:{reach_m:02d}:{reach_s:05.2f}"
                
    #             altitude = "FL100"
                
    #             # 1) generate UAVS
    #             f.write(f"# --- {pair} via {path_name} ---\n")
    #             f.write(f"{t_create}>CRE {acid}, B737, {dep_x:.6f},{dep_y:.6f}, 90, {altitude}, {v_o_knots:.6f}\n")
    
    #             f.write(f"{t_create}>ORIG, {acid},{dep_x:.6f},{dep_y:.6f}\n")
    #             f.write(f"{t_create}>DEST, {acid},{arr_x:.6f},{arr_y:.6f}\n")
    
    #             # 2) path waypoint addition
    #             if path_name in path_waypoints_latlon:
    #                 for wp in path_waypoints_latlon[path_name]:
    #                     f.write(f"{t_create}>ADDWPT {acid} {wp[0]:.6f},{wp[1]:.6f},{altitude}, {v_o_knots:.6f}\n")
    #                 # # Customer coordination addition
    #                 # f.write(f"{t_create}>ADDWPT {acid} {arr_x:.6f},{arr_y:.6f}\n")
    #             # else:
    #             #     f.write(f"{t_create}>sADDWPT {acid} {arr_x:.6f},{arr_y:.6f}\n")
    
    
    
    #             # 3) Remove UAVs after reachout to customer ***********need to modify***********
    #             # f.write(f"{t_reach}>DEL {acid} \n\n")
    
    #             acid_count += 1
    
    # print(f" BlueSky scenario file with colors and conflict detection created:\n{os.path.abspath(scn_filename)}")
    
