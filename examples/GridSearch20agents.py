import numpy as np
import networkx as nx
import os
from src.PSOBatched import PSOBatched
from src.AnalysisTools import *
from src.VisualizationTools import *
from mpl_toolkits.mplot3d import Axes3D

# Helper functions
def alter_coordinates(leader_number, agent_number, pos_gaussian, G):

    """
    Use the force-dependent algorithm for graph layout to cluster graph clusters in space and make the distance between nodes more uniform.
    Parameters:
    int leader_number - number of Trantor-like agents.
    int agent_number - number of non_Trantor-like agents.
    np.array(np.array(float)) pos_gaussian - positions of the non-Trantor-like agents drawn from a Gaussian.
    nx.Graph or nx.DiGraph - social graph of the agents.
    Returns:
    np.array(np.array(float)) pos_new - array of new positions of all the non_Trantor_like agents.
    """

    # Convert the matrix of positions into a disctionary of positions keyed by node number.
    pos_init = dict()

    for node in range(leader_number, leader_number + agent_number):
        pos_init[node] = tuple(pos_gaussian[node - leader_number])

    # Trantor's position.
    pos_init[0] = (0.0, 0.0, 0.0)

    # The spring algorithm uses a physics-based simulation to place neighbours near one another.
    pos_new = nx.spring_layout(G=G, # Graph
                            k=1, # Hook's constant between nodes
                            pos=pos_init, # Initial positions of the nodes.
                            fixed=[0], # Trantor is fixed.
                            scale = 1, # Scale of the edges.
                            center = (0,0,0), # Position where the graph will be centered
                            dim=3, # The simulation happens in 3D.
                            seed=1, # Random seed
                            method="force") # For |V|>=500 use "energy"

    # Covert the new positions from a dictionary into an matrix.
    pos_new = [value for key, value in pos_new.items()][leader_number:]
    pos_new=np.stack(pos_new)

    return pos_new

# Fixed Parameters
leader_number = 1
agent_number = 20
time_limit = 1000
list_seeds = list(range(1, 101))
pwd = os.getcwd()

rng = np.random.default_rng(seed = 1)
agent_velocities = rng.binomial(size=agent_number, n=1, p=0.5)
agent_velocities = agent_velocities + (agent_velocities - 1)

# Variable Parameters
dimension_axis = leader_number + agent_number

# Adjacency Matrices and Graphs
identity = np.identity(n=dimension_axis,
                       dtype="int32")

# Matrix of ones
matrix_ones = np.ones(shape=(dimension_axis, dimension_axis),
                   dtype="int32")
matrix_ones = matrix_ones - identity
G_ones = nx.from_numpy_array(A=matrix_ones)

# Matrix of zeroes
matrix_zeros = np.zeros(shape=(dimension_axis, dimension_axis),
                         dtype="int32")
G_zeros = nx.from_numpy_array(A=matrix_zeros)

# Matrix where Trantor influences all agents only
matrix_Trantor_only = np.zeros(shape=(dimension_axis, dimension_axis),
                               dtype="int32")

for entry in range(1,dimension_axis): # make the first row and column except for entry (0,0) a 1.
    np.put(a=matrix_Trantor_only,
        ind=[entry*dimension_axis, entry],
        v=1)
    
G_Trantor_only = nx.from_numpy_array(A=matrix_Trantor_only)

# Erdos-Reyni Matrix
matrix_ER = rng.binomial(n=1,
                        p=0.5,
                        size=(dimension_axis, dimension_axis))

for entry in range(1,dimension_axis): # make the first row and column except for entry (0,0) a 1.
    np.put(a=matrix_Trantor_only,
        ind=[entry*dimension_axis, entry],
        v=1)

matrix_ER -= identity # Remove any zeroes along the diagonal.
matrix_ER = np.clip(a=matrix_ER,
        a_min=0,
        a_max=1)

G_ER = nx.from_numpy_array(A=matrix_ER)

# Small World Matrix
G_SW = nx.barabasi_albert_graph(n=dimension_axis, # Number of nodes
                             m=2, # Degree of each node added to the network
                             seed=1) # Random seed for the construction.

for node in list(G_SW.nodes): # Connect all nodes to Trantor
    G_SW.add_edges_from([(0, node), (node, 0)])

matrix_SW = nx.adjacency_matrix(G=G_SW,
                                format='dense') # Convert the graph into a np.array adjacency matrix

matrix_SW -= identity # Remove any zero entries along the diagonal
matrix_SW = np.clip(a=matrix_SW,
        a_min=0,
        a_max=1)

# Dictionaries whose keys will be used as labels for simulations in the grid search.
# Dictionary of adjacency matrices
Ms = {"matrix_ones":matrix_ones, "matrix_zeros":matrix_zeros, "matrix_Trantor_only":matrix_Trantor_only, "matrix_ER":matrix_ER, "matrix_SW":matrix_SW}
# Dictionary of graphs
Gs = {"p_ones_with":G_ones, "p_zeros_with":G_zeros, "p_Trantor_only_with":G_Trantor_only, "p_ER_with":G_ER, "p_SW_with":G_SW}

# Agent Coordinates
# Coordinates drawn from a Gaussian distribution.
mean = np.zeros(3)
covariances = np.identity(3)
pos_gaussian = rng.multivariate_normal(size=agent_number, mean=mean, cov=covariances)

# Create a new matrix of coordinates from each graph.
new_pos = [(label, alter_coordinates(leader_number=leader_number,
                                     agent_number=agent_number,
                                     pos_gaussian=pos_gaussian,
                                     G=graph))
                                    for label, graph in Gs.items()]
# Convert it to a dictionary.
new_pos = dict(new_pos)

# Combining all variables into a dictionary of titles and variables.
Ms_to_zip = list(Ms.values())*2 # Duplicate adjaceny matrices
Ms_labels = list(Ms.keys())*2 # Duplicate labels of matrices
pos_to_zip =  [pos_gaussian] * len(Ms) + list(new_pos.values()) # Combine gaussian coordinates with physically-updated coordinates.
pos_labels =  ["without"] * len(Ms) + list(new_pos.keys()) # Create a list of labels for vectors of coordinates.
Ms_pos_zipped = list(zip(Ms_to_zip, pos_to_zip)) # Join the adjacency matrices with the vectors of positions.
Ms_pos_labels = list(zip(Ms_labels, pos_labels)) # Join the adjacency matrix labels and the coordinate vector labels.
Ms_pos_new_labels = ["_".join(Ms_pos_label) for Ms_pos_label in Ms_pos_labels] # Join the labels into a single title.
title_parameter_d = dict(zip(Ms_pos_new_labels, Ms_pos_zipped)) # Create a dictionary of titles and tuples of adjacency matrices and coordinate vectors.

# Dictionary of alpha_i values.
alphas_d = {"alpha_conservative_only":(1, 0, 0, 0), "alpha_sheeplike_only":(0, 1, 0, 1), "alpha_venturous_only" : (0, 0, 1, 0), "uniform":(1, 1, 1, 1), "realistic_alphas":(1, 1/dimension_axis, 1, 1/2)}

# Perform a grid search
for label1, Ms_pos in title_parameter_d.items(): # For all matrices and position vectors.
    adjacency_matrix, agent_coordinates = Ms_pos
    for label2, alphas in alphas_d.items(): # For all alpha_i's

        # Find the minimal and maximal distance to Trantor among the agents.
        dist = [(x**2 + y**2 + z**2)**(1/2) for x, y, z in agent_coordinates] 
        max_dist = max(dist)
        min_dist = min(dist)

        # The alpha_3 depends on the max_distance for realistic_alphas
        if label2 == "realistic_alphas":

            alphas = (1, 1/dimension_axis, 1/max_dist, 1/2)

        # Create a final title
        title = "_".join([label1, label2])

        # Perform the simulation.
        simulation = PSOBatched(leader_number=leader_number,
                                agent_number=agent_number,
                                agent_coordinates=agent_coordinates,
                                agent_velocities=agent_velocities,
                                alphas=alphas,
                                adjacency_matrix=adjacency_matrix,
                                time_limit=time_limit,
                                list_seeds=list_seeds,
                                pwd=pwd,
                                title=title)
        
        simulation.simulate()
        simulation.save()

        # Analysis 
        min_k, max_k = k_over_distance_for_pso_batched(simulation)
        k_over_time_for_pso_batched(simulation)

        print(title)
        print(f"Diffusion coefficient for the batch: {K_from_PSO_batched(simulation)}")
        print(f"Diffusion coefficient for the first simulation: {k_from_pso(simulation.simulations[0])}")
        print(f"Distance range: ({min_dist:.4f}, {max_dist:.4f})")
        print(f"Diffusion coefficient range: ({min_k:.4f}, {max_k:.4f})\n")