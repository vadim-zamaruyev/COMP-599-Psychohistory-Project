# import dependencies from __init__
from . import np, math, plt

"""
Using any of the analysis tools required saving the PSO, PSOBatched simulation first.
"""

def k_from(paths, time):

    """
    Computes the diffusion coefficient.
    Parameters:
    np.array(int) paths - array of path lengths at time t
    int time - time at which the path lengths were measured
    Returns:
    float - diffusion_coefficient
    """
    # Compute the mean path length squared
    expectation = np.mean(paths**2)
    # If the path length is 0, confinement is total and no diffusion occurs. Return 0 because such a diffusion coefficient allows only path of constant length 1.
    if expectation == 0: return 0
    # If the expectation is non-zero, find the diffusion constant
    else: 
        k = math.log(expectation) / math.log(time)
        # If the diffusion constant is negative, confinement is total; return 0
        if k < 0: return 0 
        # Return the diffucion constant, otherwise
        else: return k

def k_from_pso(pso):

    """
    Compute the diffusion constant averaging over the path lengths of all agent at the final time.
    PSO pso - PSO simulation to compute the diffusion coefficient from.
    """

    # Select the appropriate slice of the tensor and time.
    return k_from(paths=pso.allegiances_over_time[-1, pso.params["leader_number"]:], 
                  time=pso.time_limit)

def K_from_PSO_batched(pso_batched):

    """
    Compute the diffusion constant averaging over the path lengths of all agent and random seeds at the final time.
    PSOBatched pso_batched - batched PSO simulation to compute the diffusion coefficient from.
    """

    # Select the appropriate slice of the tensor and time.
    return k_from(paths=pso_batched.allegiances_over_time[:, -1, :],
                  time=pso_batched.simulations[0].time_limit)

def k_over_distance_for_pso_batched(pso_batched):

    """
    Plot the diffusion coefficient at different distances from Trantor. The path lengths of the agents at the final time are averaged over the
    random seeds. The tuples defined by the distance of an agent from Trantor and its averaged diffusion coefficient are used as datapoints.
    PSOBatched pso_batched - batched PSO simulation to compute the diffusion coefficient from.
    Returns:
    tuple(float) - tuple containing the minimum and maximum diffusion coefficient among the agents.
    """

    # Create a figure
    fig, ax = plt.subplots(figsize=[10, 8])

    # Get the number of Trantor-like agents
    leader_number = pso_batched.simulations[0].params["leader_number"]

    # Create an array of distances from Trantor
    xs = np.asarray([agent.distance for agent in pso_batched.simulations[0].agents])
    xs = xs[leader_number:] # Keep only those of non-Trantor-like agents

    # Create an array of averaged diffusion constants for each agent.
    ys = [k_from(paths=pso_batched.allegiances_over_time[:, -1, leader_number + i], time=pso_batched.simulations[0].time_limit) for i in range(len(xs))]
    ys = np.asarray(ys)

    # Min/max diffusion coefficients
    k_min = np.min(ys)
    k_max = np.max(ys)

    # Plot the datapoints
    ax.scatter(x=xs,
               y=ys,
               alpha=0.5,
               s=10,
               c="b")

    # Fit a linear model to the points
    a, b = np.polyfit(x=xs,
                      y=ys,
                      deg=1)

    # Plot the model
    ys_line = [a*x+b for x in xs]
    ax.plot(xs,
            ys_line,
            c="r")

    # Add the equation of the model
    ax.text(x=0,
            y=1,
            s=f"y = {a:.2f}x + {b:.2f}",
            transform=ax.transAxes)
    
    ax.set_title("Diffusion coefficient over distance")
    ax.set_xlabel("Distance")
    ax.set_ylabel("Diffusion coefficient")

    # Get metadata to save the figurein the appropriate directory
    year = pso_batched.simulations[0].metadata["datetime"].year
    month = pso_batched.simulations[0].metadata["datetime"].month
    day = pso_batched.simulations[0].metadata["datetime"].day
    hour = pso_batched.simulations[0].metadata["datetime"].hour
    minute = pso_batched.simulations[0].metadata["datetime"].minute
    second = pso_batched.simulations[0].metadata["datetime"].second
    title = pso_batched.simulations[0].metadata["title"]

    plt.savefig(f"./results/{year}/{month}/{day}/{title}" + f"_at_{hour}_{minute}_{second}/diffusion_constant_over_distance.png")

    return k_min, k_max

def k_over_time_for_pso_batched(pso_batched):

    """
    Plot the diffusion constant over time by averaging it over all agents and random seeds. Each datapoints corresponds to a tuple of time and 
    the averaged diffusion coefficient.
    Parameters:
    PSOBatched pso_batched - batched PSO simulation to compute the diffusion coefficient from.
    """

    # Create a figure
    fig, ax = plt.subplots(figsize=[10, 8])

    leader_number = pso_batched.simulations[0].params["leader_number"]

    # Create an array of times, avoid time = 0,1 as these would lead to undefined k.
    xs = np.asarray(list(range(2, pso_batched.simulations[0].time_limit)))

    # Compute the averaged diffusion coefficients
    ys = [k_from(paths=pso_batched.allegiances_over_time[:, time, leader_number:], time=time) for time in xs]
    ys = np.asarray(ys)

    # Plot the datapoints
    ax.scatter(x=xs,
               y=ys,
               alpha=0.5,
               s=10)

    ax.set_title("Diffusion coefficient over time")
    ax.set_xlabel("Time")
    ax.set_ylabel("Diffusion coefficient")

    # Get the metadata to find the directory to save the figure.
    year = pso_batched.simulations[0].metadata["datetime"].year
    month = pso_batched.simulations[0].metadata["datetime"].month
    day = pso_batched.simulations[0].metadata["datetime"].day
    hour = pso_batched.simulations[0].metadata["datetime"].hour
    minute = pso_batched.simulations[0].metadata["datetime"].minute
    second = pso_batched.simulations[0].metadata["datetime"].second
    title = pso_batched.simulations[0].metadata["title"]

    plt.savefig(f"./results/{year}/{month}/{day}/{title}" + f"_at_{hour}_{minute}_{second}/diffusion_constant_over_time.png")

def allegiance_over_distance_for_pso_batched(pso_batched):

    """
    Plot the mean magnitude of the allegiance over distance by averaging over all random seeds. The datapoints are tuples of agent distance and 
    average allegiance at the end of the simulation.
    PSOBatched pso_batched - batched PSO simulation to compute the diffusion coefficient from.
    """

    # Createa a figure.
    fig, ax = plt.subplots(figsize=[10, 8])

    leader_number = pso_batched.simulations[0].params["leader_number"]

    # Create a vector of distances.
    xs = np.asarray([agent.distance for agent in pso_batched.simulations[0].agents])
    xs = xs[leader_number:]

    # Create a vector of mean allegiance averages.
    ys = [np.mean(np.abs(pso_batched.allegiances_over_time[:, -1, leader_number + i])) for i in range(len(xs))]
    ys = np.asarray(ys)

    # Plot the datapoints.
    ax.scatter(x=xs,
               y=ys,
               alpha=0.5,
               s=10)

    ax.set_title("Average allegiance over distance")
    ax.set_xlabel("Distance")
    ax.set_ylabel("Average Allegiance")

    # Get the metadata required to find the directory where to save the plot.
    year = pso_batched.simulations[0].metadata["datetime"].year
    month = pso_batched.simulations[0].metadata["datetime"].month
    day = pso_batched.simulations[0].metadata["datetime"].day
    hour = pso_batched.simulations[0].metadata["datetime"].hour
    minute = pso_batched.simulations[0].metadata["datetime"].minute
    second = pso_batched.simulations[0].metadata["datetime"].second
    title = pso_batched.simulations[0].metadata["title"]

    plt.savefig(f"./results/{year}/{month}/{day}/{title}" + f"_at_{hour}_{minute}_{second}/avg_allegiance_over_dist.png")

def k_over_allegiance_for_pso_batched(pso_batched):

    """
    Plot of the diffusion coefficient averaged over random seed over the average allegiance of those agents.
    PSOBatched pso_batched - batched PSO simulation to compute the diffusion coefficient from.
    """

    fig, ax = plt.subplots(figsize=[10, 8])

    leader_number = pso_batched.simulations[0].params["leader_number"]

    xs = np.asarray([agent.distance for agent in pso_batched.simulations[0].agents])
    xs = xs[leader_number:]

    y1s = [np.mean(np.abs(pso_batched.allegiances_over_time[:, -1, leader_number + i])) for i in range(len(xs))]
    y1s = np.asarray(y1s) # Vector of average allegiances.

    y2s = [k_from(paths=pso_batched.allegiances_over_time[:, -1, leader_number + i], time=pso_batched.simulations[0].time_limit) for i in range(len(xs))]
    y2s = np.asarray(y2s) # Vector of diffusion coefficients.

    ax.scatter(x=y1s,
               y=y2s,
               alpha=0.5,
               s=10)

    ax.set_title("Diffusion coefficient over Average Allegiance")
    ax.set_xlabel("Average Allegiance")
    ax.set_ylabel("Diffusion coefficient")

    # Get the metadata required to find the directory where to save the plot.
    year = pso_batched.simulations[0].metadata["datetime"].year
    month = pso_batched.simulations[0].metadata["datetime"].month
    day = pso_batched.simulations[0].metadata["datetime"].day
    hour = pso_batched.simulations[0].metadata["datetime"].hour
    minute = pso_batched.simulations[0].metadata["datetime"].minute
    second = pso_batched.simulations[0].metadata["datetime"].second
    title = pso_batched.simulations[0].metadata["title"]

    plt.savefig(f"./results/{year}/{month}/{day}/{title}" + f"_at_{hour}_{minute}_{second}/diffusion_coefficient_over_allegiance.png")

def allegiance_over_time_for_pso(pso):

    """
    Plot the allegiance of each agent of a PSO simulaton over time.
    PSO pso - PSO simulation the data comes from.
    """

    fig, ax = plt.subplots(figsize=[10, 8])

    pre_xs = [np.arange(len(pso.allegiances_over_time))] * len(pso.allegiances_over_time[0])

    xs = np.stack(pre_xs, axis=1) # Create a matrix of times

    ys = np.abs(pso.allegiances_over_time)

    ax.scatter(x=xs, 
               y=ys, 
               alpha=0.1,
               s=1)

    ax.set_title("Allegiance over time")
    ax.set_xlabel("Time")
    ax.set_ylabel("Allegiance")

    year = pso.metadata["datetime"].year
    month = pso.metadata["datetime"].month
    day = pso.metadata["datetime"].day
    hour = pso.metadata["datetime"].hour
    minute = pso.metadata["datetime"].minute
    second = pso.metadata["datetime"].second
    title = pso.metadata["title"]
    
    plt.savefig(f"./results/{year}/{month}/{day}/{title}" + f"_at_{hour}_{minute}_{second}/allegiances_over_time.png")