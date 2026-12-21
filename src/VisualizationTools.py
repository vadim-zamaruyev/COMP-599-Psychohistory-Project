# import dependencies from __init__
from . import np, FuncAnimation, plt, Axes3D

def visualize_in_space_movie(pso, movie_number):

    """
    Create a movie where relative allegiance is represented as the color of agents represented as points in 3D space.
    The colors of the agents change with their allegiances over time. Trantor is colored red and at the origin.
    PSO pso - simulation whose data will be plotted.
    int movie_number - label added to the title to distinguish movies from PSO's from the same batch.
    """

    # Get the coordinates of the agents.
    coordinates_agents = [agent.coordinate for agent in pso.agents]
    x, y, z = zip(*coordinates_agents)

    fig = plt.figure()
    axis = fig.add_subplot(projection="3d")

    axis.set_xlim(min(x), max(x))
    axis.set_ylim(min(y), max(y))
    axis.set_zlim(min(z), max(z))

    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_zlabel("z")

    plot_space = axis.scatter(xs=x, ys=y, zs=z)
    axis.scatter(xs=[0], ys=[0], zs=[0], c="r", s=30) # Make Trantor red.
    title = axis.set_title(f"Simulation starts")
    colorbar = plt.colorbar(plot_space) # Add a color bar.

    # Normalize allegiances
    max_non_allegiance = np.max(np.absolute(pso.allegiances_over_time))
    normalized_allegiances = (1/max_non_allegiance) * np.absolute(pso.allegiances_over_time)

    def update_in_space(frame):
        
        """
        Helper that updates the frames of the movie.
        """
        
        c=normalized_allegiances[frame, :] # A frame corresponds to a time. 
        plot_space.set_array(c) # Colors are updated to allegiances at that time.
        axis.title.set_text(f"Time={frame}")
        colorbar.update_normal(plot_space) # The colorbar is updated.

        return plot_space

    # Create an animation from the scatter plots.
    animation = FuncAnimation(
        fig=fig, # Figure of the scatter plots.
        func=update_in_space, # Update rule of the frames.
        frames=pso.time_limit, # Maximum number of frames.
        interval=75) # miliseconds between frame update.

    year = pso.metadata["datetime"].year
    month = pso.metadata["datetime"].month
    day = pso.metadata["datetime"].day
    hour = pso.metadata["datetime"].hour
    minute = pso.metadata["datetime"].minute
    second = pso.metadata["datetime"].second
    title = pso.metadata["title"]

    animation.save(f"./results/{year}/{month}/{day}/{title}" + f"_at_{hour}_{minute}_{second}/space_plot_{movie_number}.gif")

def visualize_in_allegiance_movie(pso, movie_number):

    """
    Create a movie of the allegiances of agents over time.
    Parameters:
    PSO pso - PSO simulation from which the movie will be created.
    int movie_number - label added to the title to distinguish movies from PSO's from the same batch. 
    """

    fig, axis = plt.subplots()

    axis.set_xlim(np.min(pso.allegiances_over_time), np.max(pso.allegiances_over_time))
    axis.set_ylim(-1, 1)

    axis.set_xlabel("Allegiance")

    plot_allegiance = axis.scatter(x=[], y=[],  alpha=0.3) # Create a plot of allegiances.
    
    axis.scatter(x=[0], y=[0], c="r", s=30) # Make Trantor red.

    title = axis.set_title(f"Simulation starts")

    def update_in_allegiance(frame):

        """
        Helper that updates frames.
        """

        x=pso.allegiances_over_time[frame, :] # x-values of the plot are set to the allegiances 
        y=np.zeros(len(x)) # y-values remain 0
        new_positions = np.asarray([x, y])
        new_positions = np.transpose(new_positions)
        plot_allegiance.set_offsets(new_positions) # Set the new datapoints.
        axis.title.set_text(f"Time={frame}")

        return plot_allegiance

    # Create the movie
    animation = FuncAnimation(
        fig=fig, 
        func=update_in_allegiance,
        frames=pso.time_limit,
        interval=75)

    year = pso.metadata["datetime"].year
    month = pso.metadata["datetime"].month
    day = pso.metadata["datetime"].day
    hour = pso.metadata["datetime"].hour
    minute = pso.metadata["datetime"].minute
    second = pso.metadata["datetime"].second
    title = pso.metadata["title"]

    animation.save(f"./results/{year}/{month}/{day}/{title}" + f"_at_{hour}_{minute}_{second}/allegiance_plot_{movie_number}.gif")

def plot_graph(G, pos):

    """
    A function to visualize graphs.
    Parameter:
    nx.Graph/DiGraph G - Graph whose nodes and edges will be used to build the graph.
    dict(int:np.array(float)) - dictionary mapping each node to its position in the physical space.
    """

    # Get node and edge positions.
    node_xyz = np.array([pos[v] for v in list(G.nodes)])
    edge_xyz = np.array([(pos[u], pos[v]) for u, v in list(G.edges)])

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(*node_xyz.T, color="tab:blue") # Plot nodes

    for vizedge in edge_xyz:
        ax.plot(*vizedge.T, color="tab:gray") # Plot edges

    ax.scatter(xs=[0], ys=[0], zs=[0], c="r", s=30) # Make Trantor red and large

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    plt.show()
