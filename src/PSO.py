# import all dependencies from the __inti__ file and the Agent class
from . import np, dt, os
from .Agent import Agent

class PSO():

    """
    PSO simulation class.
    The parameters of the class are set in the constructor.
    A simulation is run with simulate().
    It is serialized with save().
    """

    def __init__(self, leader_number, agent_number, agent_coordinates, agent_velocities, alphas, adjacency_matrix, time_limit, seed, pwd, title):

        """
        Constructor of the PSO class.
        Parameters:
        int leader_number - Number of Trantor-like agents.
        int agent_number - Number of non-Trantor-like agents.
        np.array(np.array(float)) agent_coordinates - Coordinates of the non-Trantor-like agents.
        np.array(int) agent_velocities - Initial velocities of the non_Trantro-like agents.
        tuple(float) alphas - The alpha_i's shared by all agents.
        np.array(np.array(int)) adjacency_matrix - Adjacency matrix of the social network of agents. (i,j)th entry is 1 if an edge starts at agent i and ends at agent j.
                                                    The index of each agent corresponds to its index in the self.agents list. Trantor-like agents are listed
                                                    first followed by non-Trantor-like agents.
        int time_limit - Maxmimum number of votes.
        int seed - random seed used by the random number generator for the venturous term of agent velocity update.
        str pwd - the present working directory; metadata.
        str title - title appended to the name of the saved title; metadata
        Returns:
        PSO
        """

        # Two dictionaries that hold parameters are used during serialization.
        # A disctionary of parameters.
        self.params = dict()
        self.params["leader_number"] = leader_number
        self.params["agent_number"] = agent_number
        self.params["adjacency_matrix"] = adjacency_matrix
        self.params["time_limit"] = time_limit
        self.params["seed"] = seed
        self.params["coordinates"] = agent_coordinates
        self.params["velocities"] = agent_velocities
        self.params["alphas"] = alphas

        # A dictionary of metadate.
        self.metadata = dict()
        self.metadata["pwd"] = pwd
        self.metadata["datetime"] = dt.datetime.now() # The date and time when the simulation was initialized.
        self.metadata["title"] = title

        self.rng = np.random.default_rng(seed=seed) # Create a random number generator for the simulation.
        
        self.time_limit = time_limit

        self.allegiances_over_time = [[0]*(leader_number + agent_number)] # Initialize the starting allegiances of the agents to 0. All agents agree with Trantor.

        # Create the Trantor-like agents.
        leaders = [] 
        for _ in range(leader_number):
            leaders.append(
                Agent(leader=True, 
                      coordinate=np.asarray([0,0,0]), # All agents are at the origin of the physical space.
                      neighbours=None, 
                      velocity=0,
                      alphas=alphas,
                      rng=self.rng))

        # Create the non-Trantor-like agents.
        agents = []

        for number in range(agent_number):
            agents.append(
                Agent(leader=False, 
                      coordinate=agent_coordinates[number], 
                      neighbours=None, 
                      velocity=agent_velocities[number],
                      alphas=alphas,
                      rng = self.rng))

        # Join all the agents in to a single list.
        self.agents = leaders + agents # List of agents.
        number_all_agents = len(self.agents)

        # Process the adjacency matrix into the adjacency lists of all agents.
        for number in range(number_all_agents):
            row = adjacency_matrix[number, :]
            neighbours = []
            for entry_number in range(number_all_agents):
                if row[entry_number] == 1:
                    neighbours.append(self.agents[entry_number])
            self.agents[number].neighbours = neighbours



    def simulate(self):

        """
        Simulates the PSO simulation self.
        """

        # For all votes,
        for _ in range(self.time_limit):

            # Create a list of allegiances
            allegiances = []

            # Update and add the allegiance of each agent in the simulation
            for agent in self.agents:
                allegiances.append(agent.update())

            # Append the allegiances of the agents
            self.allegiances_over_time.append(allegiances)

            # Update the allegiances and velocities
            for agent in self.agents:
                agent.next()

        # Make the final list of allegiances in to a matrix.
        self.allegiances_over_time = np.asarray(self.allegiances_over_time)


    def save(self):

        """
        Save the results of the simulation.
        """

        # Get the metadate required to create a folder for the simulation.
        year = self.metadata["datetime"].year
        month = self.metadata["datetime"].month
        day = self.metadata["datetime"].day
        hour = self.metadata["datetime"].hour
        minute = self.metadata["datetime"].minute
        second = self.metadata["datetime"].second
        title = self.metadata["title"]

        # Create the necessary folder
        if not os.path.exists(f"./results"):
            os.mkdir(f"./results")

        if not os.path.exists(f"./results/{year}"):
            os.mkdir(f"./results/{year}")

        if not os.path.exists(f"./results/{year}/{month}"):
            os.mkdir(f"./results/{year}/{month}")

        if not os.path.exists(f"./results/{year}/{month}/{day}"):
            os.mkdir(f"./results/{year}/{month}/{day}")

        os.mkdir(f"./results/{year}/{month}/{day}/{title}" + f"_at_{hour}_{minute}_{second}")

        # Create a serialization file
        with open(f"./results/{year}/{month}/{day}/{title}" + f"_at_{hour}_{minute}_{second}/{title}" + f"_at_{hour}_{minute}_{second}.txt", "w") as file:

            # Write the parameters of the simulation to it
            for key, value in self.params.items():
                file.write(f"{key}={value}\n")
            # Write the path of the simulation and the allegiances
            file.write(f"pwd={self.metadata["pwd"]}\n")
            file.write(f"Allegiances={self.allegiances_over_time}")