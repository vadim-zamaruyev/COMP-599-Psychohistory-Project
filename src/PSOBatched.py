# import libraries from the __init__ fil and the PSO class
from . import os, np, sys
from .PSO import PSO

class PSOBatched:

    """
    Batching the PSO class over random seeds to average out the randomness in the venturous term.
    A batch of simulations is initialized with the constructor.
    Simulations are run with simulate().
    They're serialized with save().
    """

    def __init__(self, leader_number, agent_number, agent_coordinates, agent_velocities, alphas, adjacency_matrix, time_limit, list_seeds, pwd, title):

        """
        Constructor that sets the parameters of the simulations. All PSO simulations have the same parameters except for the random seeds.
        Parameters:
        Same parameters as for PSO. Except for
        list(float) list_seeds - a list of random seeds, one for each PSO simulation in the batch.
        """

        # Parameters of the batch
        self.params = dict()
        self.params["agent_coordinates"] = agent_coordinates
        self.params["agent_velocities"] = agent_velocities

        # Creating all PSO simulations.
        self.simulations = [] # List of PSO simulations.
        for seed in list_seeds:
            self.simulations.append(PSO(leader_number=leader_number, 
                                   agent_number=agent_number,
                                   agent_coordinates=agent_coordinates,
                                   agent_velocities = agent_velocities,
                                   alphas=alphas,
                                   adjacency_matrix=adjacency_matrix,
                                   time_limit=time_limit,
                                   seed=seed, # The only parameter that differs between simulations.
                                   pwd=pwd,
                                   title=title))

    def simulate(self):

        """
        Simulate a batch of PSO simualtions
        """

        # Run the simulations
        for pso in self.simulations:
            pso.simulate()

        # Stack the allegiances into a single tensor.
        allegiances_over_time = [pso.allegiances_over_time for pso in self.simulations]
        self.allegiances_over_time = np.stack(allegiances_over_time) # First axis: random seed; second axis: time; third axis: agent

    def save(self):

        """
        Serialize the batched simulation.
        """

        # Metadata required to create the directory in the results folder.
        year = self.simulations[0].metadata["datetime"].year
        month = self.simulations[0].metadata["datetime"].month
        day = self.simulations[0].metadata["datetime"].day
        hour = self.simulations[0].metadata["datetime"].hour
        minute = self.simulations[0].metadata["datetime"].minute
        second = self.simulations[0].metadata["datetime"].second
        title = self.simulations[0].metadata["title"]

        # Making the required directories.
        if not os.path.exists(f"./results"):
            os.mkdir(f"./results")

        if not os.path.exists(f"./results/{year}"):
            os.mkdir(f"./results/{year}")

        if not os.path.exists(f"./results/{year}/{month}"):
            os.mkdir(f"./results/{year}/{month}")

        if not os.path.exists(f"./results/{year}/{month}/{day}"):
            os.mkdir(f"./results/{year}/{month}/{day}")

        os.mkdir(f"./results/{year}/{month}/{day}/{title}" + f"_at_{hour}_{minute}_{second}")

        # Making a file for serialization.
        with open(f"./results/{year}/{month}/{day}/{title}" + f"_at_{hour}_{minute}_{second}/{title}" + f"_at_{hour}_{minute}_{second}.txt", "w") as file:

            # Allow print to print over several lines to avoid tensor truncation.
            np.set_printoptions(threshold=sys.maxsize)

            # Write the parameters of the simulation.
            for key, value in self.simulations[0].params.items():
                file.write(f"{key}={value}\n")

            for key, value in self.params.items():
                file.write(f"{key}={value}\n")

            # Write the path the simulation was run from.
            file.write(f"pwd={self.simulations[0].metadata["pwd"]}\n\n")

            # Write the randon seed of each PSO simulation.
            for i in range(1, len(self.simulations) + 1):
                file.write(f"Simulation {i}\n")
                file.write(f"Seed={self.simulations[i-1].params["seed"]}\n")

            # Write the tensor of batched allegiances
            file.write(f"Allegiances_over_time={self.allegiances_over_time}")

            # Reset the print threshold to its original value.
            np.set_printoptions(threshold=1000)