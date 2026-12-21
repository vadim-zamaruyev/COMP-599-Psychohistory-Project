# Import dependencies from __init__
from . import np, math

class Agent():

    """
    Class representing the agents of the psychohistory simulation.
    """

    def __init__(self, leader, coordinate, neighbours, velocity, rng, alphas):

        """
        Constructor of an agent.
        Takes the following arguments:
        int leader - specifies if the agent is Trantor-like (1) or not (0).
        np.array(float) coordinate - representing the position of the agent in physical space.
        list(Agent) neighbours - list of agents that influence self. Corresponds to an adjacency list.
        int velocity - PSO velocity of the agent either 1 or -1.
        np.random.default_rng rng - random number generator inherited from PSO.
        tuple(int) alphas - values of the constants alpha_i's
        Returns: 
        Agent
        """

        self.leader = leader
        self.coordinate = coordinate
        self.neighbours = neighbours
        self.velocity = [velocity, 0] # velocity during votes t and t+1
        self.allegiance = [0, 0] # allegiance during votes t and t+1
        self.rng = rng
        self.distance = (self.coordinate[0]**2 + self.coordinate[1]**2 + self.coordinate[2]**2) ** (1/2) # distance of the agent from Trantor
        self.alphas = alphas

    def distance_to(self, agent):

        """
        Computes the physical distance between two agents - self and agent.
        Parameters:
        Agent agent - Agent with respect to which to compute the physical distance.
        Returns:
        float distance
        """

        return ((self.coordinate[0] - agent.coordinate[0])**2 + (self.coordinate[1] - agent.coordinate[1])**2 + (self.coordinate[2] - agent.coordinate[2])**2) ** (1/2)

    def update(self):

        """
        Updates the allegiance and velocity of the Agent. 
        Returns:
        float allegiance - the new allegiance of the agent
        """

        # The alpha_i values
        alpha_penalty = self.alphas[3]
        alpha_conservative = self.alphas[0]
        alpha_venturous =  self.alphas[2]
        alpha_sheeplike = self.alphas[1]

        # Update when the agent is not Trantor
        if not self.leader:

            # Find the new allegiance
            self.allegiance[1] = self.allegiance[0] + self.velocity[0]

            # Find the new velocity
            # Venturous term
            velocity_venturous = self.rng.normal(loc=0.0, scale=1.0)
            # Sheep-like term
            velocity_sheeplike = 0
            for neighbour in self.neighbours:
                # Definition of velocity for Trantor
                if neighbour.leader:
                    velocity_sheeplike += -np.sign(self.allegiance[0]) * math.exp(-alpha_penalty*self.distance)
                # Defintion of velocity for any other agent
                else:
                    velocity_sheeplike += neighbour.velocity[0] * math.exp(-alpha_penalty*self.distance_to(neighbour))
            # Aggregate all velocities including the conservative one
            self.velocity[1] = np.sign(alpha_conservative*self.velocity[0] + alpha_venturous*velocity_venturous + alpha_sheeplike*velocity_sheeplike)

            # Return the new allegiance
            return self.allegiance[1]
        # The allegiance of Trantor is always 0
        else: return 0

    def next(self):

        """
        Helper which makes the new allegiance and velocity the old ones.
        allegiance[t] <- allegiance[t+1]
        velocity[t] <- velocity[t+1]
        """

        self.allegiance[0] = self.allegiance[1]
        self.velocity[0] = self.velocity[1]