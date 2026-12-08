# Abstract

From the [Wikipedia article](https://en.wikipedia.org/wiki/Baldwin_effect):
"The Baldwin effect describes an effect of learned behaviour on evolution. James Mark Baldwin and others suggested that an organism's ability to learn new behaviours will affect its reproductive success and will therefore have an effect on the genetic makeup of its species through natural selection. It posits that subsequent selection might reinforce the originally learned behaviors into more in-born, instinctive ones."

In this project, we test whether using a genetic algorithm with reinforcement learning produces agents whose inherited behaviour improves faster than with evolution alone.

We compare three approaches in our gridworld where the agent only senses its neighbouring cells: 
- Reinforcement learning 
- Genetic algorithm
- Genetic algorithm + reinforcement learning

Each agent uses Q-learning with a linear function approximator over 12 sensory features (walls, hazards, and the goal in each direction), with one weight vector per action. 
The genetic algorithm evolves the agents' starting weights using a population of 10, tournament selection, blended crossover, Gaussian mutation and elitism, over 50 generations with a lifetime of 100 episodes. 
In the combined approach, fitness is based on the reward earned while learning, but offspring inherit only the original weights, not the learned ones.
To test for the Baldwin effect, we tracked each generation's inherited weights and compared them with the weights learned during each agent's lifetime.

After 50 generations across five runs, neither the genetic algorithm alone nor the combined approach produced agents that could reach the goal before learning. However, agents fromt eh combined approach reached the goal 76% of the time after learning, compared with 60% for reinforcement learning from the random starting weights. 

The inherited weights of the combined approach moved toward the learned ones (Figure 2). For about five generations, agents were born avoiding sensed hazards and moving toward a sensed goal, while the genetic algorithm alone evolved neither trait.


These results suggest a partial Baldwin effect: learned hazard avoidance and goal attraction were absorbed into their inherited weights, although these instincts alone were not enough for agents to reach the goal without learning. 

![Innate vs learned performance and mean fitness](baldwin_effect.png)

*Figure 1: Left: greedy success rate per generation, averaged over five runs. Before learning, neither the GA nor GA + RL agents reach the goal (both lines stay at 0), while GA + RL agents reach it about 70–80% of the time after learning. Right: mean lifetime reward per generation. GA + RL is higher because its fitness includes reward earned while learning.*

![Inherited vs learned weights per generation](baldwin_weights.png)

*Figure 2: Average weight per generation, averaged over five runs. Solid lines are inherited (starting) weights; the dashed line is GA + RL weights after lifetime learning. In GA + RL, the inherited hazard and goal weights move toward the learned values within about five generations, while GA alone does not evolve them. Wall avoidance is the exception: GA alone evolved it more strongly.*