from gridworld import GridWorld
import numpy as np

# instantiate the gridworld object
world = GridWorld(size=5, 
                  state_includes_location=False, 
                  state_includes_sensory=True,  # this agent has features describing the state
                  randomize_each_trial=False
                  )

# Write an agent that uses function approximation to solve this world
s = world.reset()
keys = sorted(s)
def features(s):
    return np.array([1.0] + [s[k] for k in keys])

W = {a:np.zeros(len(keys) + 1) for a in actions}
for a in actions:
    W[a][0] = 1.0

def q_values(s):
    return
# As in task 1, visualize the agent navigating the world after it has finished learning. 
# Why can this agent handle the re-randomizing world better than the Q-learning agent from task 1?




# Why would a Q-learning agent take much longer to learn from these features, than from the 
# state in task 1? Why does function approximation not suffer from the same problem?
