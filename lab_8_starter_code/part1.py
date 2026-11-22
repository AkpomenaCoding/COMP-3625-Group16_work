import random
import matplotlib.pyplot as plt
from gridworld import GridWorld

# instantiate the gridworld object
world = GridWorld(size=5, 
                  state_includes_location=True, 
                  state_includes_sensory=False, 
                  randomize_each_trial=False
                  )

actions = world.get_actions()
alpha, gamma, eps = 0.5, 0.9, 0.1

# do Q learning here
Q = {}

def key(s):
    k = (s['x'], s['y'])
    if k not in Q:
        Q[k] = {a: 1.0 for a in actions}
    return k

def select_action(k, eps):
    if random.random() < eps:
        return random.choice(actions)
    best = max(Q[k].values())
    return random.choice([a for a in actions if Q[k][a] == best])

s = world.reset()
total, cumulative = 0, []
for step in range(5000):
    k = key(s)
    a = select_action(k, eps)
    s2, r = world.step(a)
    k2 = key(s2)

    if r == 1:
        future = 0
    else:
        future = max(Q[k2].values())

    td_error = r + (gamma * future) - Q[k][a]
    Q[k][a] += alpha * td_error

    s = s2
    total += r
    cumulative.append(total)

# plot the cumulative reward vs. step #
# and after learning, visualize the agent's behavior in the world
plt.plot(cumulative)
plt.xlabel('step #')
plt.ylabel('cumulative reward')
plt.show()

# Now set the world to re-randomize after each trial. What goes wrong? Why?