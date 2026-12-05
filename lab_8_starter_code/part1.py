import random
import matplotlib.pyplot as plt
from gridworld import GridWorld

# instantiate the gridworld object
world = GridWorld(size=5, 
                  state_includes_location=True, 
                  state_includes_sensory=False, 
                  randomize_each_trial=True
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
plt.plot(cumulative)
plt.xlabel('step #')
plt.ylabel('cumulative reward')
plt.show()

# and after learning, visualize the agent's behavior in the world
# visualize the agent after learning
s = world.reset()
for i in range(30):
    a = select_action(key(s), eps=0)   
    s, r = world.step(a)               
    world.render()
    plt.pause(0.2)                     
    if r == 1:
        print('reached the goal in', i + 1, 'steps')
        break

# Now set the world to re-randomize after each trial. What goes wrong? Why?

"""
What goes wrong: with a fixed world, cumulative reward climbs steadily.
With re-randomizing on, it barely rises. The agent keeps
walking into walls and hazards and rarely reaches the goal from what I observed in the visualization.
"""

"""
Why: the agent's state is only its (x, y) location, so the Q-table learns which action
is good at each square for ONE particular layout of walls and hazards. When the world
re-randomizes, the walls and hazards move (the goal stays in the bottom-right), so the
same square can now need a completely different action. But the state contains no
information about the new layout, so the agent can't tell the worlds apart, and its
old Q-values now point it the wrong way. The world changes again every time it reaches
the goal, so it never has time to relearn. It memorized squares instead of learning
general rules, so nothing transfers from one world to the next.
"""