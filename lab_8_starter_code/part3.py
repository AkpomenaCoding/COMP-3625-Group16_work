from gridworld import GridWorld
import random
import numpy as np
import matplotlib.pyplot as plt

# instantiate the gridworld object
world = GridWorld(size=5, 
                  state_includes_location=False, 
                  state_includes_sensory=True,  # this agent has features describing the state
                  randomize_each_trial=True
                  )

actions = world.get_actions()
alpha, gamma, eps = 0.01, 0.9, 0.1
# Write an agent that uses function approximation to solve this world
s = world.reset()
keys = sorted(s)
def features(s):
    return np.array([1.0] + [s[k] for k in keys])

W = {a:np.zeros(len(keys) + 1) for a in actions}
for a in actions:
    W[a][0] = 1.0

def q_values(s):
    x = features(s)
    q = {}
    for a in actions:
        total = 0
        for i in range(len(x)):
            total += W[a][i] * x[i]
        q[a] = total 
    return q

def select_action(s, eps):
    if random.random() < eps:
        return random.choice(actions)
    Q = q_values(s)
    best = max(Q.values())
    return random.choice([a for a in actions if Q[a] == best])

#Q = pd.DataFrame()

total, cumulative = 0, []
for step in range(5000):
    x = features(s)
    action = select_action(s, eps)
    new_s, reward = world.step(action)

    if reward == 1:
        future = 0
    else: 
        future = max(q_values(new_s).values())

    # td_error ← r + 𝛾•maxa’(Q[s’, a’]) - Q[s, a]
    rpe = reward + gamma * future - q_values(s)[action]
    W[action] += alpha * rpe * x

    s = new_s
    total += reward
    cumulative.append(total)

plt.plot(cumulative)
plt.xlabel('step #')
plt.ylabel('cumulative reward')
plt.show()



# As in task 1, visualize the agent navigating the world after it has finished learning. 
s = world.reset()
for i in range(60):                    
    action = select_action(s, eps=0.05) 
    s, reward = world.step(action)
    world.render()
    plt.pause(0.2)                      
    if reward == 1:
        print('reached the goal in', i + 1, 'steps')
        break
# Why can this agent handle the re-randomizing world better than the Q-learning agent from task 1?
"""
In my runs, this agent's cumulative reward kept climbing on the re-randomizing world,
while the task 1 agent's stayed close to zero.
"""


# Why would a Q-learning agent take much longer to learn from these features, than from the 
# state in task 1? Why does function approximation not suffer from the same problem?

"""
a Q-learning agent would treat every different combo of features as its own state,
so it gets its own row in the Q-table. there are 12 features that are each 0 or 1,
so that's up to 2^12 = 4096 combos, way more than the 25 squares in task 1.
the agent would have to visit each combo a bunch of times before its Q-values are
any good, and learning one combo doesn't help with any other one, even if they're
only different by one feature. so it would take way longer to learn.

function approximation doesn't have this problem because it doesn't store a value
for every state. it just learns a weight for each feature for each action, so
4 actions x (12 features + bias) = 52 weights total. those weights are shared by
every state, so one experience updates the prediction for every state with the
same features. like if it gets hurt stepping toward a hazard, it learns "hazard
that way = bad" everywhere at once. so it generalizes instead of learning every
state one by one, and that's why it learns way faster.
"""