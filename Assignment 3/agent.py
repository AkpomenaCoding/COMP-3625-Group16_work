from gridworld import GridWorld
import random
import numpy as np
import matplotlib.pyplot as plt

# Location Based Agent

# Sensory Based Agent

alpha, gamma, eps = 0.01, 0.9, 0.1

world = GridWorld(size=7,
                  state_includes_location=False,
                  state_includes_sensory=True,  # this agent has features describing the state
                  randomize_each_trial=False
                  )

actions = world.get_actions()

# Create a fixed ordering of actions
sorted_actions = sorted(actions)

# Reset environment and retrieve initial state
s = world.reset()

# Create a fixed ordering of sensory features
keys = sorted(s)


# Feature extraction
def features(s):
    return np.array([1.0] + [s[k] for k in keys])


# Initialize weights for each action
W = {a: np.zeros(len(keys) + 1) for a in sorted_actions}

for a in sorted_actions:
    W[a][0] = 1.0



# Q-Value function approximation
def q_values(s):

    x = features(s)
    q = {}

    for a in sorted_actions:
        total = 0

        for i in range(len(x)):
            total += W[a][i] * x[i]

        q[a] = total

    return q


# Epsilon-greedy action selection
def select_action(s, eps):

    if random.random() < eps:
        return random.choice(sorted_actions)

    Q = q_values(s)
    best = max(Q.values())

    return random.choice([a for a in sorted_actions if Q[a] == best])


def update_q_val(state, action, reward, new_state, terminal):

    # Extract current state features
    x = features(state)

    # Calculate current Q-value
    current_q = q_values(state)[action]

    # Calculate future value
    if terminal:
        future = 0
    else:
        future = max(q_values(new_state).values())

    # Calculate TD error: td_error ← r + γ•maxa'(Q[s', a']) - Q[s, a]
    td_error = reward + gamma * future - current_q

    # Update weights
    W[action] += alpha * td_error * x

def live(genome, world, lifespan, eps=0.1, learn=True):

    for i, a in enumerate(sorted_actions):
        W[a] = genome[i].copy

    s = world.reset()
    total_reward = 0
    goals = 0

    for step in range(lifespan):

        action = select_action(s, eps)

        new_s, reward = world.step(action)

        if learn:
            if reward == 1:
                terminal = True 
            else: 
                terminal = False
            update_q_val(s, action, reward, new_s, terminal)

        total_reward += reward 

        if reward == 1:
            goal_count += 1

        s = new_s

    learned_weights = np.array([W[a] for a in sorted_actions])

    return total_reward, learned_weights, goal_count



if __name__ == "__main__":
    # Agent's fixed lifetime
    MAX_EPISODES = 1000

    MAX_STEPS = 100

    # Episodes where we visualize learning
    checkpoints = [1, 100, 250, 500, 750, 1000]

    # Rewards accumulated
    total_reward = 0
    reward_history = []
    evaluation_results = []

    for episode in range(MAX_EPISODES):

        # Testing the learning whilst training
        if episode in checkpoints:
            s = world.reset()
            reached_goal = False
            steps_taken = 0
            
            for step in range(MAX_STEPS):
            
                    action = select_action(s, eps=0.0)
            
                    new_s, reward = world.step(action)
            
                    steps_taken += 1
                                    
                    world.render()
                    
                    s = new_s
                    
                    terminal = (reward == 1)
                    
                    if terminal:
                        reached_goal = True
                        print("Reached the goal in", steps_taken, "steps")
                        break
                    
                    evaluation_results.append({"episode": episode + 1, "steps": steps_taken, "success": reached_goal})
            
        s = world.reset()

        episode_reward = 0

        for step in range(MAX_STEPS):

            x = features(s)

            action = select_action(s, eps)

            new_s, reward = world.step(action)

            terminal = (reward == 1)

            update_q_val(s, action, reward, new_s, terminal)

            episode_reward += reward

            s = new_s

            if terminal:
                break

        total_reward += episode_reward
        reward_history.append(episode_reward)

    # Print rewards accumulated per episode
    print("Total episodes:", MAX_EPISODES)
    print("Total reward:", total_reward)
    print("Average reward:", total_reward / MAX_EPISODES)

    # Plot learning over the lifetime/episodes
    window = 50

    moving_average = np.convolve(
        reward_history,
        np.ones(window) / window,
        mode='valid'
    )

    plt.figure(figsize=(10, 5))
    plt.plot(range(window, MAX_EPISODES + 1), moving_average)

    plt.xlabel("Episode")
    plt.ylabel("Average Reward (50 Episodes)")
    plt.title(" Agent Learning Progress")

    plt.grid(True)
    plt.show()

