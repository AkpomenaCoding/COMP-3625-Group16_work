from gridworld import GridWorld
import random
import numpy as np
import matplotlib.pyplot as plt
import agent as rl_agent
import genetic_alg as ga

# need to implement
# Comparing their policy at the end of their “life” to the initial policy at the beginning shows what they’ve learned.

def train_ga_rl_agent(chromosome, world, actions, max_episodes, max_steps, exploration_prob):
    
    original_chromosome = chromosome.copy()  
    # Convert chromosome to weights
    W = ga.convert_chromosome(actions, chromosome)

    rl_agent.W = W

    total_lifetime_reward = 0
    reward_history = []

    for episode in range(max_episodes):
        s = world.reset()
        episode_reward = 0

        for step in range(max_steps):
            action = rl_agent.select_action(s, eps=exploration_prob)
            new_s, reward = world.step(action)
            
            # world.render()
    
            terminal = (reward == 1)

            rl_agent.update_q_val(s, action, reward, new_s, terminal)
            total_lifetime_reward += reward
            episode_reward += reward
            
            s = new_s
            if terminal:
                break

        reward_history.append(episode_reward)

    learned_weights = np.array([rl_agent.W[action] for action in actions])
    
    return total_lifetime_reward, reward_history, learned_weights, original_chromosome

def ga_rl_evaluate_population(population, world, actions, max_episodes=1000, max_steps=100, exploration_prob=0.1):
    fitness_scores = []
    chromosome_results = []
    original_chromosomes = []
    learned_chromosomes = []

    for chromosome_index, chromosome in enumerate(population):
        total_lifetime_reward, reward_history, learned_weights, original_chromosome = train_ga_rl_agent(chromosome, world, actions, max_episodes, max_steps, exploration_prob)
        
        weight_difference = np.mean(np.abs(learned_weights - original_chromosome))
        fitness_scores.append(total_lifetime_reward)
        original_chromosomes.append((original_chromosome).copy())
        learned_chromosomes.append((learned_weights).copy())
        
        chromosome_results.append({
            "chromosome_index": chromosome_index,
            "chromosome": chromosome.copy(),
            "fitness": total_lifetime_reward,
            "reward_history": reward_history,
            "learned_weights": learned_weights,
            "weight_difference": weight_difference,
            "original_chromosome": original_chromosome
        })

    return fitness_scores, chromosome_results, original_chromosomes, learned_chromosomes

def ga_rl_algorithm(world, population, population_size, generations, lifetime_episodes, max_steps, sorted_actions, keys, exploration_prob, crossover_prob=0.7, mutation_rate=0.1):
    best_history = []
    mean_history = []
    generation_results = []
    original_chromosomes_history = []
    learned_chromosomes_history = []
    
    for generation in range(generations):
        fitness_scores, chromosome_results, original_chromosomes, learned_chromosomes = ga_rl_evaluate_population(population, world, sorted_actions, lifetime_episodes, max_steps, exploration_prob)
        best_history.append(max(fitness_scores))
        mean_history.append(np.mean(fitness_scores))
        generation_results.append(chromosome_results)
        original_chromosomes_history.append(original_chromosomes)
        learned_chromosomes_history.append(learned_chromosomes)
        parents = ga.tournament_selection(population, fitness_scores)

        # Elitism: keep the best inherited chromosome (not its learned weights)
        best_index = np.argmax(fitness_scores)
        offspring = [population[best_index].copy()]
        
        while len(offspring) < population_size:
        
            parent_indices = np.random.choice(len(parents), 2, replace=False)
        
            parent1 = parents[parent_indices[0]]
            parent2 = parents[parent_indices[1]]
        
            if np.random.rand() < crossover_prob:
                child = ga.crossover(parent1, parent2)
            else:
                    child = parent1.copy()

            child = ga.mutate(child.copy(), mutation_prob=mutation_rate) # fixed a line here
            offspring.append(child)

        population = np.array(offspring)
        
    return population, best_history, mean_history, generation_results, original_chromosomes_history, learned_chromosomes_history

if __name__ == "__main__":
    # Initialize the environment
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

