# Citation: tournament selection, mutation, and crossover function + generation loop from geeksforgeeks
# Link: https://www.geeksforgeeks.org/dsa/genetic-algorithms/
from gridworld import GridWorld
import random
import numpy as np
import matplotlib.pyplot as plt
import agent as rl_agent

# Need to habe an array to keep track of original generatinos

def create_chromosome(actions, feature_keys):
    chromosome = np.random.uniform(-1.0, 1.0, size=(len(actions), len(feature_keys) + 1))
    return chromosome

def create_population(population_size, actions, feature_keys):
    population = []
    for i in range(population_size):
        population.append(create_chromosome(actions, feature_keys))
    return population

def convert_chromosome(actions, chromosome):
    W = {}

    for i, action in enumerate(actions):

        W[action] = chromosome[i].copy()
    return W

# Success rate + step efficiency in reaching goal
def fitness_function(succ_rate, avg_steps, max_steps, succ_weight=0.8, step_weight=0.2):
    
    if succ_rate == 0:
        step_eff = 0
    else:
        step_eff = 1 - ((avg_steps - 1) / (max_steps - 1))
        
    fitness_score = (succ_weight * succ_rate) + (step_weight * step_eff)
    return fitness_score

def tournament_selection(pop, fitness, k=3):
    selected = []
    for _ in range(len(pop)):
        chromosome_id = np.random.choice(len(pop), k, replace=False)
        chromosome_winner = np.argmax(fitness[chromosome_id])
        selected.append(pop[chromosome_id[chromosome_winner].copy()])
    return np.array(selected)

def crossover(parent1, parent2):
    alpha = np.random.rand()
    offspring = alpha * parent1.copy() + (1 - alpha) * parent2.copy()
    return offspring

def mutate(chromosome, mutation_prob=0.1, mutation_std=0.1, x_min=-1.0, x_max=1.0):
    for i in range(chromosome.shape[0]):
        for j in range(chromosome.shape[1]):
            if np.random.rand() < mutation_prob:
                chromosome[i, j] += np.random.normal(0, mutation_std)
            chromosome[i, j] = np.clip(chromosome[i, j], x_min, x_max)
    return chromosome

# Create loop to test individual chromosomes in the population
def evaluate_population(population, world, agent, max_episodes=1000, max_steps=100):
    fitness_scores = []
    chromosome_results = []
    chromosome_index = 0
    
    for chromosome in population:
        W = convert_chromosome(world.get_actions(), chromosome)
        rl_agent.W = W
        evaluation_results = []

        for episode in range(max_episodes):
            s = world.reset()
            reached_goal = False
            steps_taken = 0
            
            for step in range(max_steps):
                action = rl_agent.select_action(s, eps=0.0)
                        
                new_s, reward = world.step(action)
                        
                steps_taken += 1
                                
                s = new_s
                
                terminal = (reward == 1)
                                
                if terminal:
                    reached_goal = True
                    break
                                            
            evaluation_results.append({"steps": steps_taken, "success": reached_goal})
        
        succ_episodes = sum(1 for result in evaluation_results if result["success"])
        
        failed_episodes = max_episodes - succ_episodes
        
        # Overall success rate
        succ_rate = succ_episodes / max_episodes
        
         # Average steps for successful episodes only
        if succ_episodes > 0:

            succ_steps = sum(result["steps"] 
                             for result in evaluation_results 
                             if result["success"])
            
            avg_steps = succ_steps / succ_episodes

        else:
            avg_steps = 0

        # Calculate fitness
        fitness_score = fitness_function(succ_rate, avg_steps, max_steps)

        fitness_scores.append(fitness_score)
        
        chromosome_results.append({
            "chromosome_index": chromosome_index,
            "chromosome": chromosome.tolist(),
            "success_rate": succ_rate,
            "successful_episodes": succ_episodes,
            "failed_episodes": failed_episodes,
            "average_steps": avg_steps,
            "fitness": fitness_score,
            "episodes": evaluation_results.copy()
        })
        chromosome_index += 1

    return np.array(fitness_scores), chromosome_results

def genetic_algorithm( population, world, actions, generations, max_episodes, max_steps, crossover_prob=0.8):
    best_history = []
    mean_history = []
    generation_results = []

    for generation in range(generations):

        print("Generation:", generation + 1)

        # Evaluate the current population
        fitness, chromosome_results = evaluate_population(
            population,
            world,
            actions,
            max_episodes,
            max_steps
        )

        best_history.append(np.max(fitness))
        mean_history.append(np.mean(fitness))
        
        best_index = np.argmax(fitness)
        best_chromosome = chromosome_results[best_index]
        
        generation_results.append(best_chromosome.copy())

        print("\nBEST CHROMOSOME\n")
        print("Chromosome index:", best_chromosome["chromosome_index"])
        print("Success rate:", best_chromosome["success_rate"])
        print("Fitness:", best_chromosome["fitness"])

        print("\nPOPULATION STATISTICS")
        print("Best fitness:", np.max(fitness))
        print("Mean fitness:", np.mean(fitness))

        parents = tournament_selection(population, fitness)

        offspring = []

        while len(offspring) < len(population):

            parent_indices = np.random.choice(
                len(parents), 2, replace=False
            )

            parent1 = parents[parent_indices[0]]
            parent2 = parents[parent_indices[1]]

            if np.random.rand() < crossover_prob:
                child = crossover(parent1, parent2)
            else:
                child = parent1.copy()

            child = mutate(child.copy())

            offspring.append(child)

        # Replace old population
        population = np.array(offspring)

    return population, best_history, mean_history, generation_results


world = GridWorld(size=7, state_includes_location=False, state_includes_sensory=True, randomize_each_trial=False)

actions = world.get_actions()

# Create a fixed ordering of actions
sorted_actions = sorted(actions)

# Reset environment and retrieve initial state
s = world.reset()
# Create a fixed ordering of sensory features
keys = sorted(s)

# Generate population
population = create_population(10, sorted_actions, keys)

population, best_history, mean_history, generational_results = genetic_algorithm(population, world, sorted_actions, generations=5, max_episodes=50, max_steps=100)