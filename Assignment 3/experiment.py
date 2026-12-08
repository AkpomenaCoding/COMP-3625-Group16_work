
from gridworld import GridWorld
import random
import numpy as np
import matplotlib.pyplot as plt

import agent as rl_agent
import genetic_alg as ga
import genetic_rl_agent as ga_rl_agent


POPULATION_SIZE = 10
GENERATIONS = 50

LIFETIME_EPISODES = 100
MAX_STEPS = 100

EXPLORATION_PROB = 0.1

NUM_SEEDS = 5
WORLD_SIZE = 7
EVALUATION_EPISODES = 100


def create_world():
    return GridWorld(
        size=WORLD_SIZE,
        state_includes_location=False,
        state_includes_sensory=True,
        randomize_each_trial=False
    )


# Use the same feature and action ordering as the RL agent.
world = create_world()

sorted_actions = rl_agent.sorted_actions
keys = rl_agent.keys

# Check that the experiment world and agent use compatible features.
test_state = world.reset()

assert sorted(test_state.keys()) == sorted(keys), (
    "The experiment world's feature keys do not match agent.py"
)


results = {
    "RL": {
        "initial_success_rate": [],
        "final_success_rate": [],
        "initial_avg_steps": [],
        "final_avg_steps": []
    },

    "GA": {
        "initial_success_rate": [],
        "final_success_rate": [],
        "initial_avg_steps": [],
        "final_avg_steps": []
    },

    "GA_RL": {
        "initial_success_rate": [],
        "final_success_rate": [],
        "initial_avg_steps": [],
        "final_avg_steps": []
    }
}

# Store evolutionary histories separately.
histories = {
    "GA": [],
    "GA_RL": []
}


def evaluate_agent(world, weights, episodes=EVALUATION_EPISODES,
                   max_steps=MAX_STEPS):

    original_weights = rl_agent.W
    rl_agent.W = {
        action: weights[action].copy()
        for action in sorted_actions
    }

    successful_episodes = 0
    total_success_steps = 0
    total_reward = 0

    try:
        for episode in range(episodes):

            state = world.reset()
            reached_goal = False
            episode_steps = 0

            for step in range(max_steps):

                # Greedy action selection: no exploration.
                action = rl_agent.select_action(state, eps=0.0)

                new_state, reward = world.step(action)

                episode_steps += 1
                total_reward += reward

                if reward == 1:
                    reached_goal = True
                    break

                state = new_state

            if reached_goal:
                successful_episodes += 1
                total_success_steps += episode_steps

    finally:
        # Restore the previous agent weights.
        rl_agent.W = original_weights

    success_rate = successful_episodes / episodes

    if successful_episodes > 0:
        avg_steps = total_success_steps / successful_episodes
    else:
        avg_steps = 0

    return {
        "success_rate": success_rate,
        "avg_steps": avg_steps,
        "total_reward": total_reward
    }


def evaluate_population(population, world, actions,
                        episodes=EVALUATION_EPISODES,
                        max_steps=MAX_STEPS):

    population_results = []

    for chromosome in population:

        weights = ga.convert_chromosome(actions, chromosome)

        performance = evaluate_agent(
            world,
            weights,
            episodes,
            max_steps
        )

        population_results.append(performance)

    # Calculate average performance across the population.
    return {
        "success_rate": np.mean([
            item["success_rate"] for item in population_results
        ]),
        "avg_steps": np.mean([
            item["avg_steps"] for item in population_results
        ]),
        "total_reward": np.mean([
            item["total_reward"] for item in population_results
        ]),
        "individual_results": population_results
    }


def train_rl_agent(world, weights, lifetime_episodes,
                   max_steps, exploration_prob):

    # Start with the supplied initial weights.
    rl_agent.W = {
        action: weights[action].copy()
        for action in sorted_actions
    }

    reward_history = []

    for episode in range(lifetime_episodes):

        state = world.reset()
        episode_reward = 0

        for step in range(max_steps):

            action = rl_agent.select_action(
                state,
                eps=exploration_prob
            )

            new_state, reward = world.step(action)

            terminal = (reward == 1)

            rl_agent.update_q_val(
                state,
                action,
                reward,
                new_state,
                terminal
            )

            episode_reward += reward
            state = new_state

            if terminal:
                break

        reward_history.append(episode_reward)

    # Return a separate copy of the learned weights.
    learned_weights = {
        action: rl_agent.W[action].copy()
        for action in sorted_actions
    }

    return learned_weights, reward_history


def run_rl_experiment(seed, world, lifetime_episodes, max_steps,
                      actions, feature_keys, exploration_prob):

    random.seed(seed)
    np.random.seed(seed)

    # Generate random initial weights.
    chromosome = ga.create_chromosome(actions, feature_keys)

    initial_weights = ga.convert_chromosome(actions, chromosome)

    # Measure performance before learning.
    initial_performance = evaluate_agent(
        world,
        initial_weights
    )

    # Train the individual using Q-learning.
    learned_weights, reward_history = train_rl_agent(
        world,
        initial_weights,
        lifetime_episodes,
        max_steps,
        exploration_prob
    )

    # Measure performance after learning.
    final_performance = evaluate_agent(
        world,
        learned_weights
    )

    return {
        "initial": initial_performance,
        "final": final_performance,
        "reward_history": reward_history,
        "initial_weights": chromosome.copy(),
        "learned_weights": np.array([
            learned_weights[action] for action in actions
        ])
    }


def run_ga_experiment(seed, world, initial_population,
                      generations, lifetime_episodes, max_steps,
                      actions):

    random.seed(seed)
    np.random.seed(seed)

    # Make sure the original shared population is not modified.
    population = initial_population.copy()

    # Evaluate the starting population without RL learning.
    initial_performance = evaluate_population(
        population,
        world,
        actions
    )

    # Run the genetic algorithm.
    final_population, best_history, mean_history, generation_results = (
        ga.genetic_algorithm(
            population,
            world,
            actions,
            generations,
            lifetime_episodes,
            max_steps,
            crossover_prob=0.8
        )
    )

    # Evaluate the evolved population without RL learning.
    final_performance = evaluate_population(
        final_population,
        world,
        actions
    )

    return {
        "initial": initial_performance,
        "final": final_performance,
        "best_history": best_history,
        "mean_history": mean_history,
        "generation_results": generation_results,
        "final_population": final_population.copy()
    }


def run_ga_rl_experiment(seed, world, initial_population,
                         population_size, generations,
                         lifetime_episodes, max_steps,
                         actions, feature_keys, exploration_prob):

    random.seed(seed)
    np.random.seed(seed)

    population = initial_population.copy()

    # Measure inherited population performance before learning.
    initial_performance = evaluate_population(
        population,
        world,
        actions
    )

    # Run combined GA + RL.
    (
        final_population,
        best_history,
        mean_history,
        generation_results,
        original_chromosomes_history,
        learned_chromosomes_history
    ) = ga_rl_agent.ga_rl_algorithm(
        world,
        population,
        population_size,
        generations,
        lifetime_episodes,
        max_steps,
        actions,
        feature_keys,
        exploration_prob,
        crossover_prob=0.7,
        mutation_rate=0.1
    )

    # Train each final individual during its lifetime and evaluate
    # its learned weights. The inherited chromosome stays unchanged.
    final_individual_results = []

    for chromosome in final_population:

        total_reward, reward_history, learned_weights, original_chromosome  = (
            ga_rl_agent.train_ga_rl_agent(
                chromosome,
                world,
                actions,
                lifetime_episodes,
                max_steps,
                exploration_prob
            )
        )

        learned_weight_dict = {
            action: learned_weights[i].copy()
            for i, action in enumerate(actions)
        }

        performance = evaluate_agent(
            world,
            learned_weight_dict
        )

        final_individual_results.append({
            "performance": performance,
            "lifetime_reward": total_reward,
            "original_chromosome": original_chromosome.copy(),
            "learned_weights": learned_weights.copy(),
            "reward_history": reward_history
        })

    # Average the final learned performance across individuals.
    final_performance = {
        "success_rate": np.mean([
            item["performance"]["success_rate"]
            for item in final_individual_results
        ]),
        "avg_steps": np.mean([
            item["performance"]["avg_steps"]
            for item in final_individual_results
        ]),
        "total_reward": np.mean([
            item["performance"]["total_reward"]
            for item in final_individual_results
        ])
    }

    return {
        "initial": initial_performance,
        "final": final_performance,
        "best_history": best_history,
        "mean_history": mean_history,
        "generation_results": generation_results,
        "original_chromosomes_history": original_chromosomes_history,
        "learned_chromosomes_history": learned_chromosomes_history,
        "final_individual_results": final_individual_results,
        "final_population": final_population.copy()
    }



def store_performance(experiment_name, experiment_result):

    results[experiment_name]["initial_success_rate"].append(
        experiment_result["initial"]["success_rate"]
    )

    results[experiment_name]["final_success_rate"].append(
        experiment_result["final"]["success_rate"]
    )

    results[experiment_name]["initial_avg_steps"].append(
        experiment_result["initial"]["avg_steps"]
    )

    results[experiment_name]["final_avg_steps"].append(
        experiment_result["final"]["avg_steps"]
    )


for seed in range(NUM_SEEDS):

    print(f"\n======== SEED {seed} ========")

    # Generate ONE starting population for GA and GA + RL.
    random.seed(seed)
    np.random.seed(seed)

    shared_initial_population = ga.create_population(
        POPULATION_SIZE,
        sorted_actions,
        keys
    )

    # RL only
    print("======== RL only ========")

    rl_result = run_rl_experiment(
        seed,
        world,
        LIFETIME_EPISODES,
        MAX_STEPS,
        sorted_actions,
        keys,
        EXPLORATION_PROB
    )

    store_performance("RL", rl_result)

    # GA only
    print("======== GA only ========")

    ga_result = run_ga_experiment(
        seed,
        world,
        shared_initial_population.copy(),
        GENERATIONS,
        LIFETIME_EPISODES,
        MAX_STEPS,
        sorted_actions
    )

    store_performance("GA", ga_result)
    histories["GA"].append(ga_result)

    # GA + RL
    print("======== GA + RL ========")

    ga_rl_result = run_ga_rl_experiment(
        seed,
        world,
        shared_initial_population.copy(),
        POPULATION_SIZE,
        GENERATIONS,
        LIFETIME_EPISODES,
        MAX_STEPS,
        sorted_actions,
        keys,
        EXPLORATION_PROB
    )

    store_performance("GA_RL", ga_rl_result)
    histories["GA_RL"].append(ga_rl_result)


print("\n======== FINAL EXPERIMENT RESULTS ========")

for experiment_name, experiment_results in results.items():

    print(f"\n{experiment_name}")

    print(
        "Initial success rate:",
        np.mean(experiment_results["initial_success_rate"])
    )

    print(
        "Final success rate:",
        np.mean(experiment_results["final_success_rate"])
    )

    print(
        "Initial average steps:",
        np.mean(experiment_results["initial_avg_steps"])
    )

    print(
        "Final average steps:",
        np.mean(experiment_results["final_avg_steps"])
    )
