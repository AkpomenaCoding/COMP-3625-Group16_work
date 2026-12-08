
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
# The world is fixed and testing is greedy, so we don't need many test episodes
EVALUATION_EPISODES = 20
# Test episodes used for each generation when making the curves
CURVE_EPISODES = 10


def create_world():
    return GridWorld(
        size=WORLD_SIZE,
        state_includes_location=False,
        state_includes_sensory=True,
        randomize_each_trial=False
    )


# Seed first so the same world is made every time we run this file
random.seed(0)
np.random.seed(0)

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
        "final_avg_steps": [],
        # Final population after it learns during its lifetime
        "final_learned_success_rate": [],
        "final_learned_avg_steps": []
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


def population_curve(population_history, world, actions):
    # Average greedy success rate of each generation, with NO learning.
    curve = []

    for population in population_history:
        performance = evaluate_population(
            population,
            world,
            actions,
            episodes=CURVE_EPISODES
        )
        curve.append(performance["success_rate"])

    return curve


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
    (
        final_population,
        best_history,
        mean_history,
        generation_results,
        population_history
    ) = ga.genetic_algorithm(
        population,
        world,
        actions,
        generations,
        lifetime_episodes,
        max_steps,
        crossover_prob=0.8,
        exploration_prob=EXPLORATION_PROB
    )

    # Innate (no learning) performance of every generation
    innate_curve = population_curve(population_history, world, actions)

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
        "innate_curve": innate_curve,
        "population_history": population_history,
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

    # Innate performance of every generation (inherited weights, before learning)
    innate_curve = population_curve(original_chromosomes_history, world, actions)

    # Performance of every generation after lifetime learning
    learned_curve = population_curve(learned_chromosomes_history, world, actions)

    # Innate performance of the final population, so it can be compared with GA
    final_innate_performance = evaluate_population(
        final_population,
        world,
        actions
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
    final_learned_performance = {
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
        "final": final_innate_performance,
        "final_learned": final_learned_performance,
        "best_history": best_history,
        "mean_history": mean_history,
        "innate_curve": innate_curve,
        "learned_curve": learned_curve,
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

    # Only GA + RL has results after lifetime learning
    if experiment_name == "GA_RL":
        results[experiment_name]["final_learned_success_rate"].append(
            experiment_result["final_learned"]["success_rate"]
        )

        results[experiment_name]["final_learned_avg_steps"].append(
            experiment_result["final_learned"]["avg_steps"]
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

    for measure, values in experiment_results.items():
        print(measure + ":", np.mean(values))


# ---------- Plots for the Baldwin effect ----------
generation_numbers = range(1, GENERATIONS + 1)

# Average each curve over the seeds
ga_innate = np.mean([item["innate_curve"] for item in histories["GA"]], axis=0)
ga_rl_innate = np.mean([item["innate_curve"] for item in histories["GA_RL"]], axis=0)
ga_rl_learned = np.mean([item["learned_curve"] for item in histories["GA_RL"]], axis=0)

ga_mean_fitness = np.mean([item["mean_history"] for item in histories["GA"]], axis=0)
ga_rl_mean_fitness = np.mean([item["mean_history"] for item in histories["GA_RL"]], axis=0)

plt.figure(figsize=(14, 6))

# Left: innate performance. Baldwin effect = GA + RL innate rises faster than GA,
# and the gap between GA + RL innate and learned gets smaller.
plt.subplot(1, 2, 1)
plt.plot(generation_numbers, ga_innate, label="GA (innate)")
plt.plot(generation_numbers, ga_rl_innate, label="GA + RL (innate, before learning)")
plt.plot(generation_numbers, ga_rl_learned, linestyle="--", label="GA + RL (after learning)")
plt.xlabel("Generation")
plt.ylabel("Greedy success rate")
plt.title("Innate vs learned performance")
plt.legend()
plt.grid(True)

# Right: mean fitness (lifetime reward) per generation
plt.subplot(1, 2, 2)
plt.plot(generation_numbers, ga_mean_fitness, label="GA")
plt.plot(generation_numbers, ga_rl_mean_fitness, label="GA + RL")
plt.xlabel("Generation")
plt.ylabel("Mean lifetime reward (fitness)")
plt.title("Mean fitness per generation")
plt.legend()
plt.grid(True)

plt.savefig("baldwin_effect.png")


# ---------- Weight tracking (main Baldwin test) ----------
# If a weight is LEARNED in early generations and then shows up in the
# INHERITED (starting) weights of later generations, that is the Baldwin effect.

# Each chromosome has one row per action and one column per feature.
# Column 0 is the bias, the other columns follow the order of keys.
def get_weight(chromosome, action, feature):
    row = sorted_actions.index(action)

    if feature == "bias":
        column = 0
    else:
        column = keys.index(feature) + 1

    return chromosome[row][column]


def goal_weight(chromosome):
    # Moving toward the goal when it is sensed.
    # The goal is in the bottom-right corner, so it can only be sensed down or right.
    total = get_weight(chromosome, "down", "goal_down")
    total += get_weight(chromosome, "right", "goal_right")
    return total / 2


def hazard_weight(chromosome):
    # Moving into a hazard when it is sensed (should become negative)
    total = 0
    for direction in sorted_actions:
        total += get_weight(chromosome, direction, "hazard_" + direction)
    return total / len(sorted_actions)


def wall_weight(chromosome):
    # Moving into a wall when it is sensed (wastes a step)
    total = 0
    for direction in sorted_actions:
        total += get_weight(chromosome, direction, "wall_" + direction)
    return total / len(sorted_actions)


def down_right_bias(chromosome):
    # General preference for moving down and right (toward the goal)
    total = get_weight(chromosome, "down", "bias")
    total += get_weight(chromosome, "right", "bias")
    return total / 2


def weight_curve(chromosome_history, measure):
    # Average of the measure over the population, for every generation
    curve = []

    for population in chromosome_history:
        values = []
        for chromosome in population:
            values.append(measure(chromosome))
        curve.append(np.mean(values))

    return curve


def average_over_seeds(experiment_list, history_name, measure):
    curves = []
    for item in experiment_list:
        curves.append(weight_curve(item[history_name], measure))
    return np.mean(curves, axis=0)


weight_measures = {
    "Move toward sensed goal": goal_weight,
    "Move into sensed hazard": hazard_weight,
    "Move into sensed wall": wall_weight,
    "Bias for down/right": down_right_bias
}

plt.figure(figsize=(14, 10))

plot_number = 1

for title, measure in weight_measures.items():

    ga_inherited = average_over_seeds(histories["GA"], "population_history", measure)
    ga_rl_inherited = average_over_seeds(histories["GA_RL"], "original_chromosomes_history", measure)
    ga_rl_learned = average_over_seeds(histories["GA_RL"], "learned_chromosomes_history", measure)

    plt.subplot(2, 2, plot_number)
    plt.plot(generation_numbers, ga_inherited, label="GA (inherited)")
    plt.plot(generation_numbers, ga_rl_inherited, label="GA + RL (inherited, before learning)")
    plt.plot(generation_numbers, ga_rl_learned, linestyle="--", label="GA + RL (after learning)")
    plt.title(title)
    plt.xlabel("Generation")
    plt.ylabel("Average weight")
    plt.grid(True)

    if plot_number == 1:
        plt.legend()

    plot_number += 1

plt.savefig("baldwin_weights.png")
plt.show()
