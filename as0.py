import numpy as np
import matplotlib.pyplot as plt
import random
import os
import csv

def set_random_seed(seed=None):
    """
    Set the random seed for reproducibility.

    Parameters:
    seed (int, optional): The seed value to use.
    """
    if seed is not None:
        np.random.seed(seed)

def generate_initial_solution(upper_bound, lower_bound, dimension, precision=None):
    """
    Generate an initial solution within the given bounds.

    Parameters:
    upper_bound (float): The upper bound for each dimension.
    lower_bound (float): The lower bound for each dimension.
    dimension (int): The number of dimensions.
    precision (int, optional): Number of decimal places for the solution.

    Returns:
    np.ndarray: An array representing the initial solution.
    """
    solution = np.random.uniform(lower_bound, upper_bound, dimension)
    if precision is not None:
        solution = np.round(solution, decimals=precision)
    return solution

def generate_neighbor_solution(current_solution, step_size, upper_bound, lower_bound, precision=None):
    """
    Generate a neighboring solution by perturbing the current solution.

    Parameters:
    current_solution (np.ndarray): The current solution.
    step_size (float): The maximum perturbation size.
    upper_bound (float): The upper bound for each dimension.
    lower_bound (float): The lower bound for each dimension.
    precision (int, optional): Number of decimal places for the solution.

    Returns:
    np.ndarray: An array representing the neighboring solution.
    """
    perturbation = np.random.uniform(-step_size, step_size, len(current_solution))
    neighbor_solution = current_solution + perturbation
    neighbor_solution = np.clip(neighbor_solution, lower_bound, upper_bound)
    if precision is not None:
        neighbor_solution = np.round(neighbor_solution, decimals=precision)
    return neighbor_solution

def sphere_function(solution):
    """
    Compute the Sphere function value for a given solution.

    Parameters:
    solution (np.ndarray): The solution for which to compute the function value.

    Returns:
    float: The Sphere function value.
    """
    return np.sum(solution ** 2)

def rosenbrock_function(solution):
    """
    Compute the Rosenbrock function value for a given solution.

    Parameters:
    solution (np.ndarray): The solution for which to compute the function value.

    Returns:
    float: The Rosenbrock function value.
    """
    return np.sum(100.0 * (solution[1:] - solution[:-1]**2.0)**2.0 + (1 - solution[:-1])**2.0)

def floor_function(solution):
    """
    Compute the Floor function value for a given solution.

    Parameters:
    solution (np.ndarray): The solution for which to compute the function value.

    Returns:
    float: The Floor function value.
    """
    return np.sum(np.floor(solution))

def run_hill_climber(upper_bound, lower_bound, dimension, step_size, max_no_improve, objective_function, precision=None):
    """
    Run the Hill Climber optimization algorithm with a stopping criterion based on
    maximum iterations without improvement.

    Parameters:
    upper_bound (float): The upper bound for each dimension.
    lower_bound (float): The lower bound for each dimension.
    dimension (int): The number of dimensions.
    step_size (float): The maximum perturbation size for generating neighbors.
    max_no_improve (int): The maximum number of consecutive iterations without improvement.
    objective_function (callable): The objective function to minimize.
    precision (int, optional): Number of decimal places for the solution.

    Returns:
    tuple: (best_solution, best_value, solution_values, num_iterations)
    """
    current_solution = generate_initial_solution(upper_bound, lower_bound, dimension, precision)
    current_value = objective_function(current_solution)
    solution_values = [current_value]
    no_improve_counter = 0
    num_iterations = 0

    while no_improve_counter < max_no_improve:
        neighbor_solution = generate_neighbor_solution(current_solution, step_size, upper_bound, lower_bound, precision)
        neighbor_value = objective_function(neighbor_solution)
        num_iterations += 1

        if neighbor_value <= current_value:
            current_solution = neighbor_solution
            current_value = neighbor_value
            no_improve_counter = 0
        else:
            no_improve_counter += 1

        solution_values.append(current_value)

    return current_solution, current_value, solution_values, num_iterations

def perform_experiments(num_experiments, upper_bound, lower_bound, dimension, step_size, max_no_improve, objective_function, precision=None):
    """
    Perform multiple experiments of the Hill Climber algorithm and report average results.

    Returns:
    tuple: (avg_best_solution, avg_best_value, standard_deviation, avg_iterations)
    """
    best_solutions = []
    best_values = []
    iterations_values = []
    num_iterations_list = []

    max_length = 0

    # Get function name for file naming and titles
    function_name = objective_function.__name__.replace("_function", "")

    # Run all experiments and collect results
    for _ in range(num_experiments):
        # Set a different random seed for each experiment
        seed = random.randint(0, 2**32 - 1)
        set_random_seed(seed)

        best_solution, best_value, values_over_iterations, num_iterations = run_hill_climber(
            upper_bound, lower_bound, dimension, step_size, max_no_improve, objective_function, precision
        )
        best_solutions.append(best_solution)
        best_values.append(best_value)
        iterations_values.append(values_over_iterations)
        num_iterations_list.append(num_iterations)
        if len(values_over_iterations) > max_length:
            max_length = len(values_over_iterations)

    # Pad all solution value lists to the same length with their last value
    for i in range(len(iterations_values)):
        last_val = iterations_values[i][-1]
        if len(iterations_values[i]) < max_length:
            iterations_values[i] += [last_val] * (max_length - len(iterations_values[i]))

    avg_best_solution = np.mean(best_solutions, axis=0)
    avg_best_value = np.mean(best_values)
    avg_function_value = np.mean(iterations_values, axis=0)
    standard_deviation = np.std(best_values)
    avg_iterations = np.mean(num_iterations_list)

    # --- Save plot as PNG ---
    plots_dir = "plots"
    os.makedirs(plots_dir, exist_ok=True)
    plot_filename = os.path.join(plots_dir, f"{function_name}_average_best_function_value.png")

    # Trim trailing flat region for better visualization
    def find_last_change(arr):
        """Find the last index where the value changes."""
        for i in range(len(arr) - 2, -1, -1):
            if arr[i] != arr[-1]:
                return i + 2  # +2 to include the first occurrence of the last value
        return 1  # At least show the first value

    trim_idx = find_last_change(avg_function_value)
    trimmed_avg_function_value = avg_function_value[:trim_idx]

    plt.figure()
    plt.plot(trimmed_avg_function_value)
    plt.xlabel('Iteration')
    plt.ylabel('Average Best Function Value')
    plt.title(f'Average Best Function Value Over Iterations ({function_name})')
    plt.grid()
    plt.savefig(plot_filename)
    plt.close()

    # --- Save stats as TXT ---
    stats_dir = "stats"
    os.makedirs(stats_dir, exist_ok=True)
    stats_filename = os.path.join(stats_dir, f"{function_name}_experiment_stats.txt")

    with open(stats_filename, mode='w') as txtfile:
        txtfile.write(f"Function: {function_name}\n")
        txtfile.write("Parameters Used:\n")
        txtfile.write(f"  upper_bound: {upper_bound}\n")
        txtfile.write(f"  lower_bound: {lower_bound}\n")
        txtfile.write(f"  dimension: {dimension}\n")
        txtfile.write(f"  step_size: {step_size}\n")
        txtfile.write(f"  max_no_improve: {max_no_improve}\n")
        txtfile.write(f"  num_experiments: {num_experiments}\n")
        txtfile.write(f"  precision: {precision}\n\n")
        txtfile.write(f"Average Best Solution: {avg_best_solution.tolist()}\n")
        txtfile.write(f"Average Best Value: {avg_best_value}\n")
        txtfile.write(f"Standard Deviation of Best Values: {standard_deviation}\n")
        txtfile.write(f"Average Number of Iterations: {avg_iterations:.2f}\n")

    return avg_best_solution, avg_best_value, standard_deviation, avg_iterations

if __name__ == "__main__":
    # Parameters
    upper_bound = 5.12
    lower_bound = -5.12
    dimension = 3
    step_size = 0.05
    max_no_improve = 100  # Maximum iterations without improvement
    num_experiments = 30
    precision = 2
    random_seed = None  # Set to None for random behavior

    set_random_seed(random_seed)

    # Choose the objective function to test
    objective_function = sphere_function  # Change to rosenbrock_function or floor_function as needed

    avg_best_solution, avg_best_value, std_dev, avg_iterations = perform_experiments(
        num_experiments, upper_bound, lower_bound, dimension, step_size, max_no_improve, objective_function, precision
    )

    print(f"Average Best Solution: {avg_best_solution}")
    print(f"Average Best Value: {avg_best_value}")
    print(f"Standard Deviation of Best Values: {std_dev}")
    print(f"Average Number of Iterations: {avg_iterations:.2f}")