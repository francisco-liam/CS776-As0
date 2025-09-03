import numpy as np
import matplotlib.pyplot as plt

def generate_initial_solution(upper_bound, lower_bound, dimension):
    """
    Generate an initial solution within the given bounds.

    Parameters:
    upper_bound (float): The upper bound for each dimension.
    lower_bound (float): The lower bound for each dimension.
    dimension (int): The number of dimensions.

    Returns:
    np.ndarray: An array representing the initial solution.
    """
    return np.random.uniform(lower_bound, upper_bound, dimension)

def generate_neighbor_solution(current_solution, step_size, upper_bound, lower_bound):
    """
    Generate a neighboring solution by perturbing the current solution.

    Parameters:
    current_solution (np.ndarray): The current solution.
    step_size (float): The maximum perturbation size.
    upper_bound (float): The upper bound for each dimension.
    lower_bound (float): The lower bound for each dimension.

    Returns:
    np.ndarray: An array representing the neighboring solution.
    """
    perturbation = np.random.uniform(-step_size, step_size, len(current_solution))
    neighbor_solution = current_solution + perturbation
    neighbor_solution = np.clip(neighbor_solution, lower_bound, upper_bound)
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

def run_hill_climber(upper_bound, lower_bound, dimension, step_size, max_iterations, objective_function):
    """
    Run the Hill Climber optimization algorithm.

    Parameters:
    upper_bound (float): The upper bound for each dimension.
    lower_bound (float): The lower bound for each dimension.
    dimension (int): The number of dimensions.
    step_size (float): The maximum perturbation size for generating neighbors.
    max_iterations (int): The maximum number of iterations to perform.
    objective_function (callable): The objective function to minimize.

    Returns:
    tuple: A tuple containing the best solution found, its objective value, and an array of solution values.
    """
    current_solution = generate_initial_solution(upper_bound, lower_bound, dimension)
    current_value = objective_function(current_solution)
    solution_values = []

    for _ in range(max_iterations):
        neighbor_solution = generate_neighbor_solution(current_solution, step_size, upper_bound, lower_bound)
        neighbor_value = objective_function(neighbor_solution)

        if neighbor_value < current_value:
            current_solution = neighbor_solution
            current_value = neighbor_value
        
        solution_values.append(current_value)

    return current_solution, current_value, solution_values

def perform_experiments(num_experiments, upper_bound, lower_bound, dimension, step_size, max_iterations, objective_function):
    """
    Perform multiple experiments of the Hill Climber algorithm and report average results.

    Parameters:
    num_experiments (int): The number of experiments to perform.
    upper_bound (float): The upper bound for each dimension.
    lower_bound (float): The lower bound for each dimension.
    dimension (int): The number of dimensions.
    step_size (float): The maximum perturbation size for generating neighbors.
    max_iterations (int): The maximum number of iterations to perform.
    objective_function (callable): The objective function to minimize.

    Returns:
    tuple: A tuple containing the average best solution and its average objective value across all experiments.
    """
    best_solutions = []
    best_values = []
    iterations_values = []

    for _ in range(num_experiments):
        best_solution, best_value, values_over_iterations = run_hill_climber(upper_bound, lower_bound, dimension, step_size, max_iterations, objective_function)
        best_solutions.append(best_solution)
        best_values.append(best_value)
        iterations_values.append(values_over_iterations)


    avg_best_solution = np.mean(best_solutions, axis=0)
    avg_best_value = np.mean(best_values)
    avg_function_value = np.mean(iterations_values, axis=0)
    standard_deviation = np.std(best_values)

    plt.plot(avg_function_value)
    plt.xlabel('Iteration')
    plt.ylabel('Average Best Function Value')
    plt.title('Average Best Function Value Over Iterations')
    plt.grid()
    plt.show()

    return avg_best_solution, avg_best_value, standard_deviation

if __name__ == "__main__":
    # Parameters
    upper_bound = 5.12
    lower_bound = -5.12
    dimension = 3
    step_size = 0.5
    max_iterations = 1000
    num_experiments = 30

    # Choose the objective function to test
    objective_function = sphere_function  # Change to rosenbrock_function or floor_function as needed

    avg_best_solution, avg_best_value, std_dev = perform_experiments(num_experiments, upper_bound, lower_bound, dimension, step_size, max_iterations, objective_function)

    print(f"Average Best Solution: {avg_best_solution}")
    print(f"Average Best Value: {avg_best_value}")
    print(f"Standard Deviation of Best Values: {std_dev}")