import numpy as np
import matplotlib.pyplot as plt

def initialize_lattice(N):
    """
    Initialize an N x N lattice with random spins (+1 or -1).
    """
    return np.random.choice([-1, 1], size=(N, N))

def mcmc_step(lattice, beta):
    """
    Perform one Monte Carlo step.
    In one step, we attempt N*N flips to ensure every spin 
    has a chance to be evaluated on average.
    """
    N = lattice.shape[0]
    for _ in range(N * N):
        # Randomly select a spin coordinate (x, y)
        x = np.random.randint(0, N)
        y = np.random.randint(0, N)
        spin = lattice[x, y]
        
        # Get the four nearest neighbor spins.
        # Use modulo % N for Periodic Boundary Conditions.
        neighbors = lattice[(x+1)%N, y] + lattice[(x-1)%N, y] + \
                    lattice[x, (y+1)%N] + lattice[x, (y-1)%N]
        
        # Calculate energy change for flipping this spin (assuming J = 1)
        # delta_E = E_new - E_old = 2 * J * spin * sum(neighbors)
        delta_E = 2 * spin * neighbors
        
        # Metropolis acceptance criterion
        if delta_E < 0:
            # Accept flip if energy decreases
            spin *= -1
        elif np.random.rand() < np.exp(-delta_E * beta):
            # Accept flip with Boltzmann probability if energy increases
            spin *= -1
            
        # Update spin state in the lattice
        lattice[x, y] = spin
        
    return lattice

def simulate_ising_model(N, T, eq_steps):
    """
    Simulate the Ising model to reach thermal equilibrium.
    N: Lattice size (N x N)
    T: System temperature
    eq_steps: Number of iterations to reach equilibrium
    """
    lattice = initialize_lattice(N)
    
    # Calculate beta = 1 / (k_B * T), assuming k_B = 1
    beta = 1.0 / T
    
    print(f"Simulating evolution at temperature T={T}...")
    for step in range(eq_steps):
        mcmc_step(lattice, beta)
        
        # Optional: Print progress
        if (step + 1) % 100 == 0:
            print(f"Completed {step + 1} / {eq_steps} steps")
            
    return lattice

# ==========================================
# Run simulation and visualize
# ==========================================
if __name__ == "__main__":
    # Parameter setup
    N = 64            # Lattice size (64x64)
    eq_steps = 500    # Evolution steps 
    
    # The critical temperature for the 2D Ising model is T_c ≈ 2.269
    temperatures = [1.5, 2.269, 4.0] 
    labels = ['Low Temperature (Ordered)', 
              'Critical Temperature (Fractal)', 
              'High Temperature (Disordered)']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for i, T in enumerate(temperatures):
        # Run simulation
        final_lattice = simulate_ising_model(N, T, eq_steps)
        
        # Plot results
        ax = axes[i]
        # Red represents spin +1, blue represents spin -1
        ax.imshow(final_lattice, cmap='coolwarm', interpolation='nearest')
        ax.set_title(f"T = {T}\n{labels[i]}")
        ax.axis('off')

    plt.tight_layout()
    plt.show()