
import numpy as np

# Illustrative thermal diffusivity
alpha = 0.01


# Analytical solution of the 3D heat equation
def analytical_temperature(x, y, z, t):

    temperature = (
        np.exp(-3 * alpha * np.pi**2 * t)
        * np.sin(np.pi * x)
        * np.sin(np.pi * y)
        * np.sin(np.pi * z)
    )

    return temperature


# Test the analytical solution
if __name__ == "__main__":

    x = 0.5
    y = 0.5
    z = 0.5
    t = 0.1

    result = analytical_temperature(x, y, z, t)

    print("AeroTwin - Analytical Heat Solution")
    print("-----------------------------------")
    print("Position:", x, y, z)
    print("Time:", t)
    print("Expected Temperature:", result)
