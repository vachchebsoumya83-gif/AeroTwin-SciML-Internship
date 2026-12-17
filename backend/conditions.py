
import torch
import math


# Initial temperature condition
def initial_temperature(points):

    x = points[:, 0:1]
    y = points[:, 1:2]
    z = points[:, 2:3]

    temperature = (
        torch.sin(math.pi * x)
        * torch.sin(math.pi * y)
        * torch.sin(math.pi * z)
    )

    return temperature


# Generate points on the six boundary faces
def generate_boundary_points(n_points=1000):

    points = torch.rand(n_points, 4)

    for i in range(n_points):

        axis = torch.randint(0, 3, (1,)).item()
        side = torch.randint(0, 2, (1,)).item()

        points[i, axis] = float(side)

    return points.requires_grad_(True)


# Boundary temperature condition
def boundary_temperature(points):

    temperature = torch.zeros(
        (points.shape[0], 1),
        dtype=torch.float32
    )

    return temperature


# Testing the conditions
if __name__ == "__main__":

    initial_points = torch.rand(1000, 4)

    initial_temp = initial_temperature(initial_points)

    boundary_points = generate_boundary_points(1000)

    boundary_temp = boundary_temperature(boundary_points)

    print("AeroTwin Initial and Boundary Conditions")
    print("----------------------------------------")

    print("Initial Temperature Shape:", initial_temp.shape)
    print("Boundary Points Shape:", boundary_points.shape)
    print("Boundary Temperature Shape:", boundary_temp.shape)

    print("Sample Initial Temperatures:")
    print(initial_temp[:5])

    print("Sample Boundary Temperatures:")
    print(boundary_temp[:5])
