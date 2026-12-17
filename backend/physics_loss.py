
import torch
from heat_equation import heat_equation_residual
from conditions import initial_temperature, boundary_temperature


# Physics loss
def calculate_physics_loss(model, collocation_points):

    residual = heat_equation_residual(
        model,
        collocation_points
    )

    return torch.mean(residual ** 2)


# Initial condition loss
def calculate_initial_loss(model, initial_points):

    predicted = model(initial_points)
    actual = initial_temperature(initial_points)

    return torch.mean((predicted - actual) ** 2)


# Boundary condition loss
def calculate_boundary_loss(model, boundary_points):

    predicted = model(boundary_points)
    actual = boundary_temperature(boundary_points)

    return torch.mean((predicted - actual) ** 2)


# Combined total loss
def calculate_total_loss(
    model,
    collocation_points,
    initial_points,
    boundary_points
):

    physics_loss = calculate_physics_loss(
        model, collocation_points
    )

    initial_loss = calculate_initial_loss(
        model, initial_points
    )

    boundary_loss = calculate_boundary_loss(
        model, boundary_points
    )

    total_loss = physics_loss + initial_loss + boundary_loss

    return total_loss, physics_loss, initial_loss, boundary_loss
