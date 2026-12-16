
import torch
from heat_equation import heat_equation_residual


def calculate_physics_loss(model, collocation_points):

    residual = heat_equation_residual(
        model,
        collocation_points
    )

    loss = torch.mean(residual ** 2)

    return loss
from model import TemperaturePINN
from collocation import generate_collocation_points


if __name__ == "__main__":

    model = TemperaturePINN()

    points = generate_collocation_points(1000)

    loss = calculate_physics_loss(model, points)

    print("AeroTwin Physics Loss")
    print("---------------------")
    print("Physics Loss:", loss.item())