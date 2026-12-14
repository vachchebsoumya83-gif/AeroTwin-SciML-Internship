
from model import TemperaturePINN
from heat_equation import heat_equation_residual
import torch


def main():
    model = TemperaturePINN()

    sample_input = torch.tensor(
        [[0.2, 0.4, 0.6, 1.0]],
        dtype=torch.float32
    )

    prediction = model(sample_input)

    residual = heat_equation_residual(model, sample_input)

    print("AeroTwin Digital Twin")
    print("---------------------")
    print("Input (x, y, z, t):", sample_input.detach())
    print("Predicted Temperature:", prediction.item())
    print("Heat Equation Residual:", residual.item())


if __name__ == "__main__":
    main()
