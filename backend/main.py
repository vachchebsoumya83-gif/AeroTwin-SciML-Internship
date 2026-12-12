
from model import TemperaturePINN
import torch


def main():
    # Create the PINN model
    model = TemperaturePINN()

    # Sample input: x, y, z, time
    sample_input = torch.tensor(
        [[0.2, 0.4, 0.6, 1.0]],
        dtype=torch.float32
    )

    # Predict temperature
    prediction = model(sample_input)

    print("AeroTwin Digital Twin")
    print("---------------------")
    print("Input (x, y, z, t):", sample_input)
    print("Predicted Temperature:", prediction.item())


if __name__ == "__main__":
    main()
