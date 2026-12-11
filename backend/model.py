
import torch
import torch.nn as nn


class TemperaturePINN(nn.Module):

    def __init__(self):
        super(TemperaturePINN, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 1)
        )

    def forward(self, inputs):
        temperature = self.network(inputs)
        return temperature


if __name__ == "__main__":

    model = TemperaturePINN()

    # Sample input: x, y, z, time
    sample_input = torch.tensor(
        [[0.2, 0.4, 0.6, 1.0]],
        dtype=torch.float32
    )

    prediction = model(sample_input)

    print("AeroTwin Temperature Prediction")
    print("Input (x, y, z, t):", sample_input)
    print("Predicted Temperature:", prediction.item())
