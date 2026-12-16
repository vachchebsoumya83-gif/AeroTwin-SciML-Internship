
import torch
from model import TemperaturePINN
from collocation import generate_collocation_points
from physics_loss import calculate_physics_loss


model = TemperaturePINN()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

points = generate_collocation_points(1000)

epochs = 100

for epoch in range(epochs):

    optimizer.zero_grad()

    loss = calculate_physics_loss(model, points)

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Physics Loss: {loss.item():.8f}"
        )

print("PINN Training Completed!")

