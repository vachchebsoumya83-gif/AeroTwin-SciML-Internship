
import torch

from model import TemperaturePINN
from collocation import generate_collocation_points
from conditions import generate_boundary_points
from physics_loss import calculate_total_loss


# Create PINN model
model = TemperaturePINN()

# Adam optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Generate physics collocation points
collocation_points = generate_collocation_points(1000)

# Generate initial points (starting time = 0)
initial_points = torch.rand(1000, 4)
initial_points[:, 3] = 0.0

# Generate boundary points
boundary_points = generate_boundary_points(1000)

# Training
epochs = 100

for epoch in range(epochs):

    optimizer.zero_grad()

    total_loss, physics_loss, initial_loss, boundary_loss = (
        calculate_total_loss(
            model,
            collocation_points,
            initial_points,
            boundary_points
        )
    )

    total_loss.backward()

    optimizer.step()

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Total: {total_loss.item():.8f} | "
            f"Physics: {physics_loss.item():.8f} | "
            f"Initial: {initial_loss.item():.8f} | "
            f"Boundary: {boundary_loss.item():.8f}"
        )

print("\nAeroTwin PINN Training Completed!")
