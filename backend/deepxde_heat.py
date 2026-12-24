
import deepxde as dde
import numpy as np
from pathlib import Path

# Thermal diffusivity (illustrative value)
alpha = 0.01

# Checkpoint save location
CHECKPOINT_PATH = Path(__file__).resolve().parent / "aerotwin_pinn"


# Define the 3D heat equation
def heat_equation(x, y):

    dT_dt = dde.grad.jacobian(y, x, i=0, j=3)

    d2T_dx2 = dde.grad.hessian(y, x, component=0, i=0, j=0)
    d2T_dy2 = dde.grad.hessian(y, x, component=0, i=1, j=1)
    d2T_dz2 = dde.grad.hessian(y, x, component=0, i=2, j=2)

    return dT_dt - alpha * (
        d2T_dx2 + d2T_dy2 + d2T_dz2
    )


# Define 3D spatial domain
spatial_domain = dde.geometry.Cuboid(
    [0, 0, 0],
    [1, 1, 1]
)

# Define time domain
time_domain = dde.geometry.TimeDomain(0, 1)

# Combine space and time
geometry = dde.geometry.GeometryXTime(
    spatial_domain,
    time_domain
)


# Initial temperature condition
def initial_temperature(x):

    return (
        np.sin(np.pi * x[:, 0:1])
        * np.sin(np.pi * x[:, 1:2])
        * np.sin(np.pi * x[:, 2:3])
    )


# Boundary temperature condition
def boundary_temperature(x):

    return np.zeros((len(x), 1))


# Define initial condition
ic = dde.icbc.IC(
    geometry,
    initial_temperature,
    lambda _, on_initial: on_initial
)


# Define boundary condition
bc = dde.icbc.DirichletBC(
    geometry,
    boundary_temperature,
    lambda _, on_boundary: on_boundary
)


# Create DeepXDE training data
data = dde.data.TimePDE(
    geometry,
    heat_equation,
    [ic, bc],
    num_domain=1000,
    num_boundary=200,
    num_initial=200,
    num_test=100
)


# Create DeepXDE neural network
net = dde.nn.FNN(
    [4, 64, 64, 64, 1],
    "tanh",
    "Glorot normal"
)


# Create DeepXDE model
model = dde.Model(data, net)


# Compile the model
model.compile(
    "adam",
    lr=0.001
)

print("DeepXDE Model Compiled Successfully!")


# Train the PINN model
losshistory, train_state = model.train(
    iterations=1000
)

print("\nAeroTwin DeepXDE Training Completed!")


# Save the trained PINN model
saved_path = model.save(str(CHECKPOINT_PATH))

print("\nTrained PINN model saved successfully!")
print("Checkpoint location:", saved_path)


# Analytical validation
from analytical_solution import analytical_temperature

# Generate 100 random test points
np.random.seed(42)

test_points = np.random.uniform(
    0, 1, size=(100, 4)
)


# PINN predictions
pinn_predictions = model.predict(test_points)


# Analytical temperatures
expected_temperatures = analytical_temperature(
    test_points[:, 0],
    test_points[:, 1],
    test_points[:, 2],
    test_points[:, 3]
).reshape(-1, 1)


# Calculate prediction errors
errors = np.abs(
    pinn_predictions - expected_temperatures
)


# Calculate error metrics
mae = np.mean(errors)
max_error = np.max(errors)


print("\nAnalytical Validation Results")
print("--------------------------------")
print("Number of test points:", len(test_points))
print("Mean Absolute Error:", mae)
print("Maximum Absolute Error:", max_error)
