
import deepxde as dde
import numpy as np

# Thermal diffusivity (illustrative value)
alpha = 0.01


# Define the 3D heat equation
def heat_equation(x, y):

    # Temperature derivative with respect to time
    dT_dt = dde.grad.jacobian(y, x, i=0, j=3)

    # Second-order spatial derivatives
    d2T_dx2 = dde.grad.hessian(y, x, component=0, i=0, j=0)
    d2T_dy2 = dde.grad.hessian(y, x, component=0, i=1, j=1)
    d2T_dz2 = dde.grad.hessian(y, x, component=0, i=2, j=2)

    # Heat equation residual
    return dT_dt - alpha * (
        d2T_dx2 + d2T_dy2 + d2T_dz2
    )


# Define the 3D spatial domain
spatial_domain = dde.geometry.Cuboid(
    [0, 0, 0],
    [1, 1, 1]
)

# Define the time domain
time_domain = dde.geometry.TimeDomain(0, 1)

# Combine space and time
geometry = dde.geometry.GeometryXTime(
    spatial_domain,
    time_domain
)


print("AeroTwin - DeepXDE Heat Equation")
print("--------------------------------")
print("Spatial domain: 3D")
print("Time domain: 0 to 1")
print("Thermal diffusivity:", alpha)
print("Heat equation defined successfully!")
