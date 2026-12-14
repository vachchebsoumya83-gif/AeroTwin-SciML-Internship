
import torch


def heat_equation_residual(model, inputs, alpha=0.01):

    inputs.requires_grad_(True)

    temperature = model(inputs)

    gradients = torch.autograd.grad(
        temperature,
        inputs,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True
    )[0]

    dT_dt = gradients[:, 3:4]

    dT_dx = gradients[:, 0:1]
    dT_dy = gradients[:, 1:2]
    dT_dz = gradients[:, 2:3]

    d2T_dx2 = torch.autograd.grad(
        dT_dx, inputs,
        grad_outputs=torch.ones_like(dT_dx),
        create_graph=True
    )[0][:, 0:1]

    d2T_dy2 = torch.autograd.grad(
        dT_dy, inputs,
        grad_outputs=torch.ones_like(dT_dy),
        create_graph=True
    )[0][:, 1:2]

    d2T_dz2 = torch.autograd.grad(
        dT_dz, inputs,
        grad_outputs=torch.ones_like(dT_dz),
        create_graph=True
    )[0][:, 2:3]

    residual = dT_dt - alpha * (
        d2T_dx2 + d2T_dy2 + d2T_dz2
    )

    return residual
