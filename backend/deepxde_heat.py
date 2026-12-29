
import deepxde as dde
import numpy as np
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# Saved trained model
CHECKPOINT_PATH = (
    Path(__file__).resolve().parent / "aerotwin_pinn-1000.pt"
)

alpha = 0.01


# 3D heat equation
def heat_equation(x, y):

    dT_dt = dde.grad.jacobian(y, x, i=0, j=3)

    d2T_dx2 = dde.grad.hessian(y, x, component=0, i=0, j=0)
    d2T_dy2 = dde.grad.hessian(y, x, component=0, i=1, j=1)
    d2T_dz2 = dde.grad.hessian(y, x, component=0, i=2, j=2)

    return dT_dt - alpha * (
        d2T_dx2 + d2T_dy2 + d2T_dz2
    )


# Spatial and time domains
spatial_domain = dde.geometry.Cuboid(
    [0, 0, 0],
    [1, 1, 1]
)

time_domain = dde.geometry.TimeDomain(0, 1)

geometry = dde.geometry.GeometryXTime(
    spatial_domain,
    time_domain
)


# Initial condition
def initial_temperature(x):

    return (
        np.sin(np.pi * x[:, 0:1])
        * np.sin(np.pi * x[:, 1:2])
        * np.sin(np.pi * x[:, 2:3])
    )


# Boundary condition
def boundary_temperature(x):

    return np.zeros((len(x), 1))


ic = dde.icbc.IC(
    geometry,
    initial_temperature,
    lambda _, on_initial: on_initial
)

bc = dde.icbc.DirichletBC(
    geometry,
    boundary_temperature,
    lambda _, on_boundary: on_boundary
)


# Recreate model structure
data = dde.data.TimePDE(
    geometry,
    heat_equation,
    [ic, bc],
    num_domain=1000,
    num_boundary=200,
    num_initial=200,
    num_test=100
)

net = dde.nn.FNN(
    [4, 64, 64, 64, 1],
    "tanh",
    "Glorot normal"
)

model = dde.Model(data, net)

model.compile(
    "adam",
    lr=0.001
)


# Restore trained weights
if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"PINN checkpoint not found: {CHECKPOINT_PATH}"
    )

model.restore(str(CHECKPOINT_PATH))

print("Trained AeroTwin PINN loaded successfully!")


# Create FastAPI application
app = FastAPI(title="AeroTwin PINN API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Input coordinates
class PredictionInput(BaseModel):

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    z: float = Field(ge=0, le=1)
    t: float = Field(ge=0, le=1)


# Home endpoint
@app.get("/")
def home():

    return {
        "message": "AeroTwin PINN API is running!"
    }


# Temperature prediction endpoint
@app.post("/predict")
def predict_temperature(input_data: PredictionInput):

    coordinates = np.array(
        [[
            input_data.x,
            input_data.y,
            input_data.z,
            input_data.t
        ]],
        dtype=np.float32
    )

    try:
        prediction = model.predict(coordinates)

        return {
            "temperature": float(prediction[0][0]),
            "coordinates": coordinates[0].tolist()
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
