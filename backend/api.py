
import deepxde as dde
import numpy as np

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# --------------------------------
# 1. Heat equation
# --------------------------------

alpha = 0.01


def heat_equation(inputs, temperature):
    dT_dt = dde.grad.jacobian(temperature, inputs, i=0, j=3)

    d2T_dx2 = dde.grad.hessian(temperature, inputs, component=0, i=0, j=0)
    d2T_dy2 = dde.grad.hessian(temperature, inputs, component=0, i=1, j=1)
    d2T_dz2 = dde.grad.hessian(temperature, inputs, component=0, i=2, j=2)

    return dT_dt - alpha * (d2T_dx2 + d2T_dy2 + d2T_dz2)


# --------------------------------
# 2. Initial and boundary conditions
# --------------------------------

geometry = dde.geometry.Cuboid([0, 0, 0], [1, 1, 1])
time_domain = dde.geometry.TimeDomain(0, 1)
geometry_time = dde.geometry.GeometryXTime(geometry, time_domain)


def initial_temperature(x):
    return (
        np.sin(np.pi * x[:, 0:1])
        * np.sin(np.pi * x[:, 1:2])
        * np.sin(np.pi * x[:, 2:3])
    )


initial_condition = dde.icbc.IC(
    geometry_time,
    initial_temperature,
    lambda _, on_initial: on_initial
)

boundary_condition = dde.icbc.DirichletBC(
    geometry_time,
    lambda x: 0,
    lambda _, on_boundary: on_boundary
)


# --------------------------------
# 3. Load trained PINN model
# --------------------------------

data = dde.data.TimePDE(
    geometry_time,
    heat_equation,
    [boundary_condition, initial_condition],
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
model.compile("adam", lr=0.001)

CHECKPOINT_PATH = (
    Path(__file__).resolve().parent / "aerotwin_pinn-1000.pt"
)

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Model checkpoint not found: {CHECKPOINT_PATH}"
    )

model.restore(str(CHECKPOINT_PATH))

print("Trained AeroTwin PINN loaded successfully!")


# --------------------------------
# 4. FastAPI application
# --------------------------------

app = FastAPI(title="AeroTwin PINN API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------
# 5. Input models
# --------------------------------

class PredictionInput(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    z: float = Field(ge=0, le=1)
    t: float = Field(ge=0, le=1)


class BatchPredictionRequest(BaseModel):
    points: list[PredictionInput]


class SensorRequest(BaseModel):
    time: float = Field(ge=0, le=1)


# --------------------------------
# 6. Home endpoint
# --------------------------------

@app.get("/")
def home():
    return {"message": "AeroTwin PINN API is running!"}


# --------------------------------
# 7. Single prediction
# --------------------------------

@app.post("/predict")
def predict(input_data: PredictionInput):
    try:
        inputs = np.array(
            [[input_data.x, input_data.y, input_data.z, input_data.t]],
            dtype=np.float32
        )

        prediction = model.predict(inputs)

        return {
            "temperature": float(prediction[0][0]),
            "coordinates": inputs[0].tolist()
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --------------------------------
# 8. Batch predictions
# --------------------------------

@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest):
    try:
        if not request.points:
            raise HTTPException(
                status_code=400,
                detail="Please provide at least one point."
            )

        inputs = np.array(
            [
                [point.x, point.y, point.z, point.t]
                for point in request.points
            ],
            dtype=np.float32
        )

        predictions = model.predict(inputs).reshape(-1)

        return {"temperatures": predictions.tolist()}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --------------------------------
# 9. Virtual sensor monitoring
# --------------------------------

@app.post("/sensors")
def get_sensor_readings(request: SensorRequest):
    try:
        sensor_locations = [
            {
                "sensor_id": "S1",
                "label": "Lower Blade",
                "x": 0.5,
                "y": 0.25,
                "z": 0.5
            },
            {
                "sensor_id": "S2",
                "label": "Middle Blade",
                "x": 0.5,
                "y": 0.50,
                "z": 0.5
            },
            {
                "sensor_id": "S3",
                "label": "Upper Blade",
                "x": 0.5,
                "y": 0.75,
                "z": 0.5
            }
        ]

        inputs = np.array(
            [
                [
                    sensor["x"],
                    sensor["y"],
                    sensor["z"],
                    request.time
                ]
                for sensor in sensor_locations
            ],
            dtype=np.float32
        )

        predictions = model.predict(inputs).reshape(-1)

        readings = []

        for sensor, temperature in zip(sensor_locations, predictions):
            readings.append({
                **sensor,
                "temperature": float(temperature)
            })

        return {
            "time": request.time,
            "unit": "normalized model output (not Celsius or Kelvin)",
            "sensors": readings
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
