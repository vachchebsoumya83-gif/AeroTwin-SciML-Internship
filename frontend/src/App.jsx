
import {
  useMemo,
  useState,
  useEffect,
  useCallback
} from 'react'

import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import * as THREE from 'three'

const API_URL = 'http://127.0.0.1:8000'


function TurbineBlade({ time, onTemperatureUpdate }) {

  const geometry = useMemo(() => {
    const shape = new THREE.Shape()

    shape.moveTo(-0.3, -1.4)
    shape.bezierCurveTo(-0.5, -0.5, -0.2, 0.8, 0.1, 1.4)
    shape.bezierCurveTo(0.3, 1.2, 0.5, 0.3, 0.3, -1.4)
    shape.closePath()

    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: 0.18,
      bevelEnabled: true,
      bevelThickness: 0.05,
      bevelSize: 0.05,
      bevelSegments: 5,
      curveSegments: 48
    })

    const positions = geo.attributes.position

    for (let i = 0; i < positions.count; i++) {
      const x = positions.getX(i)
      const y = positions.getY(i)
      const z = positions.getZ(i)

      const progress = (y + 1.4) / 2.8
      const twist = (progress - 0.5) * 0.5
      const taper = 0.75 + 0.25 * Math.sin(progress * Math.PI)

      const centerZ = 0.09
      const relativeZ = z - centerZ

      const rotatedX =
        x * Math.cos(twist) -
        relativeZ * Math.sin(twist)

      const rotatedZ =
        x * Math.sin(twist) +
        relativeZ * Math.cos(twist)

      positions.setXYZ(
        i,
        rotatedX * taper,
        y,
        rotatedZ + centerZ
      )
    }

    positions.needsUpdate = true
    geo.computeVertexNormals()
    geo.computeBoundingBox()

    const colors = new Float32Array(positions.count * 3)

    for (let i = 0; i < positions.count; i++) {
      colors[i * 3] = 0.7
      colors[i * 3 + 1] = 0.7
      colors[i * 3 + 2] = 0.7
    }

    geo.setAttribute(
      'color',
      new THREE.BufferAttribute(colors, 3)
    )

    return geo
  }, [])

  useEffect(() => {
    let cancelled = false

    async function updateTemperature() {
      try {
        onTemperatureUpdate({
          loading: true,
          error: ''
        })

        const positions = geometry.attributes.position
        const bounds = geometry.boundingBox
        const points = []

        for (let i = 0; i < positions.count; i++) {
          const x = positions.getX(i)
          const y = positions.getY(i)
          const z = positions.getZ(i)

          points.push({
            x: (x - bounds.min.x) /
              (bounds.max.x - bounds.min.x),

            y: (y - bounds.min.y) /
              (bounds.max.y - bounds.min.y),

            z: (z - bounds.min.z) /
              (bounds.max.z - bounds.min.z),

            t: time
          })
        }

        const response = await fetch(
          `${API_URL}/predict/batch`,
          {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json'
            },
            body: JSON.stringify({ points })
          }
        )

        if (!response.ok) {
          throw new Error('Temperature prediction failed')
        }

        const result = await response.json()
        const temperatures = result.temperatures

        if (
          !temperatures ||
          temperatures.length !== positions.count ||
          temperatures.some(v => !Number.isFinite(v))
        ) {
          throw new Error('Invalid prediction data')
        }

        if (cancelled) return

        const minTemp = Math.min(...temperatures)
        const maxTemp = Math.max(...temperatures)

        const colorStops = [
          new THREE.Color('#2563eb'),
          new THREE.Color('#06b6d4'),
          new THREE.Color('#22c55e'),
          new THREE.Color('#eab308'),
          new THREE.Color('#ef4444')
        ]

        const colors = geometry.attributes.color

        for (let i = 0; i < temperatures.length; i++) {
          const value =
            (temperatures[i] - minTemp) /
            Math.max(maxTemp - minTemp, 0.000001)

          const scaled = value * 4
          const index = Math.min(Math.floor(scaled), 3)
          const fraction = scaled - index

          const color = colorStops[index].clone().lerp(
            colorStops[index + 1],
            fraction
          )

          colors.setXYZ(i, color.r, color.g, color.b)
        }

        colors.needsUpdate = true

        onTemperatureUpdate({
          loading: false,
          error: '',
          min: minTemp,
          max: maxTemp,
          current:
            temperatures.reduce((a, b) => a + b, 0) /
            temperatures.length
        })

      } catch (error) {
        if (!cancelled) {
          console.error(error)

          onTemperatureUpdate({
            loading: false,
            error: error.message
          })
        }
      }
    }

    updateTemperature()

    return () => {
      cancelled = true
    }

  }, [geometry, time, onTemperatureUpdate])

  return (
    <group>
      <mesh geometry={geometry}>
        <meshStandardMaterial
          vertexColors
          metalness={0.65}
          roughness={0.3}
          side={THREE.DoubleSide}
        />
      </mesh>

      <mesh position={[0, -1.48, 0.09]}>
        <cylinderGeometry args={[0.28, 0.32, 0.18, 48]} />
        <meshStandardMaterial
          color="#94a3b8"
          metalness={0.85}
          roughness={0.25}
        />
      </mesh>

      <mesh position={[0, -1.38, 0.09]}>
        <torusGeometry args={[0.23, 0.035, 12, 48]} />
        <meshStandardMaterial
          color="#cbd5e1"
          metalness={0.9}
          roughness={0.2}
        />
      </mesh>
    </group>
  )
}


function App() {

  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)

  const [temperature, setTemperature] = useState({
    loading: true,
    error: '',
    min: 0,
    max: 0,
    current: 0
  })

  // Virtual sensor state
  const [sensors, setSensors] = useState([])
  const [sensorLoading, setSensorLoading] = useState(true)
  const [sensorError, setSensorError] = useState('')

  const modelTime = time / 10

  const updateTemperature = useCallback((data) => {
    setTemperature(data)
  }, [])

  // Fetch virtual sensor predictions when simulation time changes
  useEffect(() => {
    let cancelled = false

    async function fetchSensors() {
      try {
        setSensorLoading(true)
        setSensorError('')

        const response = await fetch(`${API_URL}/sensors`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json'
          },
          body: JSON.stringify({
            time: modelTime
          })
        })

        if (!response.ok) {
          throw new Error('Unable to fetch sensor readings')
        }

        const result = await response.json()

        if (cancelled) return

        setSensors(result.sensors || [])
        setSensorLoading(false)

      } catch (error) {
        if (!cancelled) {
          setSensorError(error.message)
          setSensorLoading(false)
        }
      }
    }

    fetchSensors()

    return () => {
      cancelled = true
    }

  }, [modelTime])

  // Automatic playback
  useEffect(() => {
    if (!playing) return

    const interval = setInterval(() => {
      setTime(previous => {
        if (previous >= 10) {
          setPlaying(false)
          return 10
        }

        return Math.min(previous + 0.1, 10)
      })
    }, 300)

    return () => clearInterval(interval)

  }, [playing])

  const resetSimulation = () => {
    setPlaying(false)
    setTime(0)
  }

  const formatValue = value => Number(value).toFixed(4)

  return (
    <div style={{
      minHeight: '100vh',
      background: '#080f1e',
      color: 'white',
      fontFamily: 'Arial, sans-serif'
    }}>

      {/* HEADER */}
      <header style={{
        padding: '20px 30px',
        borderBottom: '1px solid #263449',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center'
      }}>
        <div>
          <h1 style={{ margin: 0, fontSize: '25px' }}>
            AeroTwin
          </h1>

          <p style={{ color: '#94a3b8', margin: '6px 0 0' }}>
            Physics-Informed Digital Twin
          </p>
        </div>

        <div style={{ color: '#22c55e', fontSize: '13px' }}>
          ● PINN MODEL DASHBOARD
        </div>
      </header>

      {/* DASHBOARD */}
      <div style={{
        display: 'flex',
        flexWrap: 'wrap',
        gap: '20px',
        padding: '25px'
      }}>

        {/* 3D VIEW */}
        <main style={{
          flex: '1 1 550px',
          minWidth: 0
        }}>
          <div style={{
            background: '#111c30',
            border: '1px solid #263449',
            borderRadius: '12px',
            padding: '20px'
          }}>
            <h2 style={{ marginTop: 0 }}>
              3D Turbine Blade
            </h2>

            <p style={{ color: '#94a3b8', fontSize: '13px' }}>
              PINN-based thermal visualization
            </p>

            <div style={{ height: '480px' }}>
              <Canvas camera={{ position: [0, 0, 5], fov: 45 }}>
                <color attach="background" args={['#111c30']} />

                <ambientLight intensity={1.2} />

                <directionalLight
                  position={[3, 4, 5]}
                  intensity={2.5}
                />

                <directionalLight
                  position={[-4, 1, -3]}
                  intensity={1.5}
                />

                <pointLight
                  position={[0, -2, 3]}
                  intensity={1}
                />

                <TurbineBlade
                  time={modelTime}
                  onTemperatureUpdate={updateTemperature}
                />

                <OrbitControls
                  enableZoom
                  enableRotate
                  minDistance={2}
                  maxDistance={9}
                />
              </Canvas>
            </div>

            {/* TEMPERATURE LEGEND */}
            <div style={{ marginTop: '10px' }}>
              <p style={{
                fontSize: '13px',
                color: '#cbd5e1'
              }}>
                PINN Temperature Distribution
              </p>

              <div style={{
                height: '13px',
                borderRadius: '10px',
                background: 'linear-gradient(to right, #2563eb, #06b6d4, #22c55e, #eab308, #ef4444)'
              }} />

              <div style={{
                display: 'flex',
                justifyContent: 'space-between',
                color: '#94a3b8',
                fontSize: '12px',
                marginTop: '7px'
              }}>
                <span>Low</span>
                <span>Medium</span>
                <span>High</span>
              </div>
            </div>
          </div>
        </main>

        {/* SIDEBAR */}
        <aside style={{
          flex: '0 1 290px',
          minWidth: '260px',
          display: 'flex',
          flexDirection: 'column',
          gap: '18px'
        }}>

          {/* TEMPERATURE MONITOR */}
          <section style={{
            background: '#111c30',
            border: '1px solid #263449',
            borderRadius: '12px',
            padding: '20px'
          }}>
            <h2 style={{ fontSize: '19px', marginTop: 0 }}>
              Temperature Monitor
            </h2>

            <p style={{
              fontSize: '12px',
              color: '#94a3b8'
            }}>
              Normalized PINN model output
            </p>

            <div style={{
              background: '#1e293b',
              borderRadius: '9px',
              padding: '16px',
              marginTop: '15px'
            }}>
              <p style={{ color: '#94a3b8', fontSize: '13px' }}>
                Average Output
              </p>

              <h2 style={{
                color: '#38bdf8',
                fontSize: '27px',
                margin: '5px 0'
              }}>
                {temperature.loading
                  ? 'Loading...'
                  : formatValue(temperature.current)}
              </h2>
            </div>

            <div style={{
              display: 'flex',
              gap: '10px',
              marginTop: '12px'
            }}>
              <div style={{
                flex: 1,
                background: '#1e293b',
                padding: '12px',
                borderRadius: '8px'
              }}>
                <p style={{ color: '#94a3b8', fontSize: '12px' }}>
                  Minimum
                </p>

                <strong style={{ color: '#38bdf8' }}>
                  {temperature.loading
                    ? '--'
                    : formatValue(temperature.min)}
                </strong>
              </div>

              <div style={{
                flex: 1,
                background: '#1e293b',
                padding: '12px',
                borderRadius: '8px'
              }}>
                <p style={{ color: '#94a3b8', fontSize: '12px' }}>
                  Maximum
                </p>

                <strong style={{ color: '#fb7185' }}>
                  {temperature.loading
                    ? '--'
                    : formatValue(temperature.max)}
                </strong>
              </div>
            </div>

            {temperature.error && (
              <p style={{ color: '#f87171', fontSize: '12px' }}>
                API Error: {temperature.error}
              </p>
            )}
          </section>

          {/* VIRTUAL SENSOR MONITORING */}
          <section style={{
            background: '#111c30',
            border: '1px solid #263449',
            borderRadius: '12px',
            padding: '20px'
          }}>
            <h2 style={{ fontSize: '19px', marginTop: 0 }}>
              Virtual Sensor Monitoring
            </h2>

            <p style={{
              fontSize: '12px',
              color: '#94a3b8'
            }}>
              PINN predictions at three blade positions
            </p>

            {sensorLoading && (
              <p style={{ color: '#facc15', fontSize: '13px' }}>
                Fetching sensor readings...
              </p>
            )}

            {sensorError && (
              <p style={{ color: '#f87171', fontSize: '13px' }}>
                Sensor API Error: {sensorError}
              </p>
            )}

            {!sensorLoading && !sensorError && sensors.map(sensor => (
              <div
                key={sensor.sensor_id}
                style={{
                  background: '#1e293b',
                  borderRadius: '9px',
                  padding: '13px',
                  marginTop: '12px',
                  borderLeft: '4px solid #38bdf8'
                }}
              >
                <div style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center'
                }}>
                  <strong style={{ color: '#38bdf8' }}>
                    {sensor.sensor_id}
                  </strong>

                  <span style={{
                    fontSize: '11px',
                    color: '#22c55e'
                  }}>
                    ● Connected
                  </span>
                </div>

                <p style={{
                  color: '#cbd5e1',
                  fontSize: '13px',
                  margin: '7px 0'
                }}>
                  {sensor.label}
                </p>

                <h3 style={{
                  color: '#facc15',
                  fontSize: '21px',
                  margin: '5px 0'
                }}>
                  {formatValue(sensor.temperature)}
                </h3>

                <p style={{
                  color: '#94a3b8',
                  fontSize: '11px',
                  marginBottom: 0
                }}>
                  Position: ({sensor.x}, {sensor.y}, {sensor.z})
                </p>
              </div>
            ))}

            <p style={{
              color: '#94a3b8',
              fontSize: '11px',
              marginTop: '13px'
            }}>
              Values are normalized model predictions, not actual
              hardware measurements or temperatures in °C.
            </p>
          </section>

          {/* SIMULATION CONTROL */}
          <section style={{
            background: '#111c30',
            border: '1px solid #263449',
            borderRadius: '12px',
            padding: '20px'
          }}>
            <h2 style={{ fontSize: '19px', marginTop: 0 }}>
              Simulation Control
            </h2>

            <p style={{
              color: '#94a3b8',
              fontSize: '13px'
            }}>
              Heat Propagation Time
            </p>

            <h2 style={{
              color: '#38bdf8',
              fontSize: '28px'
            }}>
              {time.toFixed(1)} seconds
            </h2>

            <input
              type="range"
              min="0"
              max="10"
              step="0.1"
              value={time}
              onChange={e => {
                setPlaying(false)
                setTime(Number(e.target.value))
              }}
              style={{
                width: '100%',
                accentColor: '#38bdf8'
              }}
            />

            <div style={{
              display: 'flex',
              justifyContent: 'space-between',
              color: '#94a3b8',
              fontSize: '12px'
            }}>
              <span>0 seconds</span>
              <span>10 seconds</span>
            </div>

            <div style={{
              display: 'flex',
              gap: '10px',
              marginTop: '20px'
            }}>
              <button
                onClick={() => {
                  if (time >= 10) setTime(0)
                  setPlaying(true)
                }}
                disabled={playing}
                style={{
                  flex: 1,
                  padding: '11px',
                  background: '#16a34a',
                  color: 'white',
                  border: 'none',
                  borderRadius: '7px',
                  cursor: 'pointer'
                }}
              >
                ▶ Play
              </button>

              <button
                onClick={() => setPlaying(false)}
                disabled={!playing}
                style={{
                  flex: 1,
                  padding: '11px',
                  background: '#eab308',
                  color: '#111827',
                  border: 'none',
                  borderRadius: '7px',
                  cursor: 'pointer'
                }}
              >
                ❚❚ Pause
              </button>
            </div>

            <button
              onClick={resetSimulation}
              style={{
                marginTop: '10px',
                width: '100%',
                padding: '11px',
                background: '#2563eb',
                color: 'white',
                border: 'none',
                borderRadius: '7px',
                cursor: 'pointer'
              }}
            >
              ↻ Reset Simulation
            </button>
          </section>

          {/* MODEL STATUS */}
          <section style={{
            background: '#111c30',
            border: '1px solid #263449',
            borderRadius: '12px',
            padding: '18px'
          }}>
            <h3 style={{ marginTop: 0 }}>
              Model Status
            </h3>

            <p style={{
              color: temperature.error
                ? '#f87171'
                : temperature.loading
                  ? '#facc15'
                  : '#22c55e',
              fontSize: '13px'
            }}>
              ● {temperature.error
                ? 'Connection Error'
                : temperature.loading
                  ? 'Fetching Predictions'
                  : 'PINN Prediction Received'}
            </p>

            <p style={{ color: '#94a3b8', fontSize: '12px' }}>
              Backend: FastAPI
            </p>

            <p style={{ color: '#94a3b8', fontSize: '12px' }}>
              Model: DeepXDE + PyTorch
            </p>
          </section>

        </aside>
      </div>

      <footer style={{
        textAlign: 'center',
        padding: '15px',
        color: '#64748b',
        fontSize: '12px'
      }}>
        AeroTwin | Physics-Informed Neural Network Thermal Simulation
      </footer>

    </div>
  )
}

export default App
