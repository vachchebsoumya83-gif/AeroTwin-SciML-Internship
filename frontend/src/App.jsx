
import { useMemo } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import * as THREE from 'three'

function TurbineBlade() {

  const geometry = useMemo(() => {

    const shape = new THREE.Shape()

    shape.moveTo(-0.3, -1.4)
    shape.bezierCurveTo(-0.5, -0.5, -0.2, 0.8, 0.1, 1.4)
    shape.bezierCurveTo(0.3, 1.2, 0.5, 0.3, 0.3, -1.4)
    shape.closePath()

    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: 0.15,
      bevelEnabled: true,
      bevelThickness: 0.04,
      bevelSize: 0.04,
      bevelSegments: 3,
      curveSegments: 32
    })

    const positions = geo.attributes.position
    const colors = []

    const colorStops = [
      new THREE.Color('#2563eb'),
      new THREE.Color('#06b6d4'),
      new THREE.Color('#22c55e'),
      new THREE.Color('#eab308'),
      new THREE.Color('#ef4444')
    ]

    const bounds = geo.boundingBox || new THREE.Box3()
    if (!geo.boundingBox) geo.computeBoundingBox()

    const minY = geo.boundingBox.min.y
    const maxY = geo.boundingBox.max.y

    for (let i = 0; i < positions.count; i++) {

      const y = positions.getY(i)

      const value = (y - minY) / (maxY - minY)

      const scaled = value * (colorStops.length - 1)

      const index = Math.min(
        Math.floor(scaled),
        colorStops.length - 2
      )

      const fraction = scaled - index

      const color = colorStops[index].clone().lerp(
        colorStops[index + 1],
        fraction
      )

      colors.push(color.r, color.g, color.b)
    }

    geo.setAttribute(
      'color',
      new THREE.Float32BufferAttribute(colors, 3)
    )

    return geo

  }, [])

  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial
        vertexColors
        metalness={0.4}
        roughness={0.35}
      />
    </mesh>
  )
}

function App() {

  return (
    <div style={{
      width: '100%',
      height: '100vh',
      background: '#0f172a',
      color: 'white',
      textAlign: 'center'
    }}>

      <h1>AeroTwin Digital Twin</h1>
      <p>3D Turbine Blade Temperature Visualization</p>

      <Canvas camera={{ position: [0, 0, 5] }}>

        <ambientLight intensity={1.5} />

        <directionalLight
          position={[3, 3, 5]}
          intensity={2}
        />

        <TurbineBlade />

        <OrbitControls />

      </Canvas>
    </div>
  )
}

export default App
