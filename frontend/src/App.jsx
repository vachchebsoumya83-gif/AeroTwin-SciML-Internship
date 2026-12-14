
import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import * as THREE from 'three'

function TurbineBlade() {
  const shape = new THREE.Shape()

  shape.moveTo(-0.3, -1.4)
  shape.bezierCurveTo(-0.5, -0.5, -0.2, 0.8, 0.1, 1.4)
  shape.bezierCurveTo(0.3, 1.2, 0.5, 0.3, 0.3, -1.4)
  shape.closePath()

  const geometry = new THREE.ExtrudeGeometry(shape, {
    depth: 0.15,
    bevelEnabled: true,
    bevelThickness: 0.04,
    bevelSize: 0.04,
    bevelSegments: 3
  })

  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial
        color="#38bdf8"
        metalness={0.7}
        roughness={0.3}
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
      <p>3D Turbine Blade Visualization</p>

      <Canvas camera={{ position: [0, 0, 5] }}>
        <ambientLight intensity={1.5} />
        <directionalLight position={[3, 3, 5]} intensity={2} />

        <TurbineBlade />

        <OrbitControls />
      </Canvas>
    </div>
  )
}

export default App
