import { useEffect, useRef } from 'react'
import type { Point, Tract } from '../engine/chimera'
import { Canvas } from './charts'

export function Profile({ tract, height = 325 }: { tract: Tract; height?: number }) {
  return <Canvas label="CHIMERA 발성 기관 측면 단면" height={height} paint={(ctx, w, h) => {
    const points = [...tract.outer, ...tract.inner, ...tract.nasalCavity, ...tract.tongue]
    const minX = Math.min(...points.map(p => p.x)), maxX = Math.max(...points.map(p => p.x))
    const minY = Math.min(...points.map(p => p.y)), maxY = Math.max(...points.map(p => p.y))
    const scale = Math.min((w - 54) / (maxX - minX), (h - 45) / (maxY - minY))
    const x = (p: Point) => w / 2 + (p.x - (maxX + minX) / 2) * scale
    const y = (p: Point) => h / 2 - (p.y - (maxY + minY) / 2) * scale
    const polygon = (poly: Point[], color: string, fill?: string) => {
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath()
      poly.forEach((p, i) => i === 0 ? ctx.moveTo(x(p), y(p)) : ctx.lineTo(x(p), y(p)))
      if (fill) { ctx.fillStyle = fill; ctx.closePath(); ctx.fill() }
      ctx.stroke()
    }
    polygon(tract.nasalCavity, '#594d96', '#29223e')
    polygon(tract.tongue, '#c374ad', '#512d4a')
    polygon(tract.outer, '#c0b2ef'); polygon(tract.inner, '#c0b2ef')
    polygon(tract.grid.map(p => p.mid), '#ff9961')
    ctx.fillStyle = '#ff9961'
    ctx.beginPath(); ctx.arc(x(tract.glottis), y(tract.glottis), 5, 0, Math.PI * 2); ctx.fill()
    ctx.font = '11px sans-serif'
    ctx.fillText('성문', x(tract.glottis) + 9, y(tract.glottis) + 5)
    ctx.fillStyle = '#d4bdf8'
    const lip = tract.grid.at(-1)?.mid
    if (lip) ctx.fillText('입술', x(lip) - 24, y(lip) + 17)
  }} />
}

export function Tract3D({ tract }: { tract: Tract }) {
  const host = useRef<HTMLDivElement>(null)
  const status = useRef<HTMLParagraphElement>(null)
  useEffect(() => {
    const container = host.current!
    let disposed = false
    let cleanup = () => {}
    void import('three').then(THREE => {
      if (disposed) return
      const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
      renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
      const scene = new THREE.Scene()
      const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 150)
      camera.position.set(2, 1, 38)
      const mesh = new THREE.Group()
      const points = tract.grid.map(({ mid }) => new THREE.Vector3(mid.x, mid.y - 5, 0))
      const vertices: number[] = [], colors: number[] = [], indices: number[] = []
      const rings = 24
      const vocalColors = ['#ff9361', '#bb80fb', '#7258e3', '#e3abff']
      for (const [i, p] of points.entries()) {
        const axis = points[Math.min(points.length - 1, i + 1)].clone().sub(points[Math.max(0, i - 1)]).normalize()
        const radius = Math.sqrt(Math.max(0.008, tract.grid[i].area) / Math.PI)
        const color = new THREE.Color(vocalColors[tract.grid[i].region] ?? vocalColors[2])
        for (let j = 0; j < rings; j++) {
          const angle = (j / rings) * Math.PI * 2
          vertices.push(p.x - axis.y * radius * Math.cos(angle), p.y + axis.x * radius * Math.cos(angle), radius * Math.sin(angle))
          colors.push(color.r, color.g, color.b)
          if (i + 1 < points.length) {
            const a = i * rings + j, b = i * rings + (j + 1) % rings
            indices.push(a, b, a + rings, b, b + rings, a + rings)
          }
        }
      }
      const geometry = new THREE.BufferGeometry()
      geometry.setIndex(indices)
      geometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3))
      geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
      geometry.computeVertexNormals()
      const material = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.58 })
      const tube = new THREE.Mesh(geometry, material)
      const center = new THREE.Box3().setFromObject(tube).getCenter(new THREE.Vector3())
      tube.position.sub(center)
      mesh.add(tube)
      mesh.rotation.y = -0.4
      scene.add(mesh, new THREE.HemisphereLight(0xf4e6ff, 0x5b397a, 2.4))
      const light = new THREE.DirectionalLight(0xffd1a1, 2)
      light.position.set(2, 6, 12)
      scene.add(light)
      const resize = () => {
        camera.aspect = container.clientWidth / 325
        camera.position.z = camera.aspect < 0.95 ? 49 : 38
        camera.updateProjectionMatrix()
        renderer.setSize(container.clientWidth, 325)
        renderer.render(scene, camera)
      }
      let last: number | undefined
      const drag = (e: PointerEvent) => {
        if (last === undefined) return
        mesh.rotation.y += (e.clientX - last) * 0.015
        last = e.clientX
        renderer.render(scene, camera)
      }
      const down = (e: PointerEvent) => { last = e.clientX; renderer.domElement.setPointerCapture(e.pointerId) }
      const up = () => { last = undefined }
      const observation = new ResizeObserver(resize)
      container.appendChild(renderer.domElement)
      observation.observe(container)
      renderer.domElement.setAttribute('aria-label', '드래그하여 회전하는 CHIMERA 성도 단면 3D 모델')
      renderer.domElement.setAttribute('role', 'img')
      renderer.domElement.addEventListener('pointerdown', down)
      renderer.domElement.addEventListener('pointermove', drag)
      renderer.domElement.addEventListener('lostpointercapture', up)
      resize()
      cleanup = () => { observation.disconnect(); geometry.dispose(); material.dispose(); renderer.dispose(); renderer.domElement.remove() }
    }).catch(() => { if (!disposed && status.current) status.current.textContent = 'WebGL을 초기화할 수 없습니다. 측면 단면에서 같은 성도 데이터를 확인하세요.' })
    return () => { disposed = true; cleanup() }
  }, [tract])
  return <div><div ref={host} className="tract-3d" /><p ref={status} className="small muted" /></div>
}
