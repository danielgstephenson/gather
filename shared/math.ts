export function range(a: number, b?: number): number[] {
  if (b == null) return [...Array(a).keys()]
  return [...Array(b - a + 1).keys()].map(i => a + i)
}

export function clamp(a: number, b: number, x: number): number {
  return Math.max(a, Math.min(x, b))
}

export function sum(array: number[]): number {
  let total = 0
  array.forEach(x => {
    total = total + x
  })
  return total
}

export function mul(a: number, v: number[]): number[] {
  return v.map(x => a * x)
}

export function getMagnitude(v: number[]): number {
  const squares = v.map(x => x ** 2)
  return Math.sqrt(sum(squares))
}

export function normalize(v: number[]): number[] {
  const length = getMagnitude(v)
  if (length === 0) return [0, 0]
  return mul(1 / length, v)
}

export function angleToDir(angle: number): number[] {
  return [Math.cos(angle), Math.sin(angle)]
}

export function whichMax(array: number[]): number {
  let indexMax = 0
  let valueMax = array[0]
  array.forEach((value, index) => {
    if (value > valueMax) {
      indexMax = index
      valueMax = value
    }
  })
  return indexMax
}

export function dot(x: number[], y: number[]): number {
  if (x.length !== y.length) {
    throw new Error('x and y must have the same length')
  }
  const products = x.map((_, i) => x[i] * y[i])
  return sum(products)
}

export const actionVectors: number[][] = []
actionVectors.push([0, 0])
range(8).forEach(i => {
  const angle = (2 * Math.PI * i) / 8
  const dir = angleToDir(angle)
  actionVectors.push(dir)
})

export function dirToAction(dir: number[]): number {
  const dots = actionVectors.map(v => dot(dir, v))
  return whichMax(dots)
}
