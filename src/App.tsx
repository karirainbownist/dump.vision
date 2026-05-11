import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

type Orientation = 'portrait' | 'landscape' | 'square'
type LayoutMode = 'editorial' | 'bento' | 'freestack'
type ClusterMode = 'off' | 'subjects' | 'textures' | 'free'
type BackgroundPreset = 'white' | 'off-white' | 'black' | 'transparent' | 'custom'
type ThemeMode = 'light' | 'dark'
type PaletteMode = 'pick' | 'complementary' | 'contrary' | 'random'
type ExportFormat = 'png' | 'jpg' | 'svg'
type ResizeHandle = 'nw' | 'ne' | 'sw' | 'se'

type ImportantRegionKind = 'face' | 'subject' | 'contrast' | 'accent' | 'fallback'

interface DominantColor {
  hex: string
  h: number
  s: number
  l: number
  weight: number
}

interface ImportantRegion {
  x: number
  y: number
  width: number
  height: number
  kind: ImportantRegionKind
  priority: number
}

interface ImageAnalysis {
  dominantColors: DominantColor[]
  tags: string[]
  textureTag: string
  importantRegions: ImportantRegion[]
  detailScore: number
  brightness: number
  contrast: number
}

interface ImageObject {
  id: string
  type: 'image'
  src: string
  fileName: string
  width: number
  height: number
  orientation: Orientation
  x: number
  y: number
  displayWidth: number
  displayHeight: number
  zIndex: number
  isHero: boolean
  locked: boolean
  tags: string[]
  dominantColors: DominantColor[]
  importantRegions: ImportantRegion[]
  textureTag: string
  detailScore: number
  brightness: number
  contrast: number
  clusterKey?: string
}

interface PaletteObject {
  id: string
  type: 'palette'
  label: string
  x: number
  y: number
  displayWidth: number
  displayHeight: number
  zIndex: number
  locked: boolean
  colors: string[]
}

interface GradientObject {
  id: string
  type: 'gradient'
  label: string
  x: number
  y: number
  displayWidth: number
  displayHeight: number
  zIndex: number
  locked: boolean
  colors: string[]
}

type BoardObject = ImageObject | PaletteObject | GradientObject

interface LayoutSettings {
  layoutMode: LayoutMode
  bentoGap: number
  sortByColor: boolean
  contentAware: boolean
  showSafeRegions: boolean
  clusterMode: ClusterMode
  backgroundPreset: BackgroundPreset
  backgroundColor: string
}

interface ViewportState {
  x: number
  y: number
  zoom: number
}

type InteractionState =
  | {
      kind: 'pan'
      startClientX: number
      startClientY: number
      startViewportX: number
      startViewportY: number
    }
  | {
      kind: 'drag'
      objectId: string
      startWorldX: number
      startWorldY: number
      startX: number
      startY: number
    }
  | {
      kind: 'resize'
      objectId: string
      handle: ResizeHandle
      startWorldX: number
      startWorldY: number
      startWidth: number
      startHeight: number
      startX: number
      startY: number
      aspectRatio: number
    }

interface ClusterLabel {
  key: string
  label: string
  x: number
  y: number
}

const X_GUIDES = [100, 240, 420, 620, 820, 1040]
const Y_GUIDES = [80, 200, 360, 540, 700]
const IMAGE_ACCEPT = 'image/jpeg,image/png,image/webp,image/gif'
const DEFAULT_SETTINGS: LayoutSettings = {
  layoutMode: 'editorial',
  bentoGap: 12,
  sortByColor: false,
  contentAware: true,
  showSafeRegions: false,
  clusterMode: 'off',
  backgroundPreset: 'black',
  backgroundColor: '#111111',
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value))
}

function lerp(min: number, max: number, amount: number) {
  return min + (max - min) * amount
}

function round(value: number, precision = 2) {
  return Number(value.toFixed(precision))
}

function createId(prefix: string) {
  return `${prefix}_${crypto.randomUUID()}`
}

function hashString(input: string) {
  let hash = 2166136261
  for (let index = 0; index < input.length; index += 1) {
    hash ^= input.charCodeAt(index)
    hash = Math.imul(hash, 16777619)
  }
  return hash >>> 0
}

function seededValue(seed: string) {
  return (hashString(seed) % 1000) / 1000
}

function classifyOrientation(width: number, height: number): Orientation {
  if (height > width * 1.15) return 'portrait'
  if (width > height * 1.15) return 'landscape'
  return 'square'
}

function rgbToHex(r: number, g: number, b: number) {
  return `#${[r, g, b]
    .map((channel) => clamp(Math.round(channel), 0, 255).toString(16).padStart(2, '0'))
    .join('')}`
}

function hexToRgb(hex: string) {
  const sanitized = hex.replace('#', '')
  const source = sanitized.length === 3 ? sanitized.split('').map((part) => part + part).join('') : sanitized
  const value = Number.parseInt(source, 16)
  return {
    r: (value >> 16) & 255,
    g: (value >> 8) & 255,
    b: value & 255,
  }
}

function rgbToHsl(r: number, g: number, b: number) {
  const nr = r / 255
  const ng = g / 255
  const nb = b / 255
  const max = Math.max(nr, ng, nb)
  const min = Math.min(nr, ng, nb)
  const lightness = (max + min) / 2
  const delta = max - min
  let hue = 0
  let saturation = 0

  if (delta !== 0) {
    saturation = lightness > 0.5 ? delta / (2 - max - min) : delta / (max + min)
    switch (max) {
      case nr:
        hue = (ng - nb) / delta + (ng < nb ? 6 : 0)
        break
      case ng:
        hue = (nb - nr) / delta + 2
        break
      default:
        hue = (nr - ng) / delta + 4
        break
    }
    hue /= 6
  }

  return {
    h: round(hue * 360, 1),
    s: round(saturation * 100, 1),
    l: round(lightness * 100, 1),
  }
}

function hslToHex(h: number, s: number, l: number) {
  const hue = ((h % 360) + 360) % 360
  const saturation = clamp(s, 0, 100) / 100
  const lightness = clamp(l, 0, 100) / 100

  const chroma = (1 - Math.abs(2 * lightness - 1)) * saturation
  const segment = hue / 60
  const x = chroma * (1 - Math.abs((segment % 2) - 1))
  let r = 0
  let g = 0
  let b = 0

  if (segment >= 0 && segment < 1) {
    r = chroma
    g = x
  } else if (segment < 2) {
    r = x
    g = chroma
  } else if (segment < 3) {
    g = chroma
    b = x
  } else if (segment < 4) {
    g = x
    b = chroma
  } else if (segment < 5) {
    r = x
    b = chroma
  } else {
    r = chroma
    b = x
  }

  const m = lightness - chroma / 2
  return rgbToHex((r + m) * 255, (g + m) * 255, (b + m) * 255)
}

function distanceBetweenColors(a: string, b: string) {
  const colorA = hexToRgb(a)
  const colorB = hexToRgb(b)
  return Math.hypot(colorA.r - colorB.r, colorA.g - colorB.g, colorA.b - colorB.b)
}

function snapToNearestGuide(value: number, guides: number[]) {
  return guides.reduce((closest, guide) => {
    return Math.abs(guide - value) < Math.abs(closest - value) ? guide : closest
  }, guides[0] ?? value)
}

function getBoardBackground(settings: LayoutSettings) {
  if (settings.backgroundPreset === 'custom') return settings.backgroundColor
  if (settings.backgroundPreset === 'white') return '#fbfbf8'
  if (settings.backgroundPreset === 'off-white') return '#efece5'
  if (settings.backgroundPreset === 'transparent') return 'transparent'
  return '#111111'
}

function formatClusterLabel(value: string) {
  return value.replace(/[-_/]+/g, ' ')
}

function isImageObject(object: BoardObject): object is ImageObject {
  return object.type === 'image'
}

function isPaletteObject(object: BoardObject): object is PaletteObject {
  return object.type === 'palette'
}

function isGradientObject(object: BoardObject): object is GradientObject {
  return object.type === 'gradient'
}

function getObjectBounds(object: BoardObject) {
  return {
    minX: object.x,
    minY: object.y,
    maxX: object.x + object.displayWidth,
    maxY: object.y + object.displayHeight,
  }
}

function getBoardBounds(objects: BoardObject[]) {
  if (objects.length === 0) {
    return { minX: 0, minY: 0, maxX: 1200, maxY: 900, width: 1200, height: 900 }
  }

  const bounds = objects.reduce(
    (accumulator, object) => {
      const next = getObjectBounds(object)
      return {
        minX: Math.min(accumulator.minX, next.minX),
        minY: Math.min(accumulator.minY, next.minY),
        maxX: Math.max(accumulator.maxX, next.maxX),
        maxY: Math.max(accumulator.maxY, next.maxY),
      }
    },
    {
      minX: Number.POSITIVE_INFINITY,
      minY: Number.POSITIVE_INFINITY,
      maxX: Number.NEGATIVE_INFINITY,
      maxY: Number.NEGATIVE_INFINITY,
    },
  )

  return {
    ...bounds,
    width: bounds.maxX - bounds.minX,
    height: bounds.maxY - bounds.minY,
  }
}

function normalizeZIndices<T extends BoardObject>(objects: T[]) {
  return [...objects]
    .sort((left, right) => left.zIndex - right.zIndex)
    .map((object, index) => ({ ...object, zIndex: index + 1 })) as T[]
}

function moveObjectInStack<T extends BoardObject>(objects: T[], objectId: string, direction: 'forward' | 'backward') {
  const sorted = [...objects].sort((left, right) => left.zIndex - right.zIndex)
  const index = sorted.findIndex((object) => object.id === objectId)
  if (index === -1) return objects

  const swapIndex = direction === 'forward' ? index + 1 : index - 1
  if (swapIndex < 0 || swapIndex >= sorted.length) return objects

  ;[sorted[index], sorted[swapIndex]] = [sorted[swapIndex], sorted[index]]
  return normalizeZIndices(sorted)
}

function bringToFront<T extends BoardObject>(objects: T[], objectId: string) {
  const maxZ = Math.max(0, ...objects.map((object) => object.zIndex))
  return normalizeZIndices(
    objects.map((object) => (object.id === objectId ? { ...object, zIndex: maxZ + 1 } : object)),
  )
}

function inferSubjectTags(fileName: string) {
  const source = fileName.toLowerCase()
  const tags = new Set<string>()

  const dictionary: Array<[string, string]> = [
    ['face', 'portrait'],
    ['portrait', 'portrait'],
    ['skin', 'portrait'],
    ['person', 'portrait'],
    ['hand', 'hands'],
    ['fabric', 'material'],
    ['cloth', 'material'],
    ['metal', 'material'],
    ['stone', 'material'],
    ['wood', 'material'],
    ['room', 'interior'],
    ['interior', 'interior'],
    ['chair', 'object'],
    ['product', 'object'],
    ['car', 'motion'],
    ['race', 'motion'],
    ['water', 'water'],
    ['sea', 'water'],
    ['flower', 'organic'],
    ['plant', 'organic'],
    ['leaf', 'organic'],
    ['grid', 'graphic'],
    ['graphic', 'graphic'],
    ['type', 'graphic'],
  ]

  dictionary.forEach(([token, tag]) => {
    if (source.includes(token)) tags.add(tag)
  })

  if (tags.size === 0) tags.add('misc')
  return [...tags]
}

async function loadImageElement(src: string) {
  const image = new Image()
  image.decoding = 'async'
  image.src = src
  await image.decode()
  return image
}

async function getImageAnalysis(src: string, width: number, height: number, fileName: string) {
  const image = await loadImageElement(src)
  const canvas = document.createElement('canvas')
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) {
    return {
      dominantColors: [],
      tags: inferSubjectTags(fileName),
      textureTag: 'smooth',
      importantRegions: [],
      detailScore: 0.3,
      brightness: 50,
      contrast: 25,
    } satisfies ImageAnalysis
  }

  const longestSide = Math.max(width, height)
  const sampleWidth = Math.max(16, Math.round((width / longestSide) * 64))
  const sampleHeight = Math.max(16, Math.round((height / longestSide) * 64))
  canvas.width = sampleWidth
  canvas.height = sampleHeight
  context.drawImage(image, 0, 0, sampleWidth, sampleHeight)
  const { data } = context.getImageData(0, 0, sampleWidth, sampleHeight)

  const colorBuckets = new Map<string, { count: number; r: number; g: number; b: number }>()
  const gridSize = 3
  const gridMetrics = Array.from({ length: gridSize * gridSize }, () => ({
    detail: 0,
    saturation: 0,
    count: 0,
  }))

  let luminanceTotal = 0
  let luminanceSquared = 0
  let saturationTotal = 0
  let detailTotal = 0

  for (let y = 0; y < sampleHeight; y += 1) {
    for (let x = 0; x < sampleWidth; x += 1) {
      const index = (y * sampleWidth + x) * 4
      const alpha = data[index + 3]
      if (alpha < 40) continue

      const r = data[index]
      const g = data[index + 1]
      const b = data[index + 2]
      const quantized = `${Math.round(r / 32)}-${Math.round(g / 32)}-${Math.round(b / 32)}`
      const bucket = colorBuckets.get(quantized)
      if (bucket) {
        bucket.count += 1
        bucket.r += r
        bucket.g += g
        bucket.b += b
      } else {
        colorBuckets.set(quantized, { count: 1, r, g, b })
      }

      const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
      const maxChannel = Math.max(r, g, b)
      const minChannel = Math.min(r, g, b)
      const saturation = maxChannel === 0 ? 0 : ((maxChannel - minChannel) / maxChannel) * 100
      luminanceTotal += luminance
      luminanceSquared += luminance ** 2
      saturationTotal += saturation

      const rightIndex = x < sampleWidth - 1 ? index + 4 : index
      const downIndex = y < sampleHeight - 1 ? index + sampleWidth * 4 : index
      const horizontalContrast =
        Math.abs(r - data[rightIndex]) +
        Math.abs(g - data[rightIndex + 1]) +
        Math.abs(b - data[rightIndex + 2])
      const verticalContrast =
        Math.abs(r - data[downIndex]) +
        Math.abs(g - data[downIndex + 1]) +
        Math.abs(b - data[downIndex + 2])
      const detail = horizontalContrast + verticalContrast
      detailTotal += detail

      const cellX = Math.min(gridSize - 1, Math.floor((x / sampleWidth) * gridSize))
      const cellY = Math.min(gridSize - 1, Math.floor((y / sampleHeight) * gridSize))
      const metric = gridMetrics[cellY * gridSize + cellX]
      metric.detail += detail
      metric.saturation += saturation
      metric.count += 1
    }
  }

  const pixelCount = Math.max(1, data.length / 4)
  const averageLuminance = luminanceTotal / pixelCount
  const variance = luminanceSquared / pixelCount - averageLuminance ** 2
  const contrast = Math.sqrt(Math.max(0, variance))
  const dominantColors = [...colorBuckets.values()]
    .sort((left, right) => right.count - left.count)
    .slice(0, 5)
    .map((bucket) => {
      const r = bucket.r / bucket.count
      const g = bucket.g / bucket.count
      const b = bucket.b / bucket.count
      const hsl = rgbToHsl(r, g, b)
      return {
        hex: rgbToHex(r, g, b),
        h: hsl.h,
        s: hsl.s,
        l: hsl.l,
        weight: bucket.count / pixelCount,
      }
    })

  const importantRegions = gridMetrics
    .map((metric, index) => {
      const cellWidth = 1 / gridSize
      const cellHeight = 1 / gridSize
      const x = (index % gridSize) * cellWidth
      const y = Math.floor(index / gridSize) * cellHeight
      const detailScore = metric.count > 0 ? metric.detail / metric.count : 0
      const saturationScore = metric.count > 0 ? metric.saturation / metric.count : 0
      const combined = detailScore * 0.65 + saturationScore * 0.35

      return {
        x,
        y,
        width: cellWidth,
        height: cellHeight,
        kind: saturationScore > 34 ? 'accent' : 'contrast',
        priority: combined,
      } satisfies ImportantRegion
    })
    .sort((left, right) => right.priority - left.priority)
    .slice(0, 2)
    .filter((region) => region.priority > 45)

  const tags = inferSubjectTags(fileName)
  const portraitFallback =
    classifyOrientation(width, height) === 'portrait'
      ? [
          {
            x: 0.16,
            y: 0.08,
            width: 0.68,
            height: 0.34,
            kind: tags.includes('portrait') ? 'face' : 'fallback',
            priority: 120,
          } satisfies ImportantRegion,
        ]
      : [
          {
            x: 0.2,
            y: 0.2,
            width: 0.6,
            height: 0.44,
            kind: 'subject',
            priority: 90,
          } satisfies ImportantRegion,
        ]

  const detailScore = clamp((detailTotal / pixelCount) / 180, 0, 1)
  let textureTag = 'smooth'
  if (detailScore > 0.75) textureTag = 'noisy'
  else if (detailScore > 0.58) textureTag = 'geometric'
  else if (detailScore > 0.42) textureTag = 'organic'
  else if (contrast < 22) textureTag = 'flat'

  return {
    dominantColors,
    tags,
    textureTag,
    importantRegions: [...importantRegions, ...portraitFallback],
    detailScore: round(detailScore, 3),
    brightness: round((averageLuminance / 255) * 100, 1),
    contrast: round((contrast / 255) * 100, 1),
  } satisfies ImageAnalysis
}

function getHeroWidth(image: ImageObject, variant: number) {
  if (image.orientation === 'portrait') return round(lerp(520, 600, variant))
  if (image.orientation === 'landscape') return round(lerp(610, 700, variant))
  return round(lerp(560, 640, variant))
}

function getSupportWidth(image: ImageObject, layoutMode: LayoutMode, variant: number) {
  const adjustment = layoutMode === 'bento' ? 0.08 : layoutMode === 'freestack' ? -0.04 : 0
  if (image.orientation === 'portrait') return round(lerp(180, 300, clamp(variant + adjustment, 0, 1)))
  if (image.orientation === 'landscape')
    return round(lerp(300, 440, clamp(variant + adjustment, 0, 1)))
  return round(lerp(240, 360, clamp(variant + adjustment, 0, 1)))
}

function getScaledSize(image: ImageObject, width: number) {
  return {
    width,
    height: round(width * (image.height / image.width)),
  }
}

function getClusterKey(image: ImageObject, mode: ClusterMode) {
  if (mode === 'off') return 'board'
  if (mode === 'subjects') return image.tags[0] ?? 'misc'
  if (mode === 'textures') return image.textureTag || 'texture'

  const firstColor = image.dominantColors[0]
  const hueBand = firstColor ? (firstColor.h >= 180 ? 'cool' : 'warm') : 'neutral'
  const brightnessBand = image.brightness >= 55 ? 'bright' : 'dark'
  return `${hueBand}-${brightnessBand}`
}

function scoreForColorSort(image: ImageObject) {
  const first = image.dominantColors[0]
  if (!first) return Number.MAX_SAFE_INTEGER
  return first.h + first.l / 100 + first.s / 1000
}

function getProtectedRects(image: ImageObject) {
  return image.importantRegions.map((region) => ({
    minX: image.x + image.displayWidth * region.x,
    minY: image.y + image.displayHeight * region.y,
    maxX: image.x + image.displayWidth * (region.x + region.width),
    maxY: image.y + image.displayHeight * (region.y + region.height),
    kind: region.kind,
  }))
}

function rectsIntersect(
  first: { minX: number; minY: number; maxX: number; maxY: number },
  second: { minX: number; minY: number; maxX: number; maxY: number },
) {
  return !(
    first.maxX <= second.minX ||
    first.minX >= second.maxX ||
    first.maxY <= second.minY ||
    first.minY >= second.maxY
  )
}

function avoidProtectedRegions(candidate: ImageObject, placed: ImageObject[]) {
  const candidateRect = {
    minX: candidate.x,
    minY: candidate.y,
    maxX: candidate.x + candidate.displayWidth,
    maxY: candidate.y + candidate.displayHeight,
  }

  let nextX = candidate.x
  let nextY = candidate.y

  placed.forEach((placedImage) => {
    getProtectedRects(placedImage).forEach((protectedRect) => {
      if (!rectsIntersect(candidateRect, protectedRect)) return
      nextX += protectedRect.kind === 'face' ? 48 : 28
      nextY += protectedRect.kind === 'face' ? 20 : 12
    })
  })

  return { ...candidate, x: nextX, y: nextY }
}

function buildEditorialPosition(
  index: number,
  hero: { x: number; y: number; width: number; height: number },
  size: { width: number; height: number },
  templateIndex: number,
) {
  const variants = [
    [
      { x: hero.x - size.width + 44, y: hero.y + 56 },
      { x: snapToNearestGuide(100, X_GUIDES), y: snapToNearestGuide(hero.y + 24, Y_GUIDES) },
      { x: snapToNearestGuide(hero.x + hero.width + 32, X_GUIDES), y: 80 },
      { x: hero.x + 44, y: hero.y + hero.height - size.height + 30 },
      { x: hero.x - size.width * 0.24, y: 80 },
      { x: hero.x + hero.width - size.width * 0.18, y: hero.y + hero.height - 22 },
    ],
    [
      { x: hero.x - size.width - 30, y: hero.y - 14 },
      { x: hero.x + hero.width - size.width * 0.46, y: 80 },
      { x: snapToNearestGuide(100, X_GUIDES), y: hero.y + 160 },
      { x: hero.x + 48, y: hero.y + hero.height + 20 },
      { x: snapToNearestGuide(hero.x + hero.width + 12, X_GUIDES), y: hero.y + 90 },
      { x: snapToNearestGuide(hero.x - 20, X_GUIDES), y: hero.y + hero.height - size.height * 0.5 },
    ],
    [
      { x: hero.x - size.width * 0.36, y: hero.y + hero.height - size.height * 0.3 },
      { x: hero.x + hero.width - size.width * 0.22, y: hero.y - 24 },
      { x: snapToNearestGuide(100, X_GUIDES), y: 80 },
      { x: snapToNearestGuide(hero.x + 40, X_GUIDES), y: hero.y + hero.height + 34 },
      { x: snapToNearestGuide(hero.x + hero.width + 24, X_GUIDES), y: hero.y + 156 },
      { x: snapToNearestGuide(hero.x - size.width * 0.4, X_GUIDES), y: 540 },
    ],
  ]

  const template = variants[templateIndex % variants.length]
  return template[index % template.length]
}

function buildFreestackPosition(
  index: number,
  hero: { x: number; y: number; width: number; height: number },
  size: { width: number; height: number },
) {
  const positions = [
    { x: hero.x - size.width + 74, y: hero.y + 26 },
    { x: hero.x + hero.width - size.width * 0.15, y: hero.y - 36 },
    { x: hero.x + 32, y: hero.y + hero.height - size.height * 0.24 },
    { x: hero.x + hero.width - size.width * 0.34, y: hero.y + hero.height - size.height * 0.42 },
    { x: hero.x - size.width * 0.22, y: hero.y - size.height * 0.18 },
    { x: hero.x + hero.width + 34, y: hero.y + 178 },
  ]

  return positions[index % positions.length]
}

function buildBentoPosition(
  index: number,
  clusterOrigin: { x: number; y: number },
  gap: number,
) {
  const column = index % 3
  const row = Math.floor(index / 3)
  const columnOffsets = [0, 360 + gap, 720 + gap * 2]
  const rowOffsets = [0, 260 + gap, 520 + gap * 2, 780 + gap * 3]

  return {
    x: clusterOrigin.x + columnOffsets[column],
    y: clusterOrigin.y + rowOffsets[row % rowOffsets.length],
  }
}

function composeMoodboard(images: ImageObject[], settings: LayoutSettings, seed: number) {
  if (images.length === 0) return [] as ImageObject[]

  const inputImages = [...images]
  const heroId = inputImages.find((image) => image.isHero)?.id ?? inputImages[0]?.id
  const sortedImages = settings.sortByColor
    ? [...inputImages].sort((left, right) => scoreForColorSort(left) - scoreForColorSort(right))
    : inputImages

  const byCluster = new Map<string, ImageObject[]>()
  sortedImages.forEach((image) => {
    const clusterKey = getClusterKey(image, settings.clusterMode)
    const next = byCluster.get(clusterKey) ?? []
    next.push({ ...image, clusterKey })
    byCluster.set(clusterKey, next)
  })

  const clusters = [...byCluster.entries()]
  const composed: ImageObject[] = []
  let zCounter = 1

  clusters.forEach(([clusterKey, clusterImages], clusterIndex) => {
    const clusterHero =
      clusterImages.find((image) => image.id === heroId) ??
      clusterImages[0] ??
      sortedImages.find((image) => image.id === heroId) ??
      sortedImages[0]

    if (!clusterHero) return

    const clusterOrigin = {
      x: 60 + (clusterIndex % 2) * 1320,
      y: 60 + Math.floor(clusterIndex / 2) * 1040,
    }
    const templateIndex = (seed + clusterIndex) % 3
    const heroVariant = seededValue(`${clusterHero.id}-${seed}-hero`)
    const heroWidth = getHeroWidth(clusterHero, heroVariant)
    const heroSize = getScaledSize(clusterHero, heroWidth)
    const heroAnchorByTemplate = [
      { x: clusterOrigin.x + 460, y: clusterOrigin.y + 120 },
      { x: clusterOrigin.x + 240, y: clusterOrigin.y + 200 },
      { x: clusterOrigin.x + 420, y: clusterOrigin.y + 80 },
    ][templateIndex]
    const hero: ImageObject = {
      ...clusterHero,
      clusterKey,
      isHero: clusterHero.id === heroId,
      x: snapToNearestGuide(heroAnchorByTemplate.x - clusterOrigin.x, X_GUIDES) + clusterOrigin.x,
      y: snapToNearestGuide(heroAnchorByTemplate.y - clusterOrigin.y, Y_GUIDES) + clusterOrigin.y,
      displayWidth: heroSize.width,
      displayHeight: heroSize.height,
      zIndex: zCounter + 10,
    }

    const placedImages: ImageObject[] = [hero]
    composed.push(hero)
    zCounter += 1

    clusterImages
      .filter((image) => image.id !== hero.id)
      .forEach((image, index) => {
        const width = getSupportWidth(image, settings.layoutMode, seededValue(`${image.id}-${seed}-${index}`))
        const size = getScaledSize(image, width)
        const basePosition =
          settings.layoutMode === 'bento'
            ? buildBentoPosition(index, clusterOrigin, settings.bentoGap)
            : settings.layoutMode === 'freestack'
              ? buildFreestackPosition(index, heroSizeToRect(hero), size)
              : buildEditorialPosition(index, heroSizeToRect(hero), size, templateIndex)

        const snapped = {
          x:
            settings.layoutMode === 'bento'
              ? snapToNearestGuide(basePosition.x - clusterOrigin.x, X_GUIDES) + clusterOrigin.x
              : basePosition.x,
          y:
            settings.layoutMode === 'bento'
              ? snapToNearestGuide(basePosition.y - clusterOrigin.y, Y_GUIDES) + clusterOrigin.y
              : basePosition.y,
        }

        const candidate = {
          ...image,
          clusterKey,
          isHero: false,
          x: round(snapped.x),
          y: round(snapped.y),
          displayWidth: size.width,
          displayHeight: size.height,
          zIndex: zCounter + index,
        } satisfies ImageObject

        const resolved = settings.contentAware ? avoidProtectedRegions(candidate, placedImages) : candidate
        placedImages.push(resolved)
        composed.push(resolved)
      })

    zCounter += clusterImages.length + 2
  })

  return normalizeZIndices(composed)
}

function heroSizeToRect(image: ImageObject) {
  return {
    x: image.x,
    y: image.y,
    width: image.displayWidth,
    height: image.displayHeight,
  }
}

function collectPaletteBasis(images: ImageObject[]) {
  const buckets = new Map<string, { count: number; hex: string }>()
  images.forEach((image) => {
    image.dominantColors.forEach((color) => {
      const bucketKey = `${Math.round(color.h / 18)}-${Math.round(color.s / 20)}-${Math.round(color.l / 20)}`
      const bucket = buckets.get(bucketKey)
      if (bucket) bucket.count += color.weight
      else buckets.set(bucketKey, { count: color.weight, hex: color.hex })
    })
  })

  return [...buckets.values()]
    .sort((left, right) => right.count - left.count)
    .map((bucket) => bucket.hex)
    .slice(0, 8)
}

function buildPaletteColors(images: ImageObject[], mode: PaletteMode, startColor: string) {
  const basis = collectPaletteBasis(images)
  const seed = startColor || basis[0] || '#c4c4c4'
  if (mode === 'pick') {
    return [seed, ...basis.filter((color) => color !== seed).slice(0, 4)]
  }

  if (mode === 'complementary') {
    const seedRgb = hexToRgb(seed)
    const seedHsl = rgbToHsl(seedRgb.r, seedRgb.g, seedRgb.b)
    const complement = hslToHex(seedHsl.h + 180, Math.max(seedHsl.s - 4, 18), seedHsl.l)
    return [seed, complement, ...basis.filter((color) => color !== seed).slice(0, 3)]
  }

  if (mode === 'contrary') {
    const farthest = [...basis].sort(
      (left, right) => distanceBetweenColors(right, seed) - distanceBetweenColors(left, seed),
    )
    return [seed, ...(farthest.length ? farthest : ['#111111', '#f3f3f3']).slice(0, 4)]
  }

  const rotated = basis.length > 0 ? [...basis.slice(1), basis[0]] : []
  return [seed, ...rotated].slice(0, 5)
}

function buildGradientColors(images: ImageObject[], count: number, mode: PaletteMode, startColor: string) {
  return buildPaletteColors(images, mode, startColor).slice(0, count)
}

function getViewportFit(bounds: ReturnType<typeof getBoardBounds>, width: number, height: number): ViewportState {
  const padding = 160
  const zoom = clamp(Math.min((width - padding) / bounds.width, (height - padding) / bounds.height), 0.35, 1.2)
  return {
    zoom,
    x: round(width / 2 - (bounds.minX + bounds.width / 2) * zoom),
    y: round(height / 2 - (bounds.minY + bounds.height / 2) * zoom),
  }
}

function deriveClusterLabels(images: ImageObject[], mode: ClusterMode) {
  if (mode === 'off') return [] as ClusterLabel[]

  const grouped = new Map<string, ImageObject[]>()
  images.forEach((image) => {
    if (!image.clusterKey) return
    const next = grouped.get(image.clusterKey) ?? []
    next.push(image)
    grouped.set(image.clusterKey, next)
  })

  return [...grouped.entries()].map(([key, group]) => {
    const bounds = getBoardBounds(group)
    return {
      key,
      label: formatClusterLabel(key),
      x: bounds.minX,
      y: bounds.minY - 26,
    }
  })
}

function clientToWorld(
  clientX: number,
  clientY: number,
  element: HTMLDivElement | null,
  viewport: ViewportState,
) {
  const rect = element?.getBoundingClientRect()
  if (!rect) return { x: 0, y: 0 }
  return {
    x: (clientX - rect.left - viewport.x) / viewport.zoom,
    y: (clientY - rect.top - viewport.y) / viewport.zoom,
  }
}

function escapeXml(value: string) {
  return value
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&apos;')
}

async function blobUrlToDataUrl(src: string) {
  const response = await fetch(src)
  const blob = await response.blob()
  return await new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(reader.error)
    reader.readAsDataURL(blob)
  })
}

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 500)
}

async function exportBoard(
  objects: BoardObject[],
  clusterLabels: ClusterLabel[],
  background: string,
  format: ExportFormat,
) {
  const bounds = getBoardBounds(objects)
  const padding = 32
  const width = Math.ceil(bounds.width + padding * 2)
  const height = Math.ceil(bounds.height + padding * 2)
  const offsetX = padding - bounds.minX
  const offsetY = padding - bounds.minY
  const ordered = [...objects].sort((left, right) => left.zIndex - right.zIndex)
  const resolvedBackground = format === 'jpg' && background === 'transparent' ? '#ffffff' : background

  if (format === 'svg') {
    const imageDataUrls = await Promise.all(
      ordered
        .filter(isImageObject)
        .map(async (object) => [object.id, await blobUrlToDataUrl(object.src)] as const),
    )
    const imageMap = new Map(imageDataUrls)
    const gradients = ordered
      .filter(isGradientObject)
      .map((object, index) => {
        const stops = object.colors
          .map(
            (color, stopIndex) =>
              `<stop offset="${(stopIndex / Math.max(1, object.colors.length - 1)) * 100}%" stop-color="${color}" />`,
          )
          .join('')
        return `<linearGradient id="gradient-${index}" x1="0%" y1="0%" x2="100%" y2="0%">${stops}</linearGradient>`
      })
      .join('')

    const objectMarkup = ordered
      .map((object, index) => {
        if (isImageObject(object)) {
          return `<image href="${imageMap.get(object.id)}" x="${object.x + offsetX}" y="${object.y + offsetY}" width="${object.displayWidth}" height="${object.displayHeight}" preserveAspectRatio="none" />`
        }

        if (isPaletteObject(object)) {
          const swatchWidth = object.displayWidth / Math.max(1, object.colors.length)
          const swatches = object.colors
            .map(
              (color, swatchIndex) =>
                `<rect x="${object.x + offsetX + swatchWidth * swatchIndex}" y="${object.y + offsetY}" width="${swatchWidth}" height="${object.displayHeight}" fill="${color}" />`,
            )
            .join('')
          return `${swatches}<text x="${object.x + offsetX}" y="${object.y + offsetY - 8}" font-size="12" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" fill="${background === '#111111' ? '#e5e5e5' : '#111111'}">${escapeXml(object.label)}</text>`
        }

        return `<rect x="${object.x + offsetX}" y="${object.y + offsetY}" width="${object.displayWidth}" height="${object.displayHeight}" fill="url(#gradient-${index})" /><text x="${object.x + offsetX}" y="${object.y + offsetY + object.displayHeight + 14}" font-size="12" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" fill="${background === '#111111' ? '#e5e5e5' : '#111111'}">${escapeXml(object.label)}</text>`
      })
      .join('')

    const labelMarkup = clusterLabels
      .map(
        (label) =>
          `<text x="${label.x + offsetX}" y="${label.y + offsetY}" font-size="12" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" fill="${background === '#111111' ? '#bdbdbd' : '#373737'}">${escapeXml(
            label.label,
          )}</text>`,
      )
      .join('')

    const backgroundMarkup =
      resolvedBackground !== 'transparent'
        ? `<rect x="0" y="0" width="${width}" height="${height}" fill="${resolvedBackground}" />`
        : ''
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}"><defs>${gradients}</defs>${backgroundMarkup}${objectMarkup}${labelMarkup}</svg>`
    downloadBlob(new Blob([svg], { type: 'image/svg+xml;charset=utf-8' }), 'dump_vision.svg')
    return
  }

  const scale = 2
  const canvas = document.createElement('canvas')
  canvas.width = width * scale
  canvas.height = height * scale
  const context = canvas.getContext('2d')
  if (!context) return

  context.scale(scale, scale)
  context.imageSmoothingQuality = 'high'
  if (resolvedBackground !== 'transparent') {
    context.fillStyle = resolvedBackground
    context.fillRect(0, 0, width, height)
  }

  for (const object of ordered) {
    if (isImageObject(object)) {
      const image = await loadImageElement(object.src)
      context.drawImage(
        image,
        object.x + offsetX,
        object.y + offsetY,
        object.displayWidth,
        object.displayHeight,
      )
      continue
    }

    if (isPaletteObject(object)) {
      const swatchWidth = object.displayWidth / Math.max(1, object.colors.length)
      object.colors.forEach((color, index) => {
        context.fillStyle = color
        context.fillRect(
          object.x + offsetX + swatchWidth * index,
          object.y + offsetY,
          swatchWidth,
          object.displayHeight,
        )
      })
      context.fillStyle = resolvedBackground === '#111111' ? '#e5e5e5' : '#111111'
      context.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace'
      context.fillText(object.label, object.x + offsetX, object.y + offsetY - 8)
      continue
    }

    const gradient = context.createLinearGradient(
      object.x + offsetX,
      object.y + offsetY,
      object.x + offsetX + object.displayWidth,
      object.y + offsetY,
    )
    object.colors.forEach((color, index) => {
      gradient.addColorStop(index / Math.max(1, object.colors.length - 1), color)
    })
    context.fillStyle = gradient
    context.fillRect(object.x + offsetX, object.y + offsetY, object.displayWidth, object.displayHeight)
    context.fillStyle = resolvedBackground === '#111111' ? '#e5e5e5' : '#111111'
    context.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace'
    context.fillText(object.label, object.x + offsetX, object.y + offsetY + object.displayHeight + 14)
  }

  clusterLabels.forEach((label) => {
    context.fillStyle = resolvedBackground === '#111111' ? '#bdbdbd' : '#373737'
    context.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace'
    context.fillText(label.label, label.x + offsetX, label.y + offsetY)
  })

  canvas.toBlob(
    (blob) => {
      if (!blob) return
      downloadBlob(blob, `dump_vision.${format}`)
    },
    format === 'jpg' ? 'image/jpeg' : 'image/png',
    format === 'jpg' ? 0.95 : undefined,
  )
}

function getInitialTheme(): ThemeMode {
  const stored = window.localStorage.getItem('dump.theme')
  if (stored === 'light' || stored === 'dark') return stored
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

async function buildImageObject(file: File) {
  const src = URL.createObjectURL(file)
  const image = await loadImageElement(src)
  const orientation = classifyOrientation(image.naturalWidth, image.naturalHeight)
  const analysis = await getImageAnalysis(src, image.naturalWidth, image.naturalHeight, file.name)

  return {
    id: createId('img'),
    type: 'image',
    src,
    fileName: file.name,
    width: image.naturalWidth,
    height: image.naturalHeight,
    orientation,
    x: 0,
    y: 0,
    displayWidth: 0,
    displayHeight: 0,
    zIndex: 1,
    isHero: false,
    locked: false,
    tags: analysis.tags,
    dominantColors: analysis.dominantColors,
    importantRegions: analysis.importantRegions,
    textureTag: analysis.textureTag,
    detailScore: analysis.detailScore,
    brightness: analysis.brightness,
    contrast: analysis.contrast,
  } satisfies ImageObject
}

type EyeDropperResult = { sRGBHex: string }
type EyeDropperLike = { open: () => Promise<EyeDropperResult> }
type EyeDropperConstructor = new () => EyeDropperLike

function App() {
  const canvasRef = useRef<HTMLDivElement | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const colorPickerRef = useRef<HTMLInputElement | null>(null)
  const viewportRef = useRef<ViewportState>({ x: 0, y: 0, zoom: 1 })
  const objectsRef = useRef<BoardObject[]>([])

  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme)
  const [objects, setObjects] = useState<BoardObject[]>([])
  const [settings, setSettings] = useState<LayoutSettings>(DEFAULT_SETTINGS)
  const [viewport, setViewport] = useState<ViewportState>({ x: 42, y: 92, zoom: 1 })
  const [selectionId, setSelectionId] = useState<string | null>(null)
  const [interaction, setInteraction] = useState<InteractionState | null>(null)
  const [shuffleSeed, setShuffleSeed] = useState(0)
  const [dropActive, setDropActive] = useState(false)
  const [showMorePanel, setShowMorePanel] = useState(false)
  const [showBackgroundPanel, setShowBackgroundPanel] = useState(false)
  const [showExportPanel, setShowExportPanel] = useState(false)
  const [paletteMode, setPaletteMode] = useState<PaletteMode>('random')
  const [paletteStartColor, setPaletteStartColor] = useState('#8a8a8a')
  const [gradientColorCount, setGradientColorCount] = useState(4)

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    window.localStorage.setItem('dump.theme', theme)
  }, [theme])

  useEffect(() => {
    viewportRef.current = viewport
  }, [viewport])

  useEffect(() => {
    objectsRef.current = objects
  }, [objects])

  useEffect(() => {
    return () => {
      const imageSources = new Set(
        objectsRef.current.filter(isImageObject).map((object) => object.src),
      )
      imageSources.forEach((source) => URL.revokeObjectURL(source))
    }
  }, [])

  const imageObjects = useMemo(() => objects.filter(isImageObject), [objects])
  const selectedObject = useMemo(
    () => objects.find((object) => object.id === selectionId) ?? null,
    [objects, selectionId],
  )
  const clusterLabels = useMemo(
    () => deriveClusterLabels(imageObjects, settings.clusterMode),
    [imageObjects, settings.clusterMode],
  )

  const focusBoard = useCallback((nextObjects: BoardObject[]) => {
    const element = canvasRef.current
    if (!element || nextObjects.length === 0) return
    const rect = element.getBoundingClientRect()
    const nextViewport = getViewportFit(getBoardBounds(nextObjects), rect.width, rect.height)
    setViewport(nextViewport)
  }, [])

  const applyBoard = useCallback(
    (nextObjects: BoardObject[], options?: { focus?: boolean; selectionId?: string | null }) => {
      const normalized = normalizeZIndices(nextObjects)
      setObjects(normalized)
      setSelectionId(options?.selectionId ?? ((id) => (normalized.some((object) => object.id === id) ? id : null))(selectionId))
      if (options?.focus) focusBoard(normalized)
    },
    [focusBoard, selectionId],
  )

  const relayoutImages = useCallback(
    (nextSettings: LayoutSettings, nextSeed: number, selectionOverride?: string | null, focus = true) => {
      const currentObjects = objectsRef.current
      const images = currentObjects.filter(isImageObject)
      const nonImages = currentObjects.filter((object) => !isImageObject(object))
      const relaid = composeMoodboard(images, nextSettings, nextSeed)
      applyBoard([...relaid, ...nonImages], {
        focus,
        selectionId: selectionOverride ?? selectionId,
      })
    },
    [applyBoard, selectionId],
  )

  const updateSettings = useCallback(
    (
      partial: Partial<LayoutSettings>,
      options?: { relayout?: boolean; focus?: boolean; seed?: number },
    ) => {
      const nextSettings = { ...settings, ...partial }
      setSettings(nextSettings)
      if (options?.relayout ?? false) {
        relayoutImages(nextSettings, options?.seed ?? shuffleSeed, undefined, options?.focus ?? true)
      }
    },
    [relayoutImages, settings, shuffleSeed],
  )

  const openPicker = () => fileInputRef.current?.click()

  const revokeAllImageUrls = (boardObjects: BoardObject[]) => {
    new Set(boardObjects.filter(isImageObject).map((object) => object.src)).forEach((source) => {
      URL.revokeObjectURL(source)
    })
  }

  const handleFiles = useCallback(
    async (fileList: FileList | File[]) => {
      const files = [...fileList].filter((file) => IMAGE_ACCEPT.split(',').includes(file.type))
      if (files.length === 0) return

      const builtImages = await Promise.all(files.map((file) => buildImageObject(file)))
      const existing = objectsRef.current
      const existingImages = existing.filter(isImageObject)
      const nonImages = existing.filter((object) => !isImageObject(object))
      const heroAlreadyExists = existingImages.some((image) => image.isHero)

      const mergedImages = [...existingImages, ...builtImages].map((image, index) => ({
        ...image,
        isHero: heroAlreadyExists ? image.isHero : index === 0,
      }))
      const nextBoard = [...composeMoodboard(mergedImages, settings, shuffleSeed), ...nonImages]
      applyBoard(nextBoard, { focus: true, selectionId: builtImages[0]?.id ?? selectionId })
    },
    [applyBoard, selectionId, settings, shuffleSeed],
  )

  const clearBoard = () => {
    revokeAllImageUrls(objectsRef.current)
    setObjects([])
    setSelectionId(null)
  }

  const shuffleBoard = () => {
    const nextSeed = shuffleSeed + 1
    setShuffleSeed(nextSeed)
    relayoutImages(settings, nextSeed)
  }

  const cycleHero = () => {
    const images = objectsRef.current.filter(isImageObject)
    if (images.length <= 1) return

    const currentHeroIndex = images.findIndex((image) => image.isHero)
    const nextHeroId = images[(currentHeroIndex + 1) % images.length]?.id ?? images[0]?.id
    const nextImages = images.map((image) => ({ ...image, isHero: image.id === nextHeroId }))
    const nonImages = objectsRef.current.filter((object) => !isImageObject(object))
    const nextBoard = [...composeMoodboard(nextImages, settings, shuffleSeed + 1), ...nonImages]
    setShuffleSeed((seed) => seed + 1)
    applyBoard(nextBoard, { focus: true, selectionId: nextHeroId })
  }

  const makeSelectionHero = () => {
    if (!selectedObject || !isImageObject(selectedObject)) return
    const images = objectsRef.current.filter(isImageObject).map((image) => ({
      ...image,
      isHero: image.id === selectedObject.id,
    }))
    const nonImages = objectsRef.current.filter((object) => !isImageObject(object))
    applyBoard([...composeMoodboard(images, settings, shuffleSeed), ...nonImages], {
      focus: true,
      selectionId: selectedObject.id,
    })
  }

  const duplicateSelection = () => {
    if (!selectedObject) return
    const maxZ = Math.max(0, ...objectsRef.current.map((object) => object.zIndex))
    if (isImageObject(selectedObject)) {
      const duplicate: ImageObject = {
        ...selectedObject,
        id: createId('img'),
        fileName: selectedObject.fileName.replace(/(\.[^.]+)?$/, '_copy$1'),
        x: selectedObject.x + 38,
        y: selectedObject.y + 38,
        isHero: false,
        zIndex: maxZ + 1,
      }
      applyBoard([...objectsRef.current, duplicate], { selectionId: duplicate.id })
      return
    }

    if (isPaletteObject(selectedObject)) {
      const duplicate: PaletteObject = {
        ...selectedObject,
        id: createId('palette'),
        x: selectedObject.x + 32,
        y: selectedObject.y + 32,
        zIndex: maxZ + 1,
      }
      applyBoard([...objectsRef.current, duplicate], { selectionId: duplicate.id })
      return
    }

    const duplicate: GradientObject = {
      ...selectedObject,
      id: createId('gradient'),
      x: selectedObject.x + 32,
      y: selectedObject.y + 32,
      zIndex: maxZ + 1,
      label: selectedObject.label.replace(/(\d+)/, (_, number) => String(Number(number) + 1).padStart(2, '0')),
    }
    applyBoard([...objectsRef.current, duplicate], { selectionId: duplicate.id })
  }

  const deleteSelection = () => {
    if (!selectedObject) return

    const nextObjects = objectsRef.current.filter((object) => object.id !== selectedObject.id)
    if (isImageObject(selectedObject)) URL.revokeObjectURL(selectedObject.src)

    if (isImageObject(selectedObject) && selectedObject.isHero) {
      const images = nextObjects.filter(isImageObject)
      if (images.length > 0) {
        const promotedImages = images.map((image, index) => ({ ...image, isHero: index === 0 }))
        const nonImages = nextObjects.filter((object) => !isImageObject(object))
        applyBoard([...composeMoodboard(promotedImages, settings, shuffleSeed), ...nonImages], {
          selectionId: null,
        })
        return
      }
    }

    applyBoard(nextObjects, { selectionId: null })
  }

  const setLockedOnSelection = () => {
    if (!selectedObject) return
    applyBoard(
      objectsRef.current.map((object) =>
        object.id === selectedObject.id ? { ...object, locked: !object.locked } : object,
      ),
      { selectionId: selectedObject.id },
    )
  }

  const regenerateSelection = () => {
    if (!selectedObject) return
    const images = objectsRef.current.filter(isImageObject)
    if (images.length === 0) return

    if (isPaletteObject(selectedObject)) {
      const colors = buildPaletteColors(images, paletteMode, paletteStartColor)
      applyBoard(
        objectsRef.current.map((object) =>
          object.id === selectedObject.id ? { ...object, colors } : object,
        ),
        { selectionId: selectedObject.id },
      )
      return
    }

    if (isGradientObject(selectedObject)) {
      const colors = buildGradientColors(images, gradientColorCount, paletteMode, paletteStartColor)
      applyBoard(
        objectsRef.current.map((object) =>
          object.id === selectedObject.id ? { ...object, colors } : object,
        ),
        { selectionId: selectedObject.id },
      )
    }
  }

  const addPaletteObject = () => {
    const images = objectsRef.current.filter(isImageObject)
    if (images.length === 0) return
    const colors = buildPaletteColors(images, paletteMode, paletteStartColor)
    const center = clientToWorld(
      (canvasRef.current?.getBoundingClientRect().left ?? 0) + (canvasRef.current?.clientWidth ?? 0) / 2,
      (canvasRef.current?.getBoundingClientRect().top ?? 0) + (canvasRef.current?.clientHeight ?? 0) / 2,
      canvasRef.current,
      viewportRef.current,
    )
    const palette: PaletteObject = {
      id: createId('palette'),
      type: 'palette',
      label: `palette_${String(objectsRef.current.filter(isPaletteObject).length + 1).padStart(2, '0')}`,
      x: center.x - 180,
      y: center.y - 42,
      displayWidth: 360,
      displayHeight: 72,
      zIndex: Math.max(0, ...objectsRef.current.map((object) => object.zIndex)) + 1,
      locked: false,
      colors,
    }
    applyBoard([...objectsRef.current, palette], { selectionId: palette.id })
  }

  const addGradientObject = () => {
    const images = objectsRef.current.filter(isImageObject)
    if (images.length === 0) return
    const colors = buildGradientColors(images, gradientColorCount, paletteMode, paletteStartColor)
    const center = clientToWorld(
      (canvasRef.current?.getBoundingClientRect().left ?? 0) + (canvasRef.current?.clientWidth ?? 0) / 2,
      (canvasRef.current?.getBoundingClientRect().top ?? 0) + (canvasRef.current?.clientHeight ?? 0) / 2,
      canvasRef.current,
      viewportRef.current,
    )
    const gradient: GradientObject = {
      id: createId('gradient'),
      type: 'gradient',
      label: `gradient_${String(objectsRef.current.filter(isGradientObject).length + 1).padStart(2, '0')}.png`,
      x: center.x - 220,
      y: center.y - 40,
      displayWidth: 440,
      displayHeight: 84,
      zIndex: Math.max(0, ...objectsRef.current.map((object) => object.zIndex)) + 1,
      locked: false,
      colors,
    }
    applyBoard([...objectsRef.current, gradient], { selectionId: gradient.id })
  }

  const pickStartingColor = async () => {
    const eyeDropperConstructor = (window as Window & { EyeDropper?: EyeDropperConstructor }).EyeDropper

    if (eyeDropperConstructor) {
      const eyeDropper = new eyeDropperConstructor()
      const result = await eyeDropper.open()
      setPaletteStartColor(result.sRGBHex)
      return
    }

    colorPickerRef.current?.click()
  }

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setSelectionId(null)
        return
      }

      if (
        (event.key === 'Backspace' || event.key === 'Delete') &&
        selectionId &&
        !(event.target instanceof HTMLInputElement) &&
        !(event.target instanceof HTMLTextAreaElement)
      ) {
        event.preventDefault()
        deleteSelection()
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [selectionId])

  useEffect(() => {
    if (!interaction) return

    const handlePointerMove = (event: PointerEvent) => {
      if (interaction.kind === 'pan') {
        setViewport({
          x: interaction.startViewportX + (event.clientX - interaction.startClientX),
          y: interaction.startViewportY + (event.clientY - interaction.startClientY),
          zoom: viewportRef.current.zoom,
        })
        return
      }

      const world = clientToWorld(event.clientX, event.clientY, canvasRef.current, viewportRef.current)

      if (interaction.kind === 'drag') {
        const deltaX = world.x - interaction.startWorldX
        const deltaY = world.y - interaction.startWorldY
        setObjects((previous) =>
          previous.map((object) =>
            object.id === interaction.objectId
              ? { ...object, x: round(interaction.startX + deltaX), y: round(interaction.startY + deltaY) }
              : object,
          ),
        )
        return
      }

      setObjects((previous) =>
        previous.map((object) => {
          if (object.id !== interaction.objectId) return object

          const deltaX = world.x - interaction.startWorldX
          const deltaY = world.y - interaction.startWorldY
          const minimumWidth = 80
          const minimumHeight = 48

          if (isImageObject(object)) {
            let nextWidth = interaction.startWidth
            if (interaction.handle === 'se' || interaction.handle === 'ne') nextWidth += deltaX
            else nextWidth -= deltaX

            nextWidth = Math.max(minimumWidth, nextWidth)
            const nextHeight = nextWidth / interaction.aspectRatio
            const deltaWidth = interaction.startWidth - nextWidth
            const deltaHeight = interaction.startHeight - nextHeight

            const nextX =
              interaction.handle === 'nw' || interaction.handle === 'sw'
                ? interaction.startX + deltaWidth
                : interaction.startX
            const nextY =
              interaction.handle === 'nw' || interaction.handle === 'ne'
                ? interaction.startY + deltaHeight
                : interaction.startY

            return {
              ...object,
              x: round(nextX),
              y: round(nextY),
              displayWidth: round(nextWidth),
              displayHeight: round(nextHeight),
            }
          }

          let nextWidth = interaction.startWidth
          let nextHeight = interaction.startHeight
          if (interaction.handle === 'se' || interaction.handle === 'ne') nextWidth += deltaX
          else nextWidth -= deltaX
          if (interaction.handle === 'se' || interaction.handle === 'sw') nextHeight += deltaY
          else nextHeight -= deltaY

          nextWidth = Math.max(minimumWidth, nextWidth)
          nextHeight = Math.max(minimumHeight, nextHeight)

          const nextX =
            interaction.handle === 'nw' || interaction.handle === 'sw'
              ? interaction.startX + (interaction.startWidth - nextWidth)
              : interaction.startX
          const nextY =
            interaction.handle === 'nw' || interaction.handle === 'ne'
              ? interaction.startY + (interaction.startHeight - nextHeight)
              : interaction.startY

          return {
            ...object,
            x: round(nextX),
            y: round(nextY),
            displayWidth: round(nextWidth),
            displayHeight: round(nextHeight),
          }
        }),
      )
    }

    const handlePointerUp = () => setInteraction(null)

    window.addEventListener('pointermove', handlePointerMove)
    window.addEventListener('pointerup', handlePointerUp)

    return () => {
      window.removeEventListener('pointermove', handlePointerMove)
      window.removeEventListener('pointerup', handlePointerUp)
    }
  }, [interaction])

  const handleCanvasPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return
    setSelectionId(null)
    setInteraction({
      kind: 'pan',
      startClientX: event.clientX,
      startClientY: event.clientY,
      startViewportX: viewportRef.current.x,
      startViewportY: viewportRef.current.y,
    })
  }

  const handleCanvasWheel = (event: React.WheelEvent<HTMLDivElement>) => {
    event.preventDefault()
    const nextZoom = clamp(viewport.zoom * (event.deltaY > 0 ? 0.92 : 1.08), 0.2, 2.5)
    const worldPoint = clientToWorld(event.clientX, event.clientY, canvasRef.current, viewport)
    const rect = canvasRef.current?.getBoundingClientRect()
    if (!rect) return

    setViewport({
      zoom: nextZoom,
      x: round(event.clientX - rect.left - worldPoint.x * nextZoom),
      y: round(event.clientY - rect.top - worldPoint.y * nextZoom),
    })
  }

  const handleObjectPointerDown = (event: React.PointerEvent<HTMLDivElement>, object: BoardObject) => {
    event.stopPropagation()
    if (event.button !== 0) return

    setShowExportPanel(false)
    setShowBackgroundPanel(false)
    setSelectionId(object.id)
    setObjects((previous) => bringToFront(previous, object.id))
    if (object.locked) return

    const world = clientToWorld(event.clientX, event.clientY, canvasRef.current, viewportRef.current)
    setInteraction({
      kind: 'drag',
      objectId: object.id,
      startWorldX: world.x,
      startWorldY: world.y,
      startX: object.x,
      startY: object.y,
    })
  }

  const handleResizeStart = (
    event: React.PointerEvent<HTMLButtonElement>,
    object: BoardObject,
    handle: ResizeHandle,
  ) => {
    event.stopPropagation()
    event.preventDefault()
    if (object.locked) return
    const world = clientToWorld(event.clientX, event.clientY, canvasRef.current, viewportRef.current)
    const aspectRatio = object.displayWidth / Math.max(1, object.displayHeight)
    setInteraction({
      kind: 'resize',
      objectId: object.id,
      handle,
      startWorldX: world.x,
      startWorldY: world.y,
      startWidth: object.displayWidth,
      startHeight: object.displayHeight,
      startX: object.x,
      startY: object.y,
      aspectRatio,
    })
  }

  const handleBackgroundDrop = async (event: React.DragEvent<HTMLElement>) => {
    event.preventDefault()
    setDropActive(false)
    if (event.dataTransfer.files.length > 0) await handleFiles(event.dataTransfer.files)
  }

  const toggleTheme = () => setTheme((current) => (current === 'dark' ? 'light' : 'dark'))

  const boardBackground = getBoardBackground(settings)

  return (
    <main className="app-shell">
      <input
        ref={fileInputRef}
        type="file"
        accept={IMAGE_ACCEPT}
        multiple
        hidden
        onChange={async (event) => {
          if (event.target.files) await handleFiles(event.target.files)
          event.target.value = ''
        }}
      />
      <input
        ref={colorPickerRef}
        type="color"
        hidden
        value={paletteStartColor}
        onChange={(event) => setPaletteStartColor(event.target.value)}
      />

      <header className="toolbar">
        <div className="toolbar-row">
          <button type="button" className="toolbar-button" onClick={openPicker}>
            dump
          </button>
          <button
            type="button"
            className="toolbar-button"
            onClick={shuffleBoard}
            disabled={imageObjects.length === 0}
          >
            shuffle
          </button>
          <button
            type="button"
            className="toolbar-button"
            onClick={cycleHero}
            disabled={imageObjects.length < 2}
          >
            hero
          </button>
          <div className="menu-anchor">
            <button
              type="button"
              className="toolbar-button"
              onClick={() => {
                setShowExportPanel((open) => !open)
                setShowBackgroundPanel(false)
              }}
              disabled={objects.length === 0}
            >
              export
            </button>
            {showExportPanel ? (
              <div className="mini-panel">
                {(['png', 'jpg', 'svg'] as ExportFormat[]).map((format) => (
                  <button
                    type="button"
                    key={format}
                    className="mini-panel-button"
                    onClick={() => {
                      void exportBoard(objects, clusterLabels, boardBackground, format)
                      setShowExportPanel(false)
                    }}
                  >
                    {format}
                  </button>
                ))}
              </div>
            ) : null}
          </div>
          <button
            type="button"
            className="toolbar-button"
            onClick={clearBoard}
            disabled={objects.length === 0}
          >
            clear
          </button>
        </div>

        <div className="toolbar-row toolbar-row-secondary">
          <div className="menu-anchor">
            <button
              type="button"
              className="toolbar-button toolbar-button-secondary"
              onClick={() => {
                setShowBackgroundPanel((open) => !open)
                setShowExportPanel(false)
              }}
            >
              bg
            </button>
            {showBackgroundPanel ? (
              <div className="mini-panel mini-panel-background">
                {(['white', 'off-white', 'black', 'transparent'] as BackgroundPreset[]).map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    className={`mini-panel-button ${settings.backgroundPreset === preset ? 'is-active' : ''}`}
                    onClick={() => updateSettings({ backgroundPreset: preset }, { relayout: false })}
                  >
                    {preset}
                  </button>
                ))}
                <label className="mini-color-row">
                  <span>custom</span>
                  <input
                    type="color"
                    value={settings.backgroundColor}
                    onChange={(event) =>
                      updateSettings(
                        { backgroundPreset: 'custom', backgroundColor: event.target.value },
                        { relayout: false },
                      )
                    }
                  />
                </label>
              </div>
            ) : null}
          </div>

          <button
            type="button"
            className="toolbar-button toolbar-button-secondary"
            onClick={() => {
              setShowMorePanel((open) => !open)
              setShowBackgroundPanel(false)
              setShowExportPanel(false)
            }}
          >
            more
          </button>
        </div>

        {showMorePanel ? (
          <section className="more-panel">
            <div className="more-panel-header">
              <span>layout</span>
              <button type="button" className="panel-close" onClick={() => setShowMorePanel(false)}>
                x
              </button>
            </div>

            <div className="segment-row">
              {(['editorial', 'bento', 'freestack'] as LayoutMode[]).map((mode) => (
                <button
                  type="button"
                  key={mode}
                  className={`segment-button ${settings.layoutMode === mode ? 'is-active' : ''}`}
                  onClick={() => updateSettings({ layoutMode: mode }, { relayout: true })}
                >
                  {mode}
                </button>
              ))}
            </div>

            <label className="control-block">
              <span>bento gap {settings.bentoGap}px</span>
              <input
                type="range"
                min="0"
                max="48"
                value={settings.bentoGap}
                onChange={(event) =>
                  updateSettings(
                    { bentoGap: Number(event.target.value) },
                    { relayout: settings.layoutMode === 'bento', focus: false },
                  )
                }
              />
            </label>

            <div className="control-block">
              <span>sort by color</span>
              <button
                type="button"
                className={`gradient-toggle ${settings.sortByColor ? 'is-active' : ''}`}
                onClick={() =>
                  updateSettings({ sortByColor: !settings.sortByColor }, { relayout: true, focus: false })
                }
              >
                <span className="gradient-strip" />
              </button>
            </div>

            <div className="control-block">
              <span>content aware</span>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={settings.contentAware}
                  onChange={(event) =>
                    updateSettings({ contentAware: event.target.checked }, { relayout: true, focus: false })
                  }
                />
                <span>protect faces / subjects</span>
              </label>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={settings.showSafeRegions}
                  onChange={(event) =>
                    updateSettings({ showSafeRegions: event.target.checked }, { relayout: false })
                  }
                />
                <span>show safe-region overlay</span>
              </label>
            </div>

            <div className="control-block">
              <span>cluster by</span>
              <div className="segment-row">
                {(['subjects', 'textures', 'free'] as Exclude<ClusterMode, 'off'>[]).map((mode) => (
                  <button
                    type="button"
                    key={mode}
                    className={`segment-button ${settings.clusterMode === mode ? 'is-active' : ''}`}
                    onClick={() =>
                      updateSettings(
                        { clusterMode: settings.clusterMode === mode ? 'off' : mode },
                        { relayout: true },
                      )
                    }
                  >
                    {mode === 'free' ? 'free interpretation' : mode}
                  </button>
                ))}
              </div>
            </div>

            <div className="control-block">
              <span>create color palette based on moodboard</span>
              <div className="stack-row">
                <select value={paletteMode} onChange={(event) => setPaletteMode(event.target.value as PaletteMode)}>
                  <option value="pick">pick starting color</option>
                  <option value="complementary">complementary</option>
                  <option value="contrary">contrary</option>
                  <option value="random">random</option>
                </select>
                <input
                  type="color"
                  value={paletteStartColor}
                  onChange={(event) => setPaletteStartColor(event.target.value)}
                />
                <button type="button" className="tiny-button" onClick={() => void pickStartingColor()}>
                  pick
                </button>
              </div>
              <button type="button" className="panel-action" onClick={addPaletteObject} disabled={imageObjects.length === 0}>
                create palette
              </button>
            </div>

            <div className="control-block">
              <span>create gradient based on moodboard</span>
              <div className="stack-row">
                <label className="inline-field">
                  <span>colors</span>
                  <input
                    type="number"
                    min="2"
                    max="6"
                    value={gradientColorCount}
                    onChange={(event) => setGradientColorCount(clamp(Number(event.target.value), 2, 6))}
                  />
                </label>
              </div>
              <button type="button" className="panel-action" onClick={addGradientObject} disabled={imageObjects.length === 0}>
                create gradient
              </button>
            </div>

            <button
              type="button"
              className="panel-reset"
              onClick={() => {
                setSettings(DEFAULT_SETTINGS)
                relayoutImages(DEFAULT_SETTINGS, shuffleSeed, selectionId, false)
              }}
            >
              reset
            </button>
          </section>
        ) : null}
      </header>

      <section
        ref={canvasRef}
        className={`canvas-stage ${dropActive ? 'is-drop-active' : ''}`}
        data-empty={objects.length === 0}
        onPointerDown={handleCanvasPointerDown}
        onWheel={handleCanvasWheel}
        onDragOver={(event) => {
          event.preventDefault()
          setDropActive(true)
        }}
        onDragLeave={() => setDropActive(false)}
        onDrop={(event) => void handleBackgroundDrop(event)}
        style={{ '--board-bg': boardBackground } as React.CSSProperties}
      >
        <div
          className="canvas-world"
          style={{
            transform: `translate(${viewport.x}px, ${viewport.y}px) scale(${viewport.zoom})`,
          }}
        >
          {clusterLabels.map((label) => (
            <div
              key={label.key}
              className="cluster-label"
              style={{ left: label.x, top: label.y }}
            >
              {label.label}
            </div>
          ))}

          {objects
            .slice()
            .sort((left, right) => left.zIndex - right.zIndex)
            .map((object) => {
              const selected = selectionId === object.id
              const objectStyle = {
                left: object.x,
                top: object.y,
                width: object.displayWidth,
                height: object.displayHeight,
                zIndex: object.zIndex,
              }

              return (
                <div
                  key={object.id}
                  className={`board-object board-object-${object.type} ${selected ? 'is-selected' : ''} ${object.locked ? 'is-locked' : ''}`}
                  style={objectStyle}
                  onPointerDown={(event) => handleObjectPointerDown(event, object)}
                >
                  {isImageObject(object) ? (
                    <>
                      <img src={object.src} alt={object.fileName} draggable={false} />
                      {settings.showSafeRegions ? (
                        <div className="safe-region-layer">
                          {object.importantRegions.map((region, index) => (
                            <div
                              key={`${object.id}-${index}`}
                              className={`safe-region safe-region-${region.kind}`}
                              style={{
                                left: `${region.x * 100}%`,
                                top: `${region.y * 100}%`,
                                width: `${region.width * 100}%`,
                                height: `${region.height * 100}%`,
                              }}
                            />
                          ))}
                        </div>
                      ) : null}
                    </>
                  ) : null}

                  {isPaletteObject(object) ? (
                    <>
                      <span className="object-caption">{object.label}</span>
                      <div className="palette-row">
                        {object.colors.map((color) => (
                          <div key={color} className="palette-swatch" style={{ background: color }} />
                        ))}
                      </div>
                    </>
                  ) : null}

                  {isGradientObject(object) ? (
                    <>
                      <div
                        className="gradient-surface"
                        style={{
                          background: `linear-gradient(90deg, ${object.colors.join(', ')})`,
                        }}
                      />
                      <span className="object-caption object-caption-bottom">{object.label}</span>
                    </>
                  ) : null}

                  {selected ? (
                    <>
                      {(['nw', 'ne', 'sw', 'se'] as ResizeHandle[]).map((handle) => (
                        <button
                          type="button"
                          key={handle}
                          className={`resize-handle resize-${handle}`}
                          onPointerDown={(event) => handleResizeStart(event, object, handle)}
                        />
                      ))}
                    </>
                  ) : null}
                </div>
              )
            })}
        </div>

        {objects.length === 0 ? (
          <div className="empty-state">
            <p className="empty-title">Dump the noise.</p>
            <button type="button" className="dump-pill" onClick={openPicker}>
              Dump
            </button>
          </div>
        ) : null}

        {dropActive ? (
          <div className="drop-overlay">
            <span>release to dump</span>
          </div>
        ) : null}
      </section>

      {selectedObject ? (
        <aside className="selection-actions">
          {isImageObject(selectedObject) ? (
            <button type="button" className="selection-button" onClick={makeSelectionHero}>
              make hero
            </button>
          ) : null}
          {(isPaletteObject(selectedObject) || isGradientObject(selectedObject)) ? (
            <button type="button" className="selection-button" onClick={regenerateSelection}>
              regen
            </button>
          ) : null}
          <button type="button" className="selection-button" onClick={duplicateSelection}>
            duplicate
          </button>
          <button type="button" className="selection-button" onClick={deleteSelection}>
            delete
          </button>
          <button
            type="button"
            className="selection-button"
            onClick={() => applyBoard(moveObjectInStack(objectsRef.current, selectedObject.id, 'forward'), { selectionId: selectedObject.id })}
          >
            forward
          </button>
          <button
            type="button"
            className="selection-button"
            onClick={() => applyBoard(moveObjectInStack(objectsRef.current, selectedObject.id, 'backward'), { selectionId: selectedObject.id })}
          >
            back
          </button>
          <button type="button" className="selection-button" onClick={setLockedOnSelection}>
            {selectedObject.locked ? 'unlock' : 'lock'}
          </button>
        </aside>
      ) : null}

      <button type="button" className="theme-toggle" onClick={toggleTheme} aria-label="Toggle theme">
        <span className="theme-toggle-knob" />
      </button>

      <div className="brand-mark">dump.vision</div>
    </main>
  )
}

export default App
