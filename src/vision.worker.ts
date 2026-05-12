import * as blazeface from '@tensorflow-models/blazeface'
import * as cocoSsd from '@tensorflow-models/coco-ssd'
import * as tf from '@tensorflow/tfjs'
import { env, pipeline } from '@xenova/transformers'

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
  subjectTag: string
  visionEmbedding: number[]
  textureTag: string
  importantRegions: ImportantRegion[]
  detailScore: number
  brightness: number
  contrast: number
  faceCount: number
}

interface AnalyzeMessage {
  id: string
  file: File
}

interface AnalyzeSuccessMessage {
  id: string
  type: 'success'
  analysis: ImageAnalysis
}

interface AnalyzeErrorMessage {
  id: string
  type: 'error'
  error: string
}

interface BlazeFacePrediction {
  topLeft: [number, number] | Float32Array
  bottomRight: [number, number] | Float32Array
}

interface ClipZeroShotResult {
  label: string
  score: number
}

const CLIP_CANDIDATE_LABELS = [
  'portrait',
  'person',
  'face',
  'fashion',
  'beauty',
  'interior',
  'furniture',
  'product',
  'object',
  'car',
  'vehicle',
  'architecture',
  'graphic design',
  'typography',
  'poster',
  'texture',
  'fabric',
  'metal',
  'wood',
  'stone',
  'flower',
  'plant',
  'organic form',
  'water',
  'landscape',
  'animal',
  'jewelry',
  'food',
  'technology',
  'abstract composition',
]

const CACHE_DB_NAME = 'dump-vision-cache'
const CACHE_STORE_NAME = 'vision-analysis'
const CACHE_VERSION = 'v1'

let dbPromise: Promise<IDBDatabase> | null = null
let modelPromise:
  | Promise<{
      faceDetector: blazeface.BlazeFaceModel
      objectDetector: cocoSsd.ObjectDetection
      clipClassifier: (
        image: OffscreenCanvas,
        candidateLabels: string[],
      ) => Promise<ClipZeroShotResult[]>
    }>
  | null = null

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value))
}

function round(value: number, precision = 2) {
  return Number(value.toFixed(precision))
}

function classifyOrientation(width: number, height: number) {
  if (height > width * 1.15) return 'portrait'
  if (width > height * 1.15) return 'landscape'
  return 'square'
}

function rgbToHex(r: number, g: number, b: number) {
  return `#${[r, g, b]
    .map((channel) => clamp(Math.round(channel), 0, 255).toString(16).padStart(2, '0'))
    .join('')}`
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

function inferSubjectTags(fileName: string) {
  const source = fileName.toLowerCase()
  const tags = new Set<string>()
  const dictionary: Array<[string, string]> = [
    ['face', 'portrait'],
    ['portrait', 'portrait'],
    ['person', 'portrait'],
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
    ['water', 'water'],
    ['flower', 'organic'],
    ['plant', 'organic'],
    ['graphic', 'graphic'],
    ['type', 'graphic'],
  ]

  dictionary.forEach(([token, tag]) => {
    if (source.includes(token)) tags.add(tag)
  })

  if (tags.size === 0) tags.add('misc')
  return [...tags]
}

function normalizeTag(rawTag: string) {
  const normalized = rawTag
    .toLowerCase()
    .replace(/\([^)]*\)/g, ' ')
    .replace(/[^a-z0-9]+/g, ' ')
    .trim()

  if (!normalized) return null

  const aliases: Record<string, string> = {
    woman: 'person',
    man: 'person',
    girl: 'person',
    boy: 'person',
    face: 'portrait',
    head: 'portrait',
    screen: 'graphic',
    poster: 'graphic',
    texture: 'texture',
    garment: 'fashion',
    apparel: 'fashion',
    robe: 'fashion',
    auto: 'car',
    automobile: 'car',
    motorcar: 'car',
  }

  return aliases[normalized] ?? normalized
}

function dedupeTags(tags: string[]) {
  return [...new Set(tags.map(normalizeTag).filter((tag): tag is string => Boolean(tag)))]
}

function buildFallbackAnalysis(fileName: string): ImageAnalysis {
  const tags = inferSubjectTags(fileName)
  return {
    dominantColors: [],
    tags,
    subjectTag: tags[0] ?? 'misc',
    visionEmbedding: [],
    textureTag: 'smooth',
    importantRegions: [],
    detailScore: 0.3,
    brightness: 50,
    contrast: 25,
    faceCount: 0,
  }
}

function openCacheDb() {
  if (!dbPromise) {
    dbPromise = new Promise((resolve, reject) => {
      const request = indexedDB.open(CACHE_DB_NAME, 1)
      request.onupgradeneeded = () => {
        const database = request.result
        if (!database.objectStoreNames.contains(CACHE_STORE_NAME)) {
          database.createObjectStore(CACHE_STORE_NAME)
        }
      }
      request.onsuccess = () => resolve(request.result)
      request.onerror = () => reject(request.error)
    })
  }

  return dbPromise
}

async function readCachedAnalysis(cacheKey: string) {
  const database = await openCacheDb()
  return await new Promise<ImageAnalysis | null>((resolve, reject) => {
    const transaction = database.transaction(CACHE_STORE_NAME, 'readonly')
    const request = transaction.objectStore(CACHE_STORE_NAME).get(cacheKey)
    request.onsuccess = () => {
      const result = request.result as { version: string; analysis: ImageAnalysis } | undefined
      if (!result || result.version !== CACHE_VERSION) {
        resolve(null)
        return
      }
      resolve(result.analysis)
    }
    request.onerror = () => reject(request.error)
  })
}

async function writeCachedAnalysis(cacheKey: string, analysis: ImageAnalysis) {
  const database = await openCacheDb()
  return await new Promise<void>((resolve, reject) => {
    const transaction = database.transaction(CACHE_STORE_NAME, 'readwrite')
    transaction.objectStore(CACHE_STORE_NAME).put({ version: CACHE_VERSION, analysis }, cacheKey)
    transaction.oncomplete = () => resolve()
    transaction.onerror = () => reject(transaction.error)
  })
}

async function sha256Hex(file: File) {
  const buffer = await file.arrayBuffer()
  const digest = await crypto.subtle.digest('SHA-256', buffer)
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, '0')).join('')
}

async function ensureModels() {
  if (!modelPromise) {
    modelPromise = (async () => {
      try {
        await tf.setBackend('cpu')
      } catch {
        await tf.ready()
      }

      await tf.ready()

      env.allowLocalModels = false
      env.useBrowserCache = true

      const [faceDetector, objectDetector, clipPipeline] = await Promise.all([
        blazeface.load(),
        cocoSsd.load(),
        pipeline('zero-shot-image-classification', 'Xenova/clip-vit-base-patch32'),
      ])

      return {
        faceDetector,
        objectDetector,
        clipClassifier: async (image: OffscreenCanvas, candidateLabels: string[]) => {
          const results = (await clipPipeline(image as unknown as string, candidateLabels, {
            hypothesis_template: 'This image is about {}.',
          })) as ClipZeroShotResult[] | ClipZeroShotResult
          return Array.isArray(results) ? results : [results]
        },
      }
    })()
  }

  return modelPromise
}

function createOffscreenCanvas(bitmap: ImageBitmap) {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height)
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) return null
  context.drawImage(bitmap, 0, 0)
  return { canvas, context }
}

async function analyzeFile(file: File) {
  const bitmap = await createImageBitmap(file)
  const drawing = createOffscreenCanvas(bitmap)
  if (!drawing) {
    bitmap.close()
    return buildFallbackAnalysis(file.name)
  }

  const { canvas } = drawing
  const width = canvas.width
  const height = canvas.height
  const longestSide = Math.max(width, height)
  const sampleWidth = Math.max(32, Math.round((width / longestSide) * 96))
  const sampleHeight = Math.max(32, Math.round((height / longestSide) * 96))
  const sampleCanvas = new OffscreenCanvas(sampleWidth, sampleHeight)
  const sampleContext = sampleCanvas.getContext('2d', { willReadFrequently: true })
  if (!sampleContext) {
    bitmap.close()
    return buildFallbackAnalysis(file.name)
  }

  sampleContext.drawImage(canvas, 0, 0, sampleWidth, sampleHeight)
  const { data } = sampleContext.getImageData(0, 0, sampleWidth, sampleHeight)
  const colorBuckets = new Map<string, { count: number; r: number; g: number; b: number }>()
  const gridSize = 4
  const gridMetrics = Array.from({ length: gridSize * gridSize }, () => ({
    detail: 0,
    saturation: 0,
    count: 0,
  }))

  let luminanceTotal = 0
  let luminanceSquared = 0
  let detailTotal = 0

  for (let y = 0; y < sampleHeight; y += 1) {
    for (let x = 0; x < sampleWidth; x += 1) {
      const index = (y * sampleWidth + x) * 4
      const alpha = data[index + 3]
      if (alpha < 40) continue

      const r = data[index]
      const g = data[index + 1]
      const b = data[index + 2]
      const quantized = `${Math.round(r / 24)}-${Math.round(g / 24)}-${Math.round(b / 24)}`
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
    .slice(0, 8)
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

  const heuristicRegions = gridMetrics
    .map((metric, index) => {
      const cellWidth = 1 / gridSize
      const cellHeight = 1 / gridSize
      const x = (index % gridSize) * cellWidth
      const y = Math.floor(index / gridSize) * cellHeight
      const detailScore = metric.count > 0 ? metric.detail / metric.count : 0
      const saturationScore = metric.count > 0 ? metric.saturation / metric.count : 0
      return {
        x,
        y,
        width: cellWidth,
        height: cellHeight,
        kind: saturationScore > 34 ? 'accent' : 'contrast',
        priority: detailScore * 0.65 + saturationScore * 0.35,
      } satisfies ImportantRegion
    })
    .sort((left, right) => right.priority - left.priority)
    .slice(0, 4)
    .filter((region) => region.priority > 32)

  const detailScore = clamp((detailTotal / pixelCount) / 180, 0, 1)
  let textureTag = 'smooth'
  if (detailScore > 0.75) textureTag = 'noisy'
  else if (detailScore > 0.58) textureTag = 'geometric'
  else if (detailScore > 0.42) textureTag = 'organic'
  else if (contrast < 22) textureTag = 'flat'

  const fallbackTags = inferSubjectTags(file.name)
  let tags = fallbackTags
  let subjectTag = fallbackTags[0] ?? 'misc'
  let visionEmbedding: number[] = []
  let faceCount = 0
  let detectedFaceRegions: ImportantRegion[] = []

  try {
    const { faceDetector, objectDetector, clipClassifier } = await ensureModels()
    const detections = await objectDetector.detect(canvas as unknown as HTMLCanvasElement, 8, 0.22)
    const detectionTags = dedupeTags(
      detections.flatMap((prediction) => {
        const tag = normalizeTag(prediction.class)
        return tag ? [tag] : []
      }),
    )

    const clipPredictions = await clipClassifier(canvas, CLIP_CANDIDATE_LABELS)
    const clipTags = dedupeTags(
      clipPredictions
        .filter((prediction) => prediction.score >= 0.12)
        .slice(0, 6)
        .map((prediction) => prediction.label),
    )

    tags = dedupeTags([...detectionTags, ...clipTags, ...fallbackTags])
    subjectTag = detectionTags[0] ?? clipTags[0] ?? fallbackTags[0] ?? 'misc'
    visionEmbedding = clipPredictions.map((prediction) => round(prediction.score, 5))

    const faces = (await faceDetector.estimateFaces(canvas as unknown as HTMLCanvasElement, false)) as BlazeFacePrediction[]
    faceCount = faces.length
    detectedFaceRegions = faces.map((face, index) => {
      const topLeft = Array.from(face.topLeft)
      const bottomRight = Array.from(face.bottomRight)
      const paddingX = (bottomRight[0] - topLeft[0]) * 0.16
      const paddingY = (bottomRight[1] - topLeft[1]) * 0.22
      return {
        x: clamp((topLeft[0] - paddingX) / width, 0, 1),
        y: clamp((topLeft[1] - paddingY) / height, 0, 1),
        width: clamp((bottomRight[0] - topLeft[0] + paddingX * 2) / width, 0.08, 1),
        height: clamp((bottomRight[1] - topLeft[1] + paddingY * 2) / height, 0.08, 1),
        kind: 'face',
        priority: 220 - index * 8,
      } satisfies ImportantRegion
    })
  } catch {
    tags = fallbackTags
    subjectTag = fallbackTags[0] ?? 'misc'
    visionEmbedding = []
  } finally {
    bitmap.close()
  }

  const portraitFallback =
    detectedFaceRegions.length === 0 && classifyOrientation(width, height) === 'portrait'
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
            x: 0.18,
            y: 0.16,
            width: 0.64,
            height: 0.48,
            kind: 'subject',
            priority: 88,
          } satisfies ImportantRegion,
        ]

  return {
    dominantColors,
    tags,
    subjectTag,
    visionEmbedding,
    textureTag,
    importantRegions: [...detectedFaceRegions, ...heuristicRegions, ...portraitFallback]
      .sort((left, right) => right.priority - left.priority)
      .slice(0, 6),
    detailScore: round(detailScore, 3),
    brightness: round((averageLuminance / 255) * 100, 1),
    contrast: round((contrast / 255) * 100, 1),
    faceCount,
  } satisfies ImageAnalysis
}

self.addEventListener('message', async (event: MessageEvent<AnalyzeMessage>) => {
  const { id, file } = event.data

  try {
    const hash = await sha256Hex(file)
    const cacheKey = `${CACHE_VERSION}:${hash}`
    const cached = await readCachedAnalysis(cacheKey)
    if (cached) {
      const response: AnalyzeSuccessMessage = { id, type: 'success', analysis: cached }
      self.postMessage(response)
      return
    }

    const analysis = await analyzeFile(file)
    await writeCachedAnalysis(cacheKey, analysis)
    const response: AnalyzeSuccessMessage = { id, type: 'success', analysis }
    self.postMessage(response)
  } catch (error) {
    const response: AnalyzeErrorMessage = {
      id,
      type: 'error',
      error: error instanceof Error ? error.message : 'Vision analysis failed',
    }
    self.postMessage(response)
  }
})
