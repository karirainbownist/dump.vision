interface DominantColor {
  hex: string
  h: number
  s: number
  l: number
  weight: number
}

type ImportantRegionKind = 'face' | 'subject' | 'contrast' | 'accent' | 'fallback'

interface ImportantRegion {
  x: number
  y: number
  width: number
  height: number
  kind: ImportantRegionKind
  priority: number
}

export interface WorkerImageAnalysis {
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
  analysis: WorkerImageAnalysis
}

interface AnalyzeErrorMessage {
  id: string
  type: 'error'
  error: string
}

type WorkerResponse = AnalyzeSuccessMessage | AnalyzeErrorMessage

let visionWorker: Worker | null = null
const pending = new Map<
  string,
  {
    resolve: (analysis: WorkerImageAnalysis) => void
    reject: (reason?: unknown) => void
  }
>()

function getVisionWorker() {
  if (!visionWorker) {
    visionWorker = new Worker(new URL('./vision.worker.ts', import.meta.url), {
      type: 'module',
    })

    visionWorker.addEventListener('message', (event: MessageEvent<WorkerResponse>) => {
      const response = event.data
      const request = pending.get(response.id)
      if (!request) return

      pending.delete(response.id)

      if (response.type === 'success') {
        request.resolve(response.analysis)
      } else {
        request.reject(new Error(response.error))
      }
    })
  }

  return visionWorker
}

export function analyzeFileInWorker(file: File) {
  return new Promise<WorkerImageAnalysis>((resolve, reject) => {
    const id = crypto.randomUUID()
    pending.set(id, { resolve, reject })

    const message: AnalyzeMessage = { id, file }
    getVisionWorker().postMessage(message)
  })
}
