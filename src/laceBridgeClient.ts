export interface LaceImportantRegion {
  x: number
  y: number
  width: number
  height: number
  kind: 'face' | 'subject' | 'contrast' | 'accent' | 'fallback'
  priority: number
}

export interface LaceElementConstraint {
  id: string
  role: 'hero' | 'support'
  orientation: 'portrait' | 'landscape' | 'square'
  aspectRatio: number
  naturalWidth: number
  naturalHeight: number
  tags: string[]
  subjectTag: string
  detailScore: number
  brightness: number
  contrast: number
  faceCount: number
  locked: boolean
  clusterKey?: string
  currentBox?: {
    x: number
    y: number
    width: number
    height: number
  }
  importantRegions: LaceImportantRegion[]
}

export type BridgeLayoutModel = 'lace' | 'layoutdm'

export interface LaceComposeRequest {
  model: BridgeLayoutModel
  seed: number
  clusterKey: string
  candidateCount: number
  area: {
    width: number
    height: number
  }
  guides: {
    x: number[]
    y: number[]
  }
  settings: {
    contentAware: boolean
    mode: BridgeLayoutModel
  }
  elements: LaceElementConstraint[]
}

export interface LaceCandidateBox {
  id: string
  x: number
  y: number
  width: number
  height: number
}

export interface LaceCandidate {
  score?: number
  boxes: LaceCandidateBox[]
}

export interface LaceComposeResponse {
  engine?: string
  diagnostics?: Record<string, unknown>
  boxes?: LaceCandidateBox[]
  candidates?: LaceCandidate[]
}

export async function requestLaceLayout(
  endpoint: string,
  request: LaceComposeRequest,
  timeoutMs = 7000,
) {
  const controller = new AbortController()
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs)

  try {
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
      },
      body: JSON.stringify(request),
      signal: controller.signal,
    })

    if (!response.ok) {
      throw new Error(`LACE bridge returned ${response.status}`)
    }

    return (await response.json()) as LaceComposeResponse
  } finally {
    window.clearTimeout(timeoutId)
  }
}
