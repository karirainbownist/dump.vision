type Orientation = 'portrait' | 'landscape' | 'square'
type BackgroundPreset = 'white' | 'off-white' | 'black' | 'transparent' | 'custom'
type ClusterMode = 'off' | 'subjects' | 'textures' | 'free'
type LayoutMode = 'editorial' | 'bento' | 'freestack' | 'lace' | 'layoutdm'
type BentoFlow = 'vertical' | 'horizontal'
type BentoImageFit = 'contain' | 'cover-smart'
type PaletteMode = 'pick' | 'complementary' | 'contrary' | 'random'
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

interface LayoutSettings {
  layoutMode: LayoutMode
  bentoGap: number
  bentoFlow: BentoFlow
  bentoImageFit: BentoImageFit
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

interface PersistedImageObject {
  id: string
  type: 'image'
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
  subjectTag: string
  dominantColors: DominantColor[]
  importantRegions: ImportantRegion[]
  visionEmbedding: number[]
  textureTag: string
  detailScore: number
  brightness: number
  contrast: number
  faceCount: number
  clusterKey?: string
}

interface RestoredImageObject extends PersistedImageObject {
  src: string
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

interface TextObject {
  id: string
  type: 'text'
  content: string
  x: number
  y: number
  displayWidth: number
  displayHeight: number
  zIndex: number
  locked: boolean
  fontSize: number
}

type PersistedBoardObject = PersistedImageObject | PaletteObject | GradientObject | TextObject
export type RestoredBoardObject = RestoredImageObject | PaletteObject | GradientObject | TextObject

interface PersistedDraft {
  version: 1
  objects: PersistedBoardObject[]
  settings: LayoutSettings
  viewport: ViewportState
  selectionId: string | null
  shuffleSeed: number
  paletteMode: PaletteMode
  paletteStartColor: string
  gradientColorCount: number
  savedAt: number
}

export interface BoardDraftSnapshot {
  objects: RestoredBoardObject[]
  settings: LayoutSettings
  viewport: ViewportState
  selectionId: string | null
  shuffleSeed: number
  paletteMode: PaletteMode
  paletteStartColor: string
  gradientColorCount: number
}

const BOARD_DB_NAME = 'dump-vision-board'
const BOARD_META_STORE = 'draft-meta'
const BOARD_IMAGE_STORE = 'draft-images'
const BOARD_DRAFT_KEY = 'active'
const BOARD_DRAFT_VERSION = 1

let boardDbPromise: Promise<IDBDatabase> | null = null

function requestToPromise<T>(request: IDBRequest<T>) {
  return new Promise<T>((resolve, reject) => {
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  })
}

function transactionDone(transaction: IDBTransaction) {
  return new Promise<void>((resolve, reject) => {
    transaction.oncomplete = () => resolve()
    transaction.onerror = () => reject(transaction.error)
    transaction.onabort = () => reject(transaction.error)
  })
}

function openBoardDb() {
  if (!boardDbPromise) {
    boardDbPromise = new Promise((resolve, reject) => {
      const request = indexedDB.open(BOARD_DB_NAME, BOARD_DRAFT_VERSION)
      request.onupgradeneeded = () => {
        const database = request.result
        if (!database.objectStoreNames.contains(BOARD_META_STORE)) {
          database.createObjectStore(BOARD_META_STORE)
        }
        if (!database.objectStoreNames.contains(BOARD_IMAGE_STORE)) {
          database.createObjectStore(BOARD_IMAGE_STORE)
        }
      }
      request.onsuccess = () => resolve(request.result)
      request.onerror = () => reject(request.error)
    })
  }

  return boardDbPromise
}

function stripImageSource(image: RestoredImageObject): PersistedImageObject {
  const { src, ...persistedImage } = image
  void src
  return persistedImage
}

async function readPersistedDraft(database: IDBDatabase) {
  const transaction = database.transaction(BOARD_META_STORE, 'readonly')
  const store = transaction.objectStore(BOARD_META_STORE)
  const draft = await requestToPromise<PersistedDraft | undefined>(store.get(BOARD_DRAFT_KEY))
  await transactionDone(transaction)
  return draft ?? null
}

async function readStoredImageBlob(database: IDBDatabase, imageId: string) {
  const transaction = database.transaction(BOARD_IMAGE_STORE, 'readonly')
  const store = transaction.objectStore(BOARD_IMAGE_STORE)
  const blob = await requestToPromise<Blob | undefined>(store.get(imageId))
  await transactionDone(transaction)
  return blob ?? null
}

export async function restoreBoardDraft(): Promise<BoardDraftSnapshot | null> {
  const database = await openBoardDb()
  const persistedDraft = await readPersistedDraft(database)
  if (!persistedDraft) return null

  const restoredObjects = await Promise.all(
    persistedDraft.objects.map(async (object) => {
      if (object.type !== 'image') return object
      const blob = await readStoredImageBlob(database, object.id)
      if (!blob) return null
      return {
        ...object,
        src: URL.createObjectURL(blob),
      }
    }),
  )

  const objects = restoredObjects.filter((object): object is RestoredBoardObject => Boolean(object))

  return {
    objects,
    settings: persistedDraft.settings,
    viewport: persistedDraft.viewport,
    selectionId: persistedDraft.selectionId,
    shuffleSeed: persistedDraft.shuffleSeed,
    paletteMode: persistedDraft.paletteMode,
    paletteStartColor: persistedDraft.paletteStartColor,
    gradientColorCount: persistedDraft.gradientColorCount,
  }
}

export async function clearBoardDraft() {
  const database = await openBoardDb()
  const persistedDraft = await readPersistedDraft(database)
  const transaction = database.transaction([BOARD_META_STORE, BOARD_IMAGE_STORE], 'readwrite')
  const metaStore = transaction.objectStore(BOARD_META_STORE)
  const imageStore = transaction.objectStore(BOARD_IMAGE_STORE)

  metaStore.delete(BOARD_DRAFT_KEY)
  persistedDraft?.objects.forEach((object) => {
    if (object.type === 'image') imageStore.delete(object.id)
  })

  await transactionDone(transaction)
}

export async function saveBoardDraft(snapshot: BoardDraftSnapshot) {
  const database = await openBoardDb()
  const previousDraft = await readPersistedDraft(database)
  const currentImages = snapshot.objects.filter(
    (object): object is Extract<RestoredBoardObject, { type: 'image' }> => object.type === 'image',
  )
  const previousImageIds = new Set(
    previousDraft?.objects
      .filter((object): object is PersistedImageObject => object.type === 'image')
      .map((image) => image.id) ?? [],
  )
  const currentImageIds = new Set(currentImages.map((image) => image.id))

  const nextDraft: PersistedDraft = {
    version: 1,
    objects: snapshot.objects.map((object) =>
      object.type === 'image' ? stripImageSource(object) : object,
    ),
    settings: snapshot.settings,
    viewport: snapshot.viewport,
    selectionId: snapshot.selectionId,
    shuffleSeed: snapshot.shuffleSeed,
    paletteMode: snapshot.paletteMode,
    paletteStartColor: snapshot.paletteStartColor,
    gradientColorCount: snapshot.gradientColorCount,
    savedAt: Date.now(),
  }

  const transaction = database.transaction([BOARD_META_STORE, BOARD_IMAGE_STORE], 'readwrite')
  const metaStore = transaction.objectStore(BOARD_META_STORE)
  const imageStore = transaction.objectStore(BOARD_IMAGE_STORE)

  for (const image of currentImages) {
    if (previousImageIds.has(image.id)) continue
    const response = await fetch(image.src)
    const blob = await response.blob()
    imageStore.put(blob, image.id)
  }

  previousImageIds.forEach((imageId) => {
    if (!currentImageIds.has(imageId)) imageStore.delete(imageId)
  })

  metaStore.put(nextDraft, BOARD_DRAFT_KEY)
  await transactionDone(transaction)
}
