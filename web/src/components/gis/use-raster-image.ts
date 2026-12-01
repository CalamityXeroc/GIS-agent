import { useQueries } from '@tanstack/react-query'
import { useEffect, useMemo, useRef, useState } from 'react'

import {
  getDatasetProfile,
  getRasterImage,
  type RasterImage,
  type RasterStretchName,
} from '@/lib/api'

import type { GisLayer, GisLayerStyle } from './store'

/**
 * 栅格出图请求（DAIR-423，接口来自 DAIR-422 的 `/api/catalog/raster/image`）。
 *
 * 三条纪律：
 *
 * - **换样式就是换一张图**：`bands/stretch/ramp/size` 全部进 `queryKey`，任何一项变了
 *   都是另一份 PNG（服务端缓存键同样含这些参数），不会读到旧样式的图；
 * - **样式改动 debounce 300ms**：拖色带/切拉伸时连续改动只发最后一次，不刷爆请求。
 *   新增/移除图层**不 debounce**——空白比多等 300ms 更糟；
 * - **换样式时不空屏**：按图层记住最后一份成功结果（`lastRasters`），新图回来之前
 *   地图继续画旧图，只标「出图中」。
 *
 * 波段数（决定 `bands=1` 还是 `bands=1,2,3`）来自 `/api/catalog/datasets/profile` 的
 * `raster.band_count`——与右 dock 的元数据/波段下拉是同一份数据，同一 queryKey 复用缓存。
 * 单段栅格只发 `bands=<bandR>`：默认样式里 G/B 是 2/3，直接拼成 `1,2,3` 会被服务端
 * 判 `bad_bands`。
 */

/** 出图长边像素：1024 对图例/全图够用，也远低于服务端 2048 上限。 */
export const RASTER_SIZE = 1024

/** 样式改动合并窗口（毫秒）。 */
export const RASTER_DEBOUNCE_MS = 300

/** 服务端支持的拉伸方式（store 里的键 → 接口值）。 */
const STRETCH: Record<GisLayerStyle['stretch'], RasterStretchName> = {
  minmax: 'minmax',
  std: 'stddev',
  pct: 'percent',
}

export interface RasterRamp {
  key: string
  label: string
  /** 图例/色带条用的示意色，顺序 = 低 → 高。 */
  colors: string[]
}

/**
 * 栅格色带只有服务端实现的这三种（`gray|terrain|viridis`），示意色直接抠自
 * `raster_render._RAMP_ANCHORS`：图例色块与实际出图同一套颜色，不是另编一套。
 *
 * 不复用 `right-dock/palette.ts` 的 `RAMPS`：那套是矢量分级色彩的色带，
 * 其中 veg/blue/warm 服务端出图不支持；`terrain` 也与这里的同名色带不同色。
 */
export const RASTER_RAMPS: RasterRamp[] = [
  {
    key: 'terrain',
    label: '地形（水–草–褐–雪）',
    colors: ['#333399', '#00a0c8', '#91c866', '#b18e5c', '#f5f5f5'],
  },
  {
    key: 'viridis',
    label: 'Viridis（紫–绿–黄）',
    colors: ['#440154', '#31688e', '#35b779', '#fde725'],
  },
  { key: 'gray', label: '灰度（黑–白）', colors: ['#000000', '#ffffff'] },
]

export function rasterRampOf(key: string): RasterRamp {
  return RASTER_RAMPS.find((ramp) => ramp.key === key) ?? RASTER_RAMPS[0]
}

/** 图层样式 → 接口参数（波段数不足 3 时只取 R 波段，避免 `bad_bands`）。 */
export function rasterRequest(
  style: GisLayerStyle,
  bandCount: number
): { bands: string; stretch: RasterStretchName; ramp: string } {
  const count = Math.max(1, Math.floor(bandCount) || 1)
  const bands =
    count >= 3
      ? `${clampBand(style.bandR, count)},${clampBand(style.bandG, count)},${clampBand(style.bandB, count)}`
      : String(clampBand(style.bandR, count))
  return {
    bands,
    stretch: STRETCH[style.stretch] ?? 'minmax',
    ramp: RASTER_RAMPS.some((ramp) => ramp.key === style.ramp) ? style.ramp : 'gray',
  }
}

function clampBand(value: number, count: number): number {
  const band = Math.floor(Number(value) || 1)
  return Math.min(Math.max(band, 1), count)
}

export interface RasterImageState {
  raster?: RasterImage
  error?: Error
  /** 还没有任何影像可画（首次出图）。 */
  loading: boolean
  /** 已经有影像在图上，正在按新样式重出：画面不动，只标「出图中」。 */
  refreshing: boolean
  refetch: () => void
}

interface Descriptor {
  uid: number
  path: string
  bandCount: number | null
  bands: string
  stretch: RasterStretchName
  ramp: string
}

const signatureOf = (list: Descriptor[]) =>
  list
    .map((item) => `${item.uid}:${item.path}:${item.bands}:${item.stretch}:${item.ramp}`)
    .join('|')

/** 结构签名只看「哪些图层在栈里」：它变了不 debounce。 */
const structureOf = (list: Descriptor[]) =>
  list.map((item) => `${item.uid}:${item.path}`).join('|')

export function useRasterImages(layers: GisLayer[]): Record<string, RasterImageState> {
  const rasters = useMemo(() => layers.filter((layer) => layer.kind === 'raster'), [layers])

  // 波段数：与右 dock 同一个 queryKey，右 dock 已经拉过的这里直接命中缓存。
  const profiles = useQueries({
    queries: rasters.map((layer) => ({
      queryKey: ['dataset-profile', layer.path],
      queryFn: () => getDatasetProfile(layer.path),
      staleTime: 5 * 60_000,
      retry: false,
    })),
  })

  const descriptors: Descriptor[] = rasters.map((layer, index) => {
    const profile = profiles[index]
    const recorded = profile.data?.raster as { band_count?: number | null } | undefined
    // 画像还没回来 → 先不知道几段（不发请求）；画像失败 → 按 1 段试，服务端会回真实波段数。
    const bandCount = profile.data
      ? Math.max(1, Number(recorded?.band_count) || 1)
      : profile.isError
        ? 1
        : null
    const request = rasterRequest(layer.style, bandCount ?? 1)
    return { uid: layer.uid, path: layer.path, bandCount, ...request }
  })

  const ready = descriptors.filter((item) => item.bandCount !== null)
  const readySignature = signatureOf(ready)
  const readyRef = useRef(ready)
  readyRef.current = ready

  const [active, setActive] = useState<Descriptor[]>(ready)
  const activeRef = useRef(active)
  activeRef.current = active

  useEffect(() => {
    if (readySignature === signatureOf(activeRef.current)) return
    // 图层增删立即生效；只有「同一批图层的样式变了」才等 debounce 窗口。
    const delay =
      structureOf(readyRef.current) === structureOf(activeRef.current)
        ? RASTER_DEBOUNCE_MS
        : 0
    const timer = window.setTimeout(() => setActive(readyRef.current), delay)
    return () => window.clearTimeout(timer)
  }, [readySignature])

  const queries = useQueries({
    queries: active.map((item) => ({
      queryKey: ['raster-image', item.path, item.bands, item.stretch, item.ramp, RASTER_SIZE],
      queryFn: () =>
        getRasterImage(item.path, {
          bands: item.bands,
          stretch: item.stretch,
          ramp: item.ramp,
          size: RASTER_SIZE,
        }),
      staleTime: 5 * 60_000,
      gcTime: 30 * 60_000,
      retry: false,
    })),
  })

  // 按图层记最后一份成功结果：换样式时新 key 还没数据，地图继续画旧图。
  const lastRasters = useRef<Record<string, RasterImage>>({})

  // 只按「会改变返回值内容」的量算签名：拖右 dock 分隔条不该让地图权重跑一遍。
  const revision = active
    .map((item, index) => {
      const query = queries[index]
      return [
        item.path,
        item.bands,
        item.stretch,
        item.ramp,
        query?.status,
        query?.fetchStatus,
        query?.dataUpdatedAt,
        query?.errorUpdatedAt,
      ].join('/')
    })
    .join('|')

  return useMemo(() => {
    const result: Record<string, RasterImageState> = {}
    active.forEach((item, index) => {
      const query = queries[index]
      if (!query) return
      if (query.data) lastRasters.current[item.path] = query.data
      const raster = query.data ?? lastRasters.current[item.path]
      result[item.path] = {
        raster,
        error: (query.error as Error | null) ?? undefined,
        loading: !raster && (query.isPending || query.isFetching),
        refreshing: Boolean(raster) && query.isFetching,
        refetch: () => void query.refetch(),
      }
    })
    return result
  }, [revision])
}
