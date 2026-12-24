/** 控制台 API 客户端：本机 token + 运行态读写。 */

const TOKEN_STORAGE_KEY = 'gis-agent-web-token'

/** 从 URL（`?token=`，`gis-agent web` 打印的那种）或 localStorage 取 token。 */
export function readToken(): string {
  if (typeof window === 'undefined') return ''
  try {
    const fromUrl = new URLSearchParams(window.location.search).get('token')
    if (fromUrl) {
      window.localStorage.setItem(TOKEN_STORAGE_KEY, fromUrl)
      return fromUrl
    }
    return window.localStorage.getItem(TOKEN_STORAGE_KEY) ?? ''
  } catch {
    return ''
  }
}

export function apiUrl(
  path: string,
  params: Record<string, string | number | undefined> = {}
): URL {
  const url = new URL(path, window.location.origin)
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) url.searchParams.set(key, String(value))
  }
  return url
}

/** SSE 用不了自定义请求头，token 走查询参数（服务端两种都认）。 */
export function runEventsUrl(runId: string, since = 0): string {
  const url = apiUrl(`/api/runs/${encodeURIComponent(runId)}/events`, { since })
  const token = readToken()
  if (token) url.searchParams.set('token', token)
  return url.toString()
}

export class ApiError extends Error {
  status: number
  /** 服务端 `detail` 原文（字符串，或预览超时这类结构化对象）。 */
  detail?: unknown

  constructor(status: number, message: string, detail?: unknown) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  const token = readToken()
  if (token) headers.set('X-Web-Token', token)
  if (init.body && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json')

  const response = await fetch(apiUrl(path), { ...init, headers })
  if (!response.ok) {
    let detail: string = response.statusText
    let payload: unknown
    try {
      const body = (await response.json()) as { detail?: unknown }
      payload = body.detail
      if (typeof body.detail === 'string') detail = body.detail
      else if (body.detail) detail = JSON.stringify(body.detail)
    } catch {
      /* 非 JSON 错误体：保留状态文本 */
    }
    throw new ApiError(response.status, detail, payload)
  }
  return (await response.json()) as T
}

export type RunStatus =
  | 'queued'
  | 'running'
  | 'awaiting_plan'
  | 'stopping'
  | 'succeeded'
  | 'failed'
  | 'stopped'
  | 'interrupted'

export interface PlanRow {
  label: string
  value: string
}

export interface PlanPayload {
  round?: number
  text?: string
  rows?: PlanRow[]
  goal?: string
  deadline?: string
}

export type RunProfile = 'standard' | 'verified_single' | 'high_assurance'

export type PermissionMode = 'auto' | 'read-only' | 'ask'

export interface ViewportContext {
  bbox: [number, number, number, number] | number[] | null
  zoom: number | null
  visible_layers: string[]
  selected_features: Record<string, string[]>
}

export interface RunDetail {
  id: string
  goal: string
  status: RunStatus
  created_at: string
  started_at: string | null
  ended_at: string | null
  duration_s: number | null
  turns: number
  tokens: number
  repairs: number
  model: string
  current_tool: string
  verdict: string | null
  error: string
  resume_from: string | null
  engine_run_id: string | null
  trace_path: string | null
  stop_requested: boolean
  plan: PlanPayload | null
  last_seq?: number
  /** 三车道档位（P4-2a）。 */
  profile?: RunProfile
  /** 执行权限模式（P4-2a）。 */
  permission_mode?: PermissionMode
  /** 附加的地图视口上下文（P4-2a）。 */
  viewport_context?: ViewportContext | null
  /** services 重启后 jobs.json 里没有的 run：详情由 trace 回放，只读 */
  readonly?: boolean
  source?: 'job' | 'trace'
}

export interface RunList {
  items: RunDetail[]
  count: number
  queue: number
}

export const TERMINAL_STATUS: RunStatus[] = ['succeeded', 'failed', 'stopped', 'interrupted']

export function isTerminal(status: RunStatus | undefined): boolean {
  return status !== undefined && TERMINAL_STATUS.includes(status)
}

export function getRun(runId: string): Promise<RunDetail> {
  return request<RunDetail>(`/api/runs/${encodeURIComponent(runId)}`)
}

export function listRuns(): Promise<RunList> {
  return request<RunList>('/api/runs')
}

export interface CreateRunInput {
  goal: string
  /** 留空 = 用配置里的 engine.max_turns。 */
  max_turns?: number
  /** false = 计划卡照发但不等确认，直接开始。 */
  plan_gate?: boolean
  /** 三车道执行档位。 */
  profile?: RunProfile
  /** 执行权限模式。 */
  permission_mode?: PermissionMode
  /** 当前地图视口上下文（前置注入引擎，不污染列表标题）。 */
  viewport_context?: ViewportContext | null
}

/** POST /api/runs：入队一个 run，返回 202 + 新 run 的初始状态。 */
export function createRun(input: CreateRunInput): Promise<{ run: RunDetail }> {
  return request<{ run: RunDetail }>('/api/runs', {
    method: 'POST',
    body: JSON.stringify(input),
  })
}

export function stopRun(runId: string): Promise<{ ok: boolean; run: RunDetail }> {
  return request(`/api/runs/${encodeURIComponent(runId)}/stop`, { method: 'POST' })
}

export function injectRun(
  runId: string,
  text: string
): Promise<{ ok: boolean; run: RunDetail }> {
  return request(`/api/runs/${encodeURIComponent(runId)}/inject`, {
    method: 'POST',
    body: JSON.stringify({ text }),
  })
}

export function decidePlan(
  runId: string,
  action: 'start' | 'revise' | 'cancel',
  text = ''
): Promise<{ ok: boolean; run: RunDetail }> {
  return request(`/api/runs/${encodeURIComponent(runId)}/plan`, {
    method: 'POST',
    body: JSON.stringify({ action, text }),
  })
}

export function resumeRun(runId: string): Promise<{ run: RunDetail }> {
  return request(`/api/runs/${encodeURIComponent(runId)}/resume`, { method: 'POST' })
}

// ---------------------------------------------------------------- Harness v2 审计（P4-2）

export interface RunAuditFinding {
  severity: string
  code: string
  dataset: string | null
  message: string
}

export interface RunAuditForensics {
  available: boolean
  schema_version: string | null
  generated_at: string | null
  elapsed_ms: number | null
  alert_count: number
  severity_counts: Record<string, number>
  affected_datasets: string[]
  findings: RunAuditFinding[]
  cross_layer_alerts: Record<string, unknown>[]
  critical_alerts: string[]
  dataset_count: number
  trace_events: Array<{ event: string; ts: string | null; payload: Record<string, unknown> }>
}

export interface RunAuditInvariants {
  available: boolean
  passed: boolean | null
  blocking_findings: unknown[]
  advisory_findings: unknown[]
  hard_block: boolean
  gis_contract_block: boolean
  lane: string | null
  profile: string | null
  refutation_executed: boolean
  refutation: Record<string, unknown> | null
  model_proof: Record<string, unknown> | null
  summary: string
}

export interface RunAuditCompliance {
  blocked: boolean
  level: string
  findings: Array<Record<string, unknown>>
  watermark: string | null
  notice: string | null
}

export interface RunAuditMapItem {
  image_rel_path: string
  before_image_rel_path: string | null
  hard_passed: boolean | null
  hard_failed_ids: string[]
  quality_score: number | null
  vlm_score: number | null
  vlm_verdict: string | null
  status: string | null
  passed: boolean | null
  redraw_round: number | null
  remaining_defects: unknown[]
  round_summaries: unknown[]
  spec_title: string | null
  compliance: RunAuditCompliance | null
}

export interface RunAuditCartography {
  available: boolean
  count: number
  maps: RunAuditMapItem[]
}

export interface RunAuditReport {
  run_id: string
  trace_available: boolean
  forensics: RunAuditForensics
  invariants: RunAuditInvariants
  cartography: RunAuditCartography
}

export function getRunAudit(runId: string): Promise<RunAuditReport> {
  return request<RunAuditReport>(`/api/runs/${encodeURIComponent(runId)}/audit`)
}

/** 审计图片同源地址：img 标签带不了自定义请求头，token 走查询参数。 */
export function auditImageUrl(runId: string, relPath: string): string {
  const url = apiUrl(`/api/runs/${encodeURIComponent(runId)}/audit/image`, { path: relPath })
  const token = readToken()
  if (token) url.searchParams.set('token', token)
  return url.toString()
}

// ---------------------------------------------------------------- 看板（S4）

export interface HealthItem {
  label: string
  status: 'ok' | 'warn'
  detail: string
}

export interface HealthQueue extends HealthItem {
  length: number
  running: number
}

export interface MetricsKpis {
  runs: number
  pass_rate: number
  passed: number
  failed: number
  unverified: number
  duration_p50_s: number | null
  duration_p90_s: number | null
  duration_n: number
  tokens_total: number
  prompt_tokens: number
  tokens_cached: number
  cache_ratio: number
  tool_failures: number
  repairs: number
  turns: number
}

export interface DailyBucket {
  date: string
  runs: number
  passed: number
  failed: number
  tokens: number
  tool_failures: number
  by_model: Record<string, number>
}

export interface ModelUsage {
  model: string
  calls: number
  runs: number
  tokens: number
  cached_tokens: number
  prompt_tokens: number
  cache_ratio: number
}

export interface GapItem {
  label: string
  count: number
  runs: number
}

export interface MetricsSummary {
  window: { days: number; since: string; until: string; timezone: string }
  kpis: MetricsKpis
  daily: DailyBucket[]
  models: ModelUsage[]
  gaps: GapItem[]
  health: { kernel: HealthItem; arcgis: HealthItem; model: HealthItem; queue: HealthQueue }
  /** 全部 run 数（不受窗口限制） */
  total_runs: number
  runs_in_window: number
  /** 退化输入（空目录/全坏/样本过少）的说明；正常为 null */
  warning: string | null
}

export function getMetrics(days = 7): Promise<MetricsSummary> {
  return request<MetricsSummary>(`/api/metrics/summary?days=${days}`)
}

export interface DiagnosticsErrorItem {
  type: string
  label: string
  count: number
  covered_count: number
  coverage_ratio: number
  covered: boolean
  tools: string[]
  sample_tasks: string[]
  memory_keys: string[]
}

export interface DiagnosticsReport {
  window_days: number
  run_count: number
  bad_lines: number
  total_failures: number
  top_errors: DiagnosticsErrorItem[]
  model_cost_breakdown: ModelUsage[]
}

export function getDiagnostics(days = 7): Promise<DiagnosticsReport> {
  return request<DiagnosticsReport>(`/api/metrics/diagnostics?days=${days}`)
}

export interface TraceRow {
  run_id: string
  started_at: string
  finished_at: string | null
  day: string
  status: string
  turns: number
  tokens: number
  cached_tokens: number
  duration_s: number | null
  verdict: 'pass' | 'fail' | null
  passed: boolean | null
  goal: string
  problems: string[]
  repairs: number
  tool_failures: number
  models: Record<string, number>
  event_count: number
}

export type VerdictFilter = '' | 'pass' | 'fail' | 'none'

export interface TraceFilters {
  since?: string
  until?: string
  status?: string
  pass?: VerdictFilter
  q?: string
  limit?: number
  offset?: number
}

export interface TraceList {
  items: TraceRow[]
  /** 本页条数 */
  count: number
  /** 筛选后的总条数 */
  total: number
  limit: number
  offset: number
}

export function listTraces(filters: TraceFilters = {}): Promise<TraceList> {
  const params = new URLSearchParams()
  const push = (key: string, value: string | number | undefined) => {
    if (value !== undefined && value !== '') params.set(key, String(value))
  }
  push('since', filters.since)
  push('until', filters.until)
  push('status', filters.status)
  push('pass', filters.pass)
  push('q', filters.q)
  push('limit', filters.limit)
  push('offset', filters.offset)
  const query = params.toString()
  return request<TraceList>(`/api/traces${query ? `?${query}` : ''}`)
}

export interface TraceEvent {
  seq: number
  ts: string
  event: string
  payload?: Record<string, unknown>
}

export interface TraceDetail extends TraceRow {
  events: TraceEvent[]
  report: string | null
}

export function getTraceDetail(runId: string): Promise<TraceDetail> {
  return request<TraceDetail>(`/api/traces/${encodeURIComponent(runId)}`)
}

/** 下载地址：浏览器直接打开，token 走查询参数（下载链接带不了请求头）。 */
export function traceDownloadUrl(runId: string, kind: 'jsonl' | 'md'): string {
  const url = apiUrl(`/api/traces/${encodeURIComponent(runId)}/download`, { kind })
  const token = readToken()
  if (token) url.searchParams.set('token', token)
  return url.toString()
}

// ---------------------------------------------------------------- 配置（S5）

export interface ConfigActive {
  /** 供应商预设 id（`custom` = 反代/自建），只是元信息。 */
  provider: string
  model: string
  api_base: string
  /** 只给后 4 位；没有 key 或 key 太短时为空串。 */
  key_tail: string
  /** 配置文件不存在时为 false：前端据此走首次配置引导。 */
  config_exists: boolean
}

export interface ConfigMeta {
  /** 服务端当前工作区（绝对路径，本机控制台只读展示）。 */
  workspace: string
  path: string
  backup_dir: string
  size_bytes: number
  /** 配置文件不存在时为 false；此时 GET 返回 {} + sha256:""。 */
  config_exists: boolean
  /** 有排队/运行中的 run 时为 true：此时写配置一律 409。 */
  busy: boolean
  busy_run: string | null
  writable: boolean
  /** 「当前生效」摘要：真正被引擎读取的 model/api_base/key 尾部。 */
  active: ConfigActive
}

export interface EngineBudget {
  max_turns?: number
  max_repairs?: number
  context_soft_limit_tokens?: number
  kernel_idle_timeout_seconds?: number
  kernel_exec_timeout_seconds?: number
  [key: string]: unknown
}

export interface LlmConfig {
  provider?: string
  model?: string
  /** 空串 = 官方默认地址；反代通常以 `/v1` 结尾。 */
  api_base?: string
  /** 单次请求超时（秒），服务端限定 5 ~ 3600。 */
  timeout?: number
  /** 服务端永远返回脱敏值（`sk-…后4位`），不会回传真 key。 */
  api_key?: string
  fallback_models?: string[]
  routing_rules?: Record<string, string[]>
  engine?: EngineBudget
  temperature?: number
  max_tokens?: number
  [key: string]: unknown
}

/** GET /api/config：脱敏配置 + 乐观并发令牌 + 运行中标志。 */
export type ConfigResponse = LlmConfig & { sha256: string; _meta: ConfigMeta }

export interface ConfigDiffRow {
  path: string
  before: unknown
  after: unknown
  secret?: boolean
}

export interface ConfigSaveResult {
  ok: boolean
  sha256: string
  backup: string | null
  diff: ConfigDiffRow[]
  saved_at: string
  path: string
  restored_from?: string
}

export interface ConfigBackup {
  name: string
  size_bytes: number
  created_at: string
  sha256: string
}

export interface ConfigBackupList {
  items: ConfigBackup[]
  count: number
  dir: string
}

export type EngineNumberKey =
  | 'max_turns'
  | 'max_repairs'
  | 'context_soft_limit_tokens'
  | 'kernel_idle_timeout_seconds'
  | 'kernel_exec_timeout_seconds'

/** 只带改动字段的补丁；服务端按白名单再校验一次。 */
export interface ConfigPatch {
  provider?: string
  model?: string
  api_base?: string
  timeout?: number
  routing_rules?: Record<string, string[]>
  fallback_models?: string[]
  engine?: Partial<Record<EngineNumberKey, number>>
  temperature?: number
  max_tokens?: number
}

export interface ProviderPreset {
  id: string
  name: string
  /** 空串表示预设不自带地址（`custom`）。 */
  default_base: string
  key_required: boolean
  hint: string
}

export interface ProviderList {
  items: ProviderPreset[]
  count: number
}

export interface ConfigTestRequest {
  provider?: string
  api_base: string
  model?: string
  /** 省略 = 后端读已保存的真 key；脱敏值会被拒绝。 */
  api_key?: string
}

export interface ConfigTestResult {
  ok: boolean
  latency_ms: number
  /** 最多 20 个候选模型名。 */
  models: string[]
  /** 失败原因（后端已脱敏）；成功时为空串。 */
  error: string
  provider?: string
  api_base?: string
  model?: string
  key_source?: 'config' | 'request' | 'none'
  has_key?: boolean
}

export function getConfig(): Promise<ConfigResponse> {
  return request<ConfigResponse>('/api/config')
}

export function getProviders(): Promise<ProviderList> {
  return request<ProviderList>('/api/config/providers')
}

/** 现场测连接：失败也返回 200 + `ok:false`，只有请求本身出错才抛。 */
export function testConnection(body: ConfigTestRequest): Promise<ConfigTestResult> {
  return request<ConfigTestResult>('/api/config/test', {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export function saveConfig(
  patch: ConfigPatch,
  baseSha: string,
  apiKey?: string
): Promise<ConfigSaveResult> {
  const body: { base_sha256: string; patch: ConfigPatch; api_key?: string } = {
    base_sha256: baseSha,
    patch,
  }
  // 留空 = 不改：不要把空串/脱敏值发上去。
  if (apiKey && apiKey.trim()) body.api_key = apiKey.trim()
  return request<ConfigSaveResult>('/api/config', {
    method: 'PUT',
    body: JSON.stringify(body),
  })
}

export function listConfigBackups(): Promise<ConfigBackupList> {
  return request<ConfigBackupList>('/api/config/backups')
}

export function revertConfig(name: string): Promise<ConfigSaveResult> {
  return request<ConfigSaveResult>(`/api/config/revert/${encodeURIComponent(name)}`, {
    method: 'POST',
  })
}

// ---------------------------------------------------------------- 数据资产（S6）

export interface DatasetItem {
  path: string
  kind: string
  container: string
  name: string
  size: number
  mtime: number
  crs_name: string
  wkid: number | null
  geom_type: string
  feature_count: number | null
  /** [minX, minY, maxX, maxY]；catalog 只存 bbox，没有几何。 */
  extent: number[] | null
  field_count: number
  source: string
  license: string
  acquired_at: string
  /**
   * 扫描时的降级原因（DAIR-369）：`.gdb` 枚举不出成员、或名字含非法字符
   * （WTF-8 破损名）时给可读原因，前端标「不可读」，而不是一个空白节点。
   */
  error?: string
}

export interface DatasetList {
  items: DatasetItem[]
  count: number
  limit: number
  offset: number
  has_more: boolean
  counts: Record<string, number>
}

export interface DatasetField {
  name: string
  alias: string
  type: string
  length: number
  nullable: boolean
  samples: unknown[]
  null_ratio: number | null
  numeric: boolean
  sample_count: number
  min?: number
  max?: number
  range_basis?: string
}

export interface DatasetProfile extends DatasetItem {
  fields: DatasetField[]
  numeric_fields: string[]
  raster: Record<string, unknown>
  extra: Record<string, unknown>
  /** 栅格逐波段元数据（DAIR-328）；非栅格或读不到时为空数组。 */
  bands?: RasterBand[]
  bands_info?: BandsInfo
}

/** 单段栅格的元数据；统计值读不到时 `unavailable` 给原因，不给 0 冒充。 */
export interface RasterBand {
  band: number
  name: string
  dtype: string | null
  min: number | null
  max: number | null
  mean: number | null
  nodata: number | null
  width: number | null
  height: number | null
  cell_size: number | null
  color_interpretation: string | null
  unavailable: string | null
}

export interface BandsInfo {
  band_count: number | null
  cached: boolean
  elapsed_ms: number
  budget_ms?: number
  unavailable: string | null
  notes: string[]
}

/** `profile.raster` 里 catalog 扫描时算好的整幅汇总（字段随数据源变化）。 */
export interface RasterSummary {
  band_count?: number | null
  cell_size?: number | null
  width?: number | null
  height?: number | null
  nodata?: number | null
  min?: number | null
  max?: number | null
  mean?: number | null
  [key: string]: unknown
}

export interface DatasetQuery {
  kind?: string
  q?: string
  limit?: number
  offset?: number
}

export function listDatasets(query: DatasetQuery = {}): Promise<DatasetList> {
  const params = new URLSearchParams()
  if (query.kind) params.set('kind', query.kind)
  if (query.q) params.set('q', query.q)
  if (query.limit !== undefined) params.set('limit', String(query.limit))
  if (query.offset !== undefined) params.set('offset', String(query.offset))
  const search = params.toString()
  return request<DatasetList>(`/api/catalog/datasets${search ? `?${search}` : ''}`)
}

/** 数据目录扫描状态（DAIR-346）：`POST /api/catalog/scan` 返回里的 `scan`。 */
export interface CatalogScanState {
  running: boolean
  started_at: string | null
  /** 这一轮扫描的结束时间（带毫秒）；变一次就说明又扫完了一轮。 */
  finished_at: string | null
  elapsed_ms: number | null
  triggered_by: string
  discovered: number
  scanned: number
  skipped: number
  removed: number
  merged: number
  /** 整轮失败的原文（此时目录树仍是旧数据）；`errors` 是单文件级失败。 */
  error: string
  errors: string[]
  runs: number
}

export interface CatalogScanTrigger {
  triggered: boolean
  /** `started` 真开了；`running` 已有一轮在跑；`unchanged` 文件没变化。 */
  reason: 'started' | 'running' | 'unchanged'
  scan: CatalogScanState
}

/** 只读状态（不触发扫描）。 */
export function getCatalogScan(): Promise<CatalogScanState> {
  return request<CatalogScanState>('/api/catalog/scan')
}

/** 触发一次增量扫描（服务端后台跑；已在下 / 没变化时直接回，不会并发扫）。
 *
 * ``force``：上次失败后文件没变也要真的重扫一次（刷新按钮用）。
 */
export function triggerCatalogScan(force = false): Promise<CatalogScanTrigger> {
  const query = force ? '?force=1' : ''
  return request<CatalogScanTrigger>(`/api/catalog/scan${query}`, { method: 'POST' })
}

/** 路径走 path 段（可能含空格/中文/反斜杠），先整段编码再拼。 */
export function getDatasetProfile(path: string): Promise<DatasetProfile> {
  return request<DatasetProfile>(
    `/api/catalog/datasets/${encodeURIComponent(path)}/profile`
  )
}

export interface PreviewCacheMeta {
  hit: boolean
  key: string
  elapsed_ms: number
  /** 只在未命中时出现：真正读几何花了多久。 */
  read_ms?: number
}

export interface GeoJSONGeometry {
  type: string
  coordinates?: unknown
}

export interface GeoJSONFeature {
  type: 'Feature'
  properties: Record<string, unknown>
  geometry: GeoJSONGeometry | null
}

export interface LayerPreview {
  path: string
  name: string
  kind: string
  wkid: number | null
  crs_name: string
  /** 非 4326/3857 时给「未做投影变换」，页面必须显式横幅。 */
  crs_warning: string | null
  /** DAIR-299：CRS 归一成功时为 "EPSG:4326"；降级（无 pyproj / wkid 未知）为 null。 */
  crs: string | null
  bbox: [number, number, number, number]
  feature_count: number | null
  field_count: number
  returned_features: number
  point_count: number
  /** 本次服务端生效的读取上限（视口预览比兜底上限宽，见 D1）。 */
  max_features: number
  truncated: boolean
  oversized?: boolean
  /** 服务端实际给的读取预算（秒，DAIR-368）：前端不自己猜 10s，展示以它为准。 */
  budget_s?: number
  /** 本次简化用的顶点预算（0 = 只回了 bbox）。 */
  point_budget?: number
  /** 简化容差（数据坐标系单位）：越小越保真，诊断用。 */
  tolerance?: number | null
  /** 原始顶点数（简化前）。 */
  input_points?: number
  /** 真的丢了顶点（共享边界仍逐点对齐，只是容差内简化）。 */
  simplified?: boolean
  /** 读取超时后降级重试的结果：要素变少 + 简化更粗，不是全集。 */
  degraded?: {
    code?: string
    reason?: string
    feature_limit?: number
    point_budget?: number
    timeout_s?: number
    first_blocked_ms?: number
  } | null
  cache: PreviewCacheMeta
  geojson: { type: 'FeatureCollection'; features: GeoJSONFeature[] }
  /** 本次请求带的视口（4326）。null = 没按视口读（全量前 N 条）。 */
  view_bbox: [number, number, number, number] | null
  view_zoom: number | null
  /** 视口内真实要素数；null = 没按视口读，或服务端说不清（catalog 无此层）。 */
  total_in_view: number | null
  /** 视口内要素是否精确（内核扫到上限时只能给下限）。 */
  view_count_exact: boolean
  /** `returned_features / total_in_view`；视口里没东西时为 null。 */
  coverage: number | null
}

/** 预览请求的选项（DAIR-386）：不给视口就退化回「全量前 N 条」。 */
export interface LayerPreviewQuery {
  /** 服务端按几何类型自适应（点 5000 / 线 12000 / 面 3000）；不传就用服务端的。 */
  maxFeatures?: number
  fields?: string[]
  /** 地图视口（EPSG:4326）：四边形 minx,miny,maxx,maxy。 */
  bbox?: [number, number, number, number] | null
  zoom?: number
}

export function getLayerPreview(
  path: string,
  { maxFeatures, fields = [], bbox = null, zoom }: LayerPreviewQuery = {}
): Promise<LayerPreview> {
  const params = new URLSearchParams({ path })
  if (maxFeatures) params.set('max_features', String(maxFeatures))
  // 唯一值/分级符号化要在地图上按字段着色，属性列必须随几何一起带回来。
  if (fields.length > 0) params.set('fields', fields.join(','))
  if (bbox) params.set('bbox', bbox.map((value) => value.toFixed(6)).join(','))
  if (typeof zoom === 'number') params.set('zoom', String(Math.floor(zoom)))
  return request<LayerPreview>(`/api/catalog/preview?${params.toString()}`)
}

// ------------------------------------------------- 栅格出图（DAIR-422 / DAIR-423）

/** 服务端接受的拉伸方式（前端 store 里的 `std`/`pct` 在请求前映射过来）。 */
export type RasterStretchName = 'minmax' | 'percent' | 'stddev'

export interface RasterImageQuery {
  /** `1`（单波段按色带上色）或 `1,2,3`（R,G,B 逐波段拉伸后合成）。 */
  bands: string
  stretch: RasterStretchName
  ramp: string
  /** 长边像素上限，默认 1024（图例/全图够用，本期不做瓦片）。 */
  size?: number
}

export interface RasterImageBandStats {
  band: number
  dtype: string
  min: number | null
  max: number | null
  /** 实际参与拉伸的上下界（`minmax` 时等于 min/max）。 */
  lo: number | null
  hi: number | null
  nodata: number | null
}

/** `GET /api/catalog/raster/image` 的返回体。 */
export interface RasterImage {
  /** `/api/catalog/raster/image.png?id=<hash>`，图片走文件流不塞 base64。 */
  png_url: string
  width: number
  height: number
  /** `[w, s, e, n]`，EPSG:4326；服务端认不出坐标系时为 null。 */
  bbox: [number, number, number, number] | null
  bands: number[]
  band_count: number
  stretch: string
  /** 单波段是色带名；多波段合成时固定 `"rgb"`。 */
  ramp: string
  stats: { per_band: RasterImageBandStats[]; nodata: number | null }
  crs: string | null
  /**
   * `pixel`（已 warp 到 4326，像素级重投影）/ `none`（源就是 4326/3857）/`bbox-only`（只转了四至，如没 GDAL 的兜底）/ null（认不出坐标系）。
   */
  reproject: string | null
  source_size: [number, number] | null
  cached: boolean
  elapsed_ms: number
}

export function getRasterImage(path: string, query: RasterImageQuery): Promise<RasterImage> {
  const params = new URLSearchParams({
    path,
    bands: query.bands,
    stretch: query.stretch,
    ramp: query.ramp,
    size: String(query.size ?? 1024),
  })
  return request<RasterImage>(`/api/catalog/raster/image?${params.toString()}`)
}

/** PNG 用 `<image>` / MapLibre 的 image source 取，token 照现有约定拼查询参数。 */
export function rasterImageUrl(pngUrl: string): string {
  const url = new URL(pngUrl, window.location.origin)
  const token = readToken()
  if (token && !url.searchParams.has('token')) url.searchParams.set('token', token)
  return url.toString()
}

// ------------------------------------------------- 唯一值 / 分级断点（DAIR-328）

export interface DistinctValue {
  value: string | number | boolean | null
  count: number
}

export interface DistinctBreakBasis {
  method: string
  values: number
  sampled?: boolean
  reason?: string
}

/** `GET /api/catalog/distinct`：唯一值清单 + 可选分位断点。 */
export interface DistinctResult {
  path: string
  kind: string
  field: string
  field_type: string
  /** 按出现次数降序。 */
  values: DistinctValue[]
  /** 真实基数（不是本页条数）。 */
  total_distinct: number
  null_count: number
  /** `values` 被 `limit` 截断。 */
  truncated: boolean
  breaks?: number[]
  counts?: number[]
  classes?: number
  break_basis?: DistinctBreakBasis
  cache: { hit: boolean; build_ms?: number; rows?: number; truncated?: boolean; source?: string }
  elapsed_ms: number
}

export interface DistinctQuery {
  limit?: number
  /** 传 `quantile` 时额外返回分位断点。 */
  breaks?: 'quantile'
  classes?: number
}

export function getDistinct(
  path: string,
  field: string,
  query: DistinctQuery = {}
): Promise<DistinctResult> {
  const params = new URLSearchParams({ path, field })
  if (query.limit !== undefined) params.set('limit', String(query.limit))
  if (query.breaks) params.set('breaks', query.breaks)
  if (query.classes !== undefined) params.set('classes', String(query.classes))
  return request<DistinctResult>(`/api/catalog/distinct?${params.toString()}`)
}

// ------------------------------------------------- 属性表分页 / 排序 / 筛选（DAIR-328）

/** `/api/catalog/rows` 回的字段元信息（`type` 来自 arcpy：OID/Integer/Double/String/Date）。 */
export interface CatalogField {
  name: string
  alias?: string
  type?: string
  length?: number
}

/** `/rows` 的行缓存元信息：`truncated` 为真表示表大于缓存上限，`total` 只覆盖已缓存部分。 */
export interface RowsCacheMeta {
  hit: boolean
  build_ms: number
  rows: number
  truncated: boolean
  source: string
  notes: string[]
}

/** `GET /api/catalog/rows`：服务端分页 / 排序 / 单条件筛选。 */
export interface CatalogRowsResult {
  path: string
  kind: string
  fields: CatalogField[]
  rows: Record<string, unknown>[]
  offset: number
  limit: number
  /** **筛选后**的总行数（不是本页条数）。 */
  total: number
  returned: number
  truncated: boolean
  order: string
  dir: 'asc' | 'desc'
  where: string
  cache: RowsCacheMeta
  elapsed_ms: number
}

export interface CatalogRowsQuery {
  offset?: number
  limit?: number
  /** 排序字段：必须命中真实字段白名单。 */
  order?: string
  dir?: 'asc' | 'desc'
  /** 单条件筛选：`字段 op 值`（op ∈ =,!=,<>,>,<,>=,<=,LIKE）。 */
  where?: string
}

export function getCatalogRows(
  path: string,
  query: CatalogRowsQuery = {}
): Promise<CatalogRowsResult> {
  const params = new URLSearchParams({ path })
  if (query.offset !== undefined) params.set('offset', String(query.offset))
  if (query.limit !== undefined) params.set('limit', String(query.limit))
  if (query.order) params.set('order', query.order)
  if (query.dir) params.set('dir', query.dir)
  if (query.where) params.set('where', query.where)
  return request<CatalogRowsResult>(`/api/catalog/rows?${params.toString()}`)
}

// ---------------------------------------------------------------- 成果包（S6）

export interface ReportItem {
  name: string
  dir: string
  kind: 'package' | 'provenance'
  size: number
  mtime: number
  url: string
}

export interface ReportList {
  items: ReportItem[]
  count: number
  root: string
  names: string[]
}

export function listReports(): Promise<ReportList> {
  return request<ReportList>('/api/reports')
}

/** iframe / 下载链接带不了请求头，token 走查询参数（服务端两种都认）。 */
export function reportUrl(name: string, download = false): string {
  const encoded = name
    .split('/')
    .map((segment) => encodeURIComponent(segment))
    .join('/')
  const url = apiUrl(`/api/reports/${encoded}`, download ? { download: 'true' } : {})
  const token = readToken()
  if (token) url.searchParams.set('token', token)
  return url.toString()
}
