import { useQuery } from '@tanstack/react-query'
import {
  Columns2,
  Eye,
  FileSearch,
  Image as ImageIcon,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
} from 'lucide-react'
import { useState } from 'react'

import { Empty } from '@/components/ui/empty'
import { Skeleton } from '@/components/ui/skeleton'
import { TitledCard } from '@/components/ui/titled-card'
import {
  ApiError,
  auditImageUrl,
  getRunAudit,
  type RunAuditCompliance,
  type RunAuditMapItem,
} from '@/lib/api'
import { cn } from '@/lib/utils'

function formatEntry(item: unknown): string {
  if (typeof item === 'string') return item
  if (item && typeof item === 'object') {
    const rec = item as Record<string, unknown>
    const head = rec.code ?? rec.id ?? rec.rule ?? rec.check ?? rec.name ?? ''
    const body = rec.message ?? rec.detail ?? rec.reason ?? rec.summary ?? rec.title ?? ''
    if (head && body) return `${String(head)}：${String(body)}`
    if (body) return String(body)
    if (head) return String(head)
    try {
      return JSON.stringify(rec)
    } catch {
      return String(item)
    }
  }
  return String(item ?? '')
}

function severityTone(severity: string): string {
  const s = severity.toLowerCase()
  if (s === 'critical' || s === 'error' || s === 'block' || s === 'high') {
    return 'border-destructive/40 bg-destructive/10 text-destructive'
  }
  if (s === 'warn' || s === 'warning' || s === 'medium') {
    return 'border-warning/40 bg-warning/10 text-warning'
  }
  return 'border-border bg-muted text-muted-foreground'
}

function StatusChip({
  tone,
  children,
}: {
  tone: 'ok' | 'warn' | 'fail' | 'muted'
  children: React.ReactNode
}) {
  const cls =
    tone === 'ok'
      ? 'border-success/40 bg-success/10 text-success'
      : tone === 'warn'
        ? 'border-warning/40 bg-warning/10 text-warning'
        : tone === 'fail'
          ? 'border-destructive/40 bg-destructive/10 text-destructive'
          : 'border-border bg-muted text-muted-foreground'
  return (
    <span
      className={cn(
        'inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium tabular-nums',
        cls
      )}
    >
      {children}
    </span>
  )
}

function laneLabel(lane: string | null): string {
  if (!lane) return '未记录'
  const normalized = lane.trim().toUpperCase()
  if (normalized === 'A' || normalized === 'LANE_A') return '车道 A（标准）'
  if (normalized === 'B' || normalized === 'LANE_B') return '车道 B（反证核验）'
  if (normalized === 'C' || normalized === 'LANE_C') return '车道 C（多路径高保障）'
  return lane
}

function MapComparisonCard({ runId, item }: { runId: string; item: RunAuditMapItem }) {
  const hasBefore = Boolean(item.before_image_rel_path)
  const [viewMode, setViewMode] = useState<'side' | 'after' | 'before'>(hasBefore ? 'side' : 'after')

  const afterUrl = auditImageUrl(runId, item.image_rel_path)
  const beforeUrl = item.before_image_rel_path
    ? auditImageUrl(runId, item.before_image_rel_path)
    : null
  const title = item.spec_title || item.image_rel_path.split('/').pop() || item.image_rel_path

  return (
    <div className="space-y-3 rounded-lg border border-border bg-background/60 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0 space-y-0.5">
          <div className="truncate text-xs font-medium text-foreground" title={item.image_rel_path}>
            {title}
          </div>
          <div className="truncate font-mono text-[10.5px] text-muted-foreground">
            {item.image_rel_path}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {item.hard_passed === true ? (
            <StatusChip tone="ok">硬门禁通过</StatusChip>
          ) : item.hard_passed === false ? (
            <StatusChip tone="fail">
              硬门禁未过{item.hard_failed_ids.length ? ` (${item.hard_failed_ids.length})` : ''}
            </StatusChip>
          ) : (
            <StatusChip tone="muted">硬门禁未记录</StatusChip>
          )}
          {item.quality_score !== null ? (
            <StatusChip tone="muted">质量分 {item.quality_score.toFixed(1)}</StatusChip>
          ) : null}
          {item.vlm_score !== null ? (
            <StatusChip tone="muted">VLM {item.vlm_score.toFixed(1)}</StatusChip>
          ) : null}
          {item.redraw_round !== null ? (
            <StatusChip tone="muted">第 {item.redraw_round} 轮</StatusChip>
          ) : null}
        </div>
      </div>

      {hasBefore && beforeUrl ? (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] text-muted-foreground">重绘前后对比</span>
          <div
            role="group"
            aria-label="对比视图切换"
            className="inline-flex items-center gap-0.5 rounded-full border border-border bg-card p-0.5 text-[11px]"
          >
            <button
              type="button"
              onClick={() => setViewMode('side')}
              className={cn(
                'inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-medium transition-colors',
                viewMode === 'side'
                  ? 'bg-accent text-accent-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              )}
            >
              <Columns2 className="size-3" />
              并排
            </button>
            <button
              type="button"
              onClick={() => setViewMode('before')}
              className={cn(
                'inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-medium transition-colors',
                viewMode === 'before'
                  ? 'bg-accent text-accent-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              )}
            >
              <Eye className="size-3" />
              重绘前
            </button>
            <button
              type="button"
              onClick={() => setViewMode('after')}
              className={cn(
                'inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-medium transition-colors',
                viewMode === 'after'
                  ? 'bg-accent text-accent-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              )}
            >
              <Eye className="size-3" />
              最终图
            </button>
          </div>
        </div>
      ) : null}

      <div
        className={cn(
          'grid gap-3',
          hasBefore && beforeUrl && viewMode === 'side' ? 'md:grid-cols-2' : 'grid-cols-1'
        )}
      >
        {hasBefore && beforeUrl && (viewMode === 'side' || viewMode === 'before') ? (
          <figure className="space-y-1.5 overflow-hidden rounded-md border border-border bg-card p-2">
            <figcaption className="flex items-center justify-between text-[11px] text-muted-foreground">
              <span>重绘前基线图</span>
              <span className="truncate font-mono text-[10px]">
                {item.before_image_rel_path?.split('/').pop()}
              </span>
            </figcaption>
            <img
              src={beforeUrl}
              alt={`${title} 重绘前`}
              loading="lazy"
              className="max-h-[360px] w-full rounded border border-border bg-muted/30 object-contain"
            />
          </figure>
        ) : null}

        {viewMode === 'side' || viewMode === 'after' ? (
          <figure className="space-y-1.5 overflow-hidden rounded-md border border-border bg-card p-2">
            <figcaption className="flex items-center justify-between text-[11px] text-muted-foreground">
              <span>最终成图</span>
              {item.vlm_verdict ? <span>{item.vlm_verdict}</span> : null}
            </figcaption>
            <img
              src={afterUrl}
              alt={`${title} 最终成图`}
              loading="lazy"
              className="max-h-[360px] w-full rounded border border-border bg-muted/30 object-contain"
            />
          </figure>
        ) : null}
      </div>

      {item.hard_failed_ids.length > 0 ? (
        <p className="text-[11px] text-destructive">
          未通过检查项：{item.hard_failed_ids.join('、')}
        </p>
      ) : null}
      {item.remaining_defects.length > 0 ? (
        <ul className="space-y-1 border-t border-border pt-2 text-[11px] text-muted-foreground">
          {item.remaining_defects.map((defect, index) => (
            <li key={index} className="break-words">
              · {formatEntry(defect)}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}

interface ComplianceSummaryEntry {
  mapPath: string
  compliance: RunAuditCompliance
}

export function RunAuditPanel({ runId }: { runId: string }) {
  const auditQuery = useQuery({
    queryKey: ['run-audit', runId],
    queryFn: () => getRunAudit(runId),
    retry: false,
  })

  if (auditQuery.isLoading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-28 w-full" />
        <Skeleton className="h-32 w-full" />
        <Skeleton className="h-56 w-full" />
      </div>
    )
  }

  if (auditQuery.isError) {
    const isNotFound = auditQuery.error instanceof ApiError && auditQuery.error.status === 404
    return (
      <Empty
        icon={FileSearch}
        title={isNotFound ? '暂无审计数据' : '审计数据加载失败'}
        description={
          isNotFound
            ? '当前 run 尚未产生 trace 或 Harness v2 审计边车（空间体检 / 门禁 / 成图质量）。'
            : auditQuery.error instanceof ApiError
              ? auditQuery.error.message
              : '请确认控制台服务仍在运行。'
        }
        className="min-h-[240px]"
      />
    )
  }

  const audit = auditQuery.data
  if (!audit) {
    return (
      <Empty
        icon={FileSearch}
        title="暂无审计数据"
        description="未读取到该 run 的审计报告。"
        className="min-h-[240px]"
      />
    )
  }

  const { forensics, invariants, cartography } = audit
  const complianceItems: ComplianceSummaryEntry[] = cartography.maps
    .filter((m): m is RunAuditMapItem & { compliance: RunAuditCompliance } => m.compliance !== null)
    .map((m) => ({ mapPath: m.image_rel_path, compliance: m.compliance }))
  const anyBlocked = complianceItems.some((entry) => entry.compliance.blocked)

  return (
    <div className="space-y-4" data-testid="run-audit-panel">
      {/* 模块 A：空间体检 */}
      <TitledCard
        title="模块 A · 空间体检"
        icon={FileSearch}
        iconTone={forensics.alert_count > 0 ? 'warning' : 'primary'}
        meta={
          <span className="inline-flex items-center gap-1.5">
            {forensics.available ? (
              <StatusChip tone={forensics.alert_count > 0 ? 'warn' : 'ok'}>
                告警 {forensics.alert_count}
              </StatusChip>
            ) : (
              <StatusChip tone="muted">未采集</StatusChip>
            )}
            {forensics.dataset_count > 0 ? (
              <span className="tabular-nums">{forensics.dataset_count} 个数据集</span>
            ) : null}
          </span>
        }
      >
        {!forensics.available ? (
          <Empty
            icon={FileSearch}
            title="未找到空间体检报告"
            description="当前工作区暂无 .gis_agent/forensics.json 或 forensics_* 事件。"
            className="min-h-[140px] border-0 bg-transparent py-6"
          />
        ) : forensics.findings.length === 0 ? (
          <p className="text-xs text-muted-foreground">
            已完成 {forensics.dataset_count} 个数据集体检，未发现异常告警。
          </p>
        ) : (
          <div className="space-y-2">
            {Object.keys(forensics.severity_counts).length > 0 ? (
              <div className="flex flex-wrap items-center gap-1.5 pb-1">
                {Object.entries(forensics.severity_counts).map(([sev, count]) => (
                  <span
                    key={sev}
                    className={cn(
                      'inline-flex items-center rounded-full border px-2 py-0.5 text-[10.5px] font-medium tabular-nums',
                      severityTone(sev)
                    )}
                  >
                    {sev}: {count}
                  </span>
                ))}
              </div>
            ) : null}
            <ul className="divide-y divide-border">
              {forensics.findings.map((finding, index) => (
                <li key={`${finding.code}-${index}`} className="flex items-start gap-2.5 py-2 text-xs">
                  <span
                    className={cn(
                      'mt-0.5 shrink-0 rounded border px-1.5 py-0.5 font-mono text-[10px] uppercase',
                      severityTone(finding.severity)
                    )}
                  >
                    {finding.severity}
                  </span>
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                      <span className="font-mono text-[11px] font-medium text-foreground">
                        {finding.code}
                      </span>
                      {finding.dataset ? (
                        <span className="truncate font-mono text-[10.5px] text-muted-foreground">
                          {finding.dataset}
                        </span>
                      ) : null}
                    </div>
                    {finding.message ? (
                      <p className="break-words text-muted-foreground">{finding.message}</p>
                    ) : null}
                  </div>
                </li>
              ))}
            </ul>
          </div>
        )}
      </TitledCard>

      {/* 模块 B：守恒与物理门禁 */}
      <TitledCard
        title="模块 B · 守恒与物理门禁"
        icon={SlidersHorizontal}
        iconTone={invariants.passed === false || invariants.hard_block ? 'warning' : 'primary'}
        meta={
          <span className="inline-flex items-center gap-1.5">
            {invariants.available ? (
              invariants.passed === true ? (
                <StatusChip tone="ok">已通过</StatusChip>
              ) : invariants.passed === false ? (
                <StatusChip tone="fail">未通过</StatusChip>
              ) : (
                <StatusChip tone="muted">已记录</StatusChip>
              )
            ) : (
              <StatusChip tone="muted">未采集</StatusChip>
            )}
          </span>
        }
      >
        {!invariants.available ? (
          <Empty
            icon={SlidersHorizontal}
            title="未记录守恒与物理门禁"
            description="当前 run 的 trace 中不包含 invariant_audit / verification / refutation 事件。"
            className="min-h-[140px] border-0 bg-transparent py-6"
          />
        ) : (
          <div className="space-y-3 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <StatusChip tone="muted">{laneLabel(invariants.lane)}</StatusChip>
              {invariants.profile ? (
                <StatusChip tone="muted">档位 {invariants.profile}</StatusChip>
              ) : null}
              <StatusChip tone={invariants.refutation_executed ? 'ok' : 'muted'}>
                {invariants.refutation_executed ? '反证已执行' : '反证未执行'}
              </StatusChip>
              {invariants.hard_block ? <StatusChip tone="fail">硬阻断</StatusChip> : null}
              {invariants.gis_contract_block ? (
                <StatusChip tone="fail">GIS 契约阻断</StatusChip>
              ) : null}
            </div>

            {invariants.summary ? (
              <p className="leading-relaxed text-muted-foreground">{invariants.summary}</p>
            ) : null}

            {invariants.blocking_findings.length > 0 ? (
              <div className="space-y-1.5">
                <div className="font-medium text-destructive tabular-nums">
                  Blocking（{invariants.blocking_findings.length}）
                </div>
                <ul className="space-y-1 rounded-md border border-destructive/30 bg-destructive/5 px-3 py-2 text-destructive">
                  {invariants.blocking_findings.map((entry, index) => (
                    <li key={index} className="break-words">
                      · {formatEntry(entry)}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}

            {invariants.advisory_findings.length > 0 ? (
              <div className="space-y-1.5">
                <div className="font-medium text-warning tabular-nums">
                  Advisory（{invariants.advisory_findings.length}）
                </div>
                <ul className="space-y-1 rounded-md border border-warning/30 bg-warning/5 px-3 py-2 text-warning">
                  {invariants.advisory_findings.map((entry, index) => (
                    <li key={index} className="break-words">
                      · {formatEntry(entry)}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}

            {invariants.blocking_findings.length === 0 &&
            invariants.advisory_findings.length === 0 ? (
              <p className="text-muted-foreground">无 blocking 或 advisory 条目。</p>
            ) : null}
          </div>
        )}
      </TitledCard>

      {/* 模块 D：出版级制图与重绘对比 */}
      <TitledCard
        title="模块 D · 出版级制图与重绘对比"
        icon={ImageIcon}
        meta={<span className="tabular-nums">{cartography.count} 张成图</span>}
      >
        {!cartography.available || cartography.maps.length === 0 ? (
          <Empty
            icon={ImageIcon}
            title="暂无制图审图产物"
            description="未在 trace 或 output/ 中检测到带审计边车的地图图片。"
            className="min-h-[140px] border-0 bg-transparent py-6"
          />
        ) : (
          <div className="space-y-4">
            {cartography.maps.map((item) => (
              <MapComparisonCard key={item.image_rel_path} runId={runId} item={item} />
            ))}
          </div>
        )}
      </TitledCard>

      {/* 地图合规闸门 */}
      <TitledCard
        title="地图合规闸门"
        icon={anyBlocked ? ShieldAlert : ShieldCheck}
        iconTone={anyBlocked ? 'warning' : 'primary'}
        meta={
          complianceItems.length > 0 ? (
            <StatusChip tone={anyBlocked ? 'fail' : 'ok'}>
              {anyBlocked ? '存在阻断' : '未阻断'}
            </StatusChip>
          ) : (
            <StatusChip tone="muted">无合规边车</StatusChip>
          )
        }
      >
        {complianceItems.length === 0 ? (
          <Empty
            icon={ShieldCheck}
            title="暂无地图合规记录"
            description="成图未附带 .compliance.json 边车，或本 run 未执行合规闸门。"
            className="min-h-[120px] border-0 bg-transparent py-6"
          />
        ) : (
          <ul className="divide-y divide-border text-xs">
            {complianceItems.map(({ mapPath, compliance }) => (
              <li key={mapPath} className="space-y-1.5 py-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="truncate font-mono text-[11px] text-foreground">{mapPath}</span>
                  <div className="flex items-center gap-1.5">
                    <StatusChip tone={compliance.blocked ? 'fail' : compliance.level === 'warn' ? 'warn' : 'ok'}>
                      {compliance.blocked ? '已阻断' : compliance.level || '通过'}
                    </StatusChip>
                    {compliance.watermark ? (
                      <StatusChip tone="muted">水印：{compliance.watermark}</StatusChip>
                    ) : null}
                  </div>
                </div>
                {compliance.notice ? (
                  <p className="break-words text-muted-foreground">{compliance.notice}</p>
                ) : null}
                {compliance.findings.length > 0 ? (
                  <ul className="space-y-1 pl-3 text-[11px] text-muted-foreground">
                    {compliance.findings.map((finding, index) => (
                      <li key={index} className="break-words">
                        · {formatEntry(finding)}
                      </li>
                    ))}
                  </ul>
                ) : null}
              </li>
            ))}
          </ul>
        )}
      </TitledCard>
    </div>
  )
}
