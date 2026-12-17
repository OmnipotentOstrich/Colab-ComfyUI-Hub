import React from 'react';
import {
  Cpu,
  HardDrive,
  Cloud,
  Play,
  Square,
  RotateCw,
  ExternalLink,
  Download,
  AlertTriangle,
  Activity,
  Bot,
  ZapOff,
} from 'lucide-react';
import { ComfyStatus, DownloadTask, NavTab, QwenState, SystemTelemetry, TunnelsState } from '../types';

interface TopTelemetryBarProps {
  telemetry: SystemTelemetry | null;
  comfy: ComfyStatus | null;
  qwen?: QwenState | null;
  tunnels: TunnelsState | null;
  downloads: DownloadTask[];
  onStartComfy: () => void;
  onStopComfy: () => void;
  onRestartComfy: () => void;
  onUnloadQwen?: () => void;
  onNavigate: (tab: NavTab) => void;
  busyAction: boolean;
}

const MiniBar: React.FC<{ percent: number; alert?: 'ok' | 'warning' | 'critical' }> = ({
  percent,
  alert = 'ok',
}) => {
  const clamped = Math.min(100, Math.max(0, percent || 0));
  const color =
    alert === 'critical' || clamped > 92
      ? 'bg-rose-500'
      : alert === 'warning' || clamped > 80
      ? 'bg-amber-400'
      : 'bg-indigo-500';
  return (
    <div className="w-20 h-1.5 bg-white/[0.08] rounded-full overflow-hidden">
      <div className={`h-full ${color} transition-all duration-500`} style={{ width: `${clamped}%` }} />
    </div>
  );
};

export const TopTelemetryBar: React.FC<TopTelemetryBarProps> = ({
  telemetry,
  comfy,
  qwen,
  tunnels,
  downloads,
  onStartComfy,
  onStopComfy,
  onRestartComfy,
  onUnloadQwen,
  onNavigate,
  busyAction,
}) => {
  const activeDownloads = downloads.filter((d) => d.status === 'downloading' || d.status === 'queued');
  const comfyStatus = comfy?.status || 'stopped';
  const isLocalHost =
    window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost';
  const isColabHost =
    window.location.hostname.endsWith('.colab.dev') ||
    window.location.hostname.endsWith('.googleusercontent.com');
  const comfyUrl = isLocalHost
    ? tunnels?.local_comfy_url
    : isColabHost
    ? tunnels?.comfy?.colab_proxy_url || tunnels?.comfy?.public_url
    : tunnels?.comfy?.public_url || tunnels?.comfy?.colab_proxy_url;

  const statusMeta: Record<string, { dot: string; label: string }> = {
    running: { dot: 'bg-emerald-400 animate-pulse', label: 'ComfyUI 运行中' },
    starting: { dot: 'bg-amber-400 animate-pulse', label: '正在启动...' },
    installing: { dot: 'bg-sky-400 animate-pulse', label: '正在部署环境...' },
    error: { dot: 'bg-rose-500', label: '进程异常' },
    stopped: { dot: 'bg-zinc-500', label: 'ComfyUI 未启动' },
  };
  const currentMeta = statusMeta[comfyStatus] || statusMeta.stopped;

  return (
    <header className="sticky top-0 z-30 bg-[#0c0f17]/95 backdrop-blur-md border-b border-white/[0.08]">
      <div className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
        {/* Left: Real-time Hardware & Storage Gauges */}
        <div className="flex flex-wrap items-center gap-4 text-xs">
          {/* GPU & VRAM */}
          <div className="flex items-center gap-2.5 bg-white/[0.03] border border-white/[0.06] rounded-lg px-3 py-1.5">
            <Cpu className={`w-4 h-4 ${telemetry?.gpu.available ? 'text-emerald-400' : 'text-zinc-500'}`} />
            <div>
              <div className="flex items-center gap-2">
                <span className="font-medium text-zinc-200 max-w-[160px] truncate">
                  {telemetry?.gpu.name || '探测硬件中...'}
                </span>
                {telemetry?.gpu.available && telemetry.gpu.temperature_c !== null && (
                  <span className="text-[11px] font-mono text-zinc-400">{telemetry.gpu.temperature_c}°C</span>
                )}
              </div>
              {telemetry?.gpu.available ? (
                <div className="flex items-center gap-2 mt-0.5">
                  <MiniBar percent={telemetry.gpu.vram_percent} />
                  <span className="font-mono text-[11px] text-zinc-400">
                    显存 {telemetry.gpu.vram_used_gb}/{telemetry.gpu.vram_total_gb}GB
                  </span>
                </div>
              ) : (
                <span className="text-[11px] text-amber-300/90">无 GPU 加速</span>
              )}
            </div>
          </div>

          {/* System RAM */}
          {telemetry && (
            <div className="hidden xl:flex items-center gap-2.5 bg-white/[0.03] border border-white/[0.06] rounded-lg px-3 py-1.5">
              <Activity className="w-4 h-4 text-sky-400" />
              <div>
                <div className="text-zinc-300 font-medium">系统内存 (RAM)</div>
                <div className="flex items-center gap-2 mt-0.5">
                  <MiniBar percent={telemetry.ram.percent} />
                  <span className="font-mono text-[11px] text-zinc-400">
                    {telemetry.ram.used_gb}/{telemetry.ram.total_gb}GB
                  </span>
                </div>
              </div>
            </div>
          )}

          {/* Colab Temp Disk */}
          {telemetry?.local_disk && (
            <button
              type="button"
              onClick={() => onNavigate('gallery')}
              title="点击查看磁盘占用详情与清理缓存"
              className={`flex items-center gap-2.5 rounded-lg px-3 py-1.5 border text-left transition-colors ${
                telemetry.local_disk.alert_level === 'critical'
                  ? 'bg-rose-500/15 border-rose-500/40'
                  : telemetry.local_disk.alert_level === 'warning'
                  ? 'bg-amber-500/10 border-amber-500/30'
                  : 'bg-white/[0.03] border-white/[0.06] hover:bg-white/[0.06]'
              }`}
            >
              <HardDrive
                className={`w-4 h-4 ${
                  telemetry.local_disk.alert_level === 'critical'
                    ? 'text-rose-400 animate-bounce'
                    : telemetry.local_disk.alert_level === 'warning'
                    ? 'text-amber-400'
                    : 'text-indigo-400'
                }`}
              />
              <div>
                <div className="flex items-center gap-1.5">
                  <span className="text-zinc-300 font-medium">临时磁盘</span>
                  <span className="font-mono text-[11px] text-zinc-400">
                    剩 {telemetry.local_disk.free_gb}GB
                  </span>
                </div>
                <div className="flex items-center gap-2 mt-0.5">
                  <MiniBar
                    percent={telemetry.local_disk.percent}
                    alert={telemetry.local_disk.alert_level}
                  />
                  <span className="font-mono text-[11px] text-zinc-400">{telemetry.local_disk.percent}%</span>
                </div>
              </div>
            </button>
          )}

          {/* Google Drive Status */}
          <div className="hidden md:flex items-center gap-2 bg-white/[0.03] border border-white/[0.06] rounded-lg px-3 py-1.5">
            <Cloud className={`w-4 h-4 ${telemetry?.gdrive_mounted ? 'text-emerald-400' : 'text-zinc-500'}`} />
            <div>
              <div className="font-medium text-zinc-300">
                {telemetry?.gdrive_mounted ? 'Google Drive 已同步' : '云盘未挂载'}
              </div>
              <div className="text-[11px] font-mono text-zinc-400">
                {telemetry?.gdrive_mounted && telemetry.gdrive_disk
                  ? `剩余 ${telemetry.gdrive_disk.free_gb} GB`
                  : '纯临时盘模式'}
              </div>
            </div>
          </div>
        </div>

        {/* Right: Active Downloads, Qwen VRAM Pill & ComfyUI Quick Controls */}
        <div className="flex items-center gap-2.5">
          {qwen && (qwen.loaded_vram_total_gb > 0 || qwen.ollama_ready || qwen.llama_server_ready) && (
            <div className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-violet-500/12 border border-violet-400/25 text-xs">
              <button
                type="button"
                onClick={() => onNavigate('qwen')}
                className="inline-flex items-center gap-1.5 text-violet-200 hover:text-white font-medium"
              >
                <Bot className="w-3.5 h-3.5 text-violet-400" />
                <span>
                  Qwen{' '}
                  {qwen.loaded_vram_total_gb > 0
                    ? `占显存 ${qwen.loaded_vram_total_gb}G`
                    : qwen.llama_server_ready
                    ? '推理驻留中'
                    : '引擎就绪'}
                </span>
              </button>
              {onUnloadQwen && (qwen.loaded_vram_total_gb > 0 || qwen.llama_server_ready || qwen.ollama_ready) && (
                <button
                  type="button"
                  onClick={onUnloadQwen}
                  title="一键从 GPU 显存卸载 Qwen 模型（释放显存给 ComfyUI）"
                  className="ml-1 px-2 py-0.5 rounded bg-rose-500/20 hover:bg-rose-500/35 border border-rose-400/30 text-rose-200 text-[11px] font-medium inline-flex items-center gap-1 transition-colors"
                >
                  <ZapOff className="w-3 h-3" />
                  <span>卸载显存</span>
                </button>
              )}
            </div>
          )}

          {activeDownloads.length > 0 && (
            <button
              type="button"
              onClick={() => onNavigate('models')}
              className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-sky-500/15 border border-sky-400/30 text-sky-300 text-xs font-medium hover:bg-sky-500/25 transition-colors"
            >
              <Download className="w-3.5 h-3.5 animate-bounce" />
              <span>下载中 ({activeDownloads.length})</span>
              <span className="font-mono text-[11px] text-sky-200/80">
                {activeDownloads[0].speed_text}
              </span>
            </button>
          )}

          <div className="flex items-center gap-2 bg-white/[0.04] border border-white/[0.08] rounded-lg px-3 py-1.5">
            <span className={`w-2 h-2 rounded-full ${currentMeta.dot}`} />
            <span className="text-xs font-medium text-zinc-200">{currentMeta.label}</span>

            <div className="h-3.5 w-px bg-white/[0.1] mx-1" />

            {comfyStatus === 'running' || comfyStatus === 'starting' ? (
              <>
                <button
                  type="button"
                  disabled={busyAction}
                  onClick={onRestartComfy}
                  title="重启 ComfyUI"
                  className="p-1 rounded hover:bg-white/[0.1] text-zinc-300 hover:text-white transition-colors"
                >
                  <RotateCw className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  disabled={busyAction}
                  onClick={onStopComfy}
                  title="停止 ComfyUI"
                  className="p-1 rounded hover:bg-rose-500/20 text-rose-300 transition-colors"
                >
                  <Square className="w-3.5 h-3.5" />
                </button>
              </>
            ) : (
              <button
                type="button"
                disabled={busyAction || !comfy?.installed || comfyStatus === 'installing'}
                onClick={onStartComfy}
                title={comfy?.installed ? '启动 ComfyUI' : '请先在控制台一键部署 ComfyUI'}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-300 text-xs font-medium disabled:opacity-40 transition-colors"
              >
                <Play className="w-3 h-3" />
                <span>启动</span>
              </button>
            )}

            {comfyStatus === 'running' && comfyUrl && (
              <a
                href={comfyUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 ml-1 px-2 py-0.5 rounded bg-indigo-500/20 hover:bg-indigo-500/30 text-indigo-300 text-xs font-medium transition-colors"
              >
                <span>新窗口画布</span>
                <ExternalLink className="w-3 h-3" />
              </a>
            )}
          </div>
        </div>
      </div>

      {/* Low Disk / Hardware Warning Banners */}
      {telemetry?.alerts && telemetry.alerts.length > 0 && (
        <div className="px-4 py-1.5 bg-amber-500/10 border-t border-amber-500/20 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs text-amber-200">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
            <span>{telemetry.alerts[0].message}</span>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('gallery')}
            className="text-xs font-medium text-amber-300 hover:text-amber-100 underline"
          >
            前往空间清理
          </button>
        </div>
      )}
    </header>
  );
};
