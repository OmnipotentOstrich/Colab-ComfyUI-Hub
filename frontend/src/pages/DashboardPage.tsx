import React, { useEffect, useState } from 'react';
import {
  Rocket,
  Play,
  Square,
  RotateCw,
  Globe,
  Copy,
  Check,
  ExternalLink,
  Maximize2,
  Sliders,
  Cloud,
  KeyRound,
  Sparkles,
  CheckCircle2,
  RefreshCw,
} from 'lucide-react';
import {
  ComfyStatus,
  HubSettings,
  LogEntry,
  NavTab,
  SystemTelemetry,
  TunnelsState,
} from '../types';
import { apiFetch, setStoredToken } from '../services/api';
import { LogTerminal } from '../components/LogTerminal';

interface DashboardPageProps {
  telemetry: SystemTelemetry | null;
  comfy: ComfyStatus | null;
  tunnels: TunnelsState | null;
  settings: HubSettings | null;
  logs: LogEntry[];
  onRefreshOverview: () => void;
  onClearLogs: () => void;
  onNavigate: (tab: NavTab) => void;
  notify: (msg: string, type?: 'success' | 'error') => void;
}

export const DashboardPage: React.FC<DashboardPageProps> = ({
  telemetry,
  comfy,
  tunnels,
  settings,
  logs,
  onRefreshOverview,
  onClearLogs,
  onNavigate,
  notify,
}) => {
  const [installManager, setInstallManager] = useState(true);
  const [installTranslation, setInstallTranslation] = useState(true);
  const [vramMode, setVramMode] = useState(settings?.vram_mode || 'auto');
  const [fp16Vae, setFp16Vae] = useState(settings?.fp16_vae ?? true);
  const [disableMmapGdrive, setDisableMmapGdrive] = useState(settings?.disable_mmap_on_gdrive ?? true);
  const [extraArgs, setExtraArgs] = useState(settings?.comfy_extra_args || '');
  const [gdriveModels, setGdriveModels] = useState(settings?.enable_gdrive_models ?? true);
  const [gdriveOutput, setGdriveOutput] = useState(settings?.enable_gdrive_output ?? true);
  const [gdriveNodes, setGdriveNodes] = useState(settings?.enable_gdrive_nodes ?? true);
  const [autoTunnel, setAutoTunnel] = useState(settings?.auto_start_comfy_tunnel ?? false);
  const [newPin, setNewPin] = useState('');
  const [busy, setBusy] = useState(false);
  const [updatingHub, setUpdatingHub] = useState(false);
  const [copiedKey, setCopiedKey] = useState('');

  useEffect(() => {
    if (settings) {
      setVramMode(settings.vram_mode);
      setFp16Vae(settings.fp16_vae);
      setDisableMmapGdrive(settings.disable_mmap_on_gdrive ?? true);
      setExtraArgs(settings.comfy_extra_args);
      setGdriveModels(settings.enable_gdrive_models);
      setGdriveOutput(settings.enable_gdrive_output);
      setGdriveNodes(settings.enable_gdrive_nodes ?? true);
      setAutoTunnel(settings.auto_start_comfy_tunnel);
    }
  }, [settings]);

  const copyText = (key: string, val: string) => {
    navigator.clipboard.writeText(val);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(''), 1800);
  };

  const handleDeploy = async () => {
    setBusy(true);
    try {
      await apiFetch('/api/comfy/deploy', {
        method: 'POST',
        body: JSON.stringify({
          install_manager: installManager,
          install_translation: installTranslation,
        }),
      });
      notify('已开始一键部署/更新 ComfyUI，请在下方实时终端查看进度');
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleProcessAction = async (action: 'start' | 'stop' | 'restart') => {
    setBusy(true);
    try {
      await apiFetch(`/api/comfy/${action}`, {
        method: 'POST',
        body: action === 'start' ? JSON.stringify({}) : undefined,
      });
      notify(
        action === 'start'
          ? '正在启动 ComfyUI...'
          : action === 'restart'
          ? '正在重启 ComfyUI...'
          : '已停止 ComfyUI'
      );
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleSaveLaunchConfig = async () => {
    setBusy(true);
    try {
      await apiFetch('/api/settings', {
        method: 'PUT',
        body: JSON.stringify({
          vram_mode: vramMode,
          fp16_vae: fp16Vae,
          disable_mmap_on_gdrive: disableMmapGdrive,
          comfy_extra_args: extraArgs,
          enable_gdrive_models: gdriveModels,
          enable_gdrive_output: gdriveOutput,
          enable_gdrive_nodes: gdriveNodes,
          auto_start_comfy_tunnel: autoTunnel,
        }),
      });
      notify('配置已保存！若 ComfyUI 正在运行，重启后生效');
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleTunnelAction = async (
    name: 'hub' | 'comfy',
    action: 'start' | 'stop',
    provider: 'auto' | 'gradio' | 'cloudflare' | 'localhost_run' = 'auto',
    forceRestart = false
  ) => {
    setBusy(true);
    try {
      await apiFetch(`/api/tunnels/${action}`, {
        method: 'POST',
        body: JSON.stringify(
          action === 'start' ? { name, provider, force_restart: forceRestart } : { name }
        ),
      });
      notify(
        `${name === 'hub' ? '管理台' : 'ComfyUI'} 穿透隧道已${
          forceRestart ? '重新申请新域名' : action === 'start' ? '请求启动' : '停止'
        }`
      );
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleUpdatePin = async (disable = false) => {
    setBusy(true);
    try {
      const targetPin = disable ? '' : newPin.trim();
      const res = await apiFetch<{ token: string; auth_enabled: boolean }>('/api/auth/pin', {
        method: 'POST',
        body: JSON.stringify({ new_pin: targetPin }),
      });
      setStoredToken(res.token || '');
      if (!res.auth_enabled) setAutoTunnel(false);
      onRefreshOverview();
      setNewPin('');
      notify(res.auth_enabled ? '访问口令已更新' : '已切换为免口令访问模式');
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleSelfUpdateHub = async () => {
    setUpdatingHub(true);
    try {
      const res = await apiFetch<{
        ok: boolean;
        updated: boolean;
        restarting: boolean;
        message: string;
      }>('/api/system/self-update', { method: 'POST' });
      notify(res.message);
      if (res.restarting) {
        // Wait for Colab supervisor to hot-respawn uvicorn, then reload page
        const waitReady = async () => {
          for (let i = 0; i < 20; i += 1) {
            await new Promise((r) => setTimeout(r, 1200));
            try {
              const ping = await fetch('/api/auth/status', { credentials: 'include' });
              if (ping.ok) {
                window.location.reload();
                return;
              }
            } catch {
              // still restarting
            }
          }
          setUpdatingHub(false);
        };
        setTimeout(waitReady, 1500);
        return;
      }
      if (res.updated) {
        setTimeout(() => window.location.reload(), 900);
        return;
      }
    } catch (err: any) {
      notify(err.message, 'error');
    }
    setUpdatingHub(false);
  };

  const comfyStatus = comfy?.status || 'stopped';

  return (
    <div className="space-y-6">
      {/* Top Grid: Process Control & Dual Tunnels */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Card 1: One-Click Deploy & Process Lifecycle */}
        <div className="lg:col-span-7 studio-card p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-3 mb-4">
              <div className="flex items-center gap-2.5">
                <div className="w-9 h-9 rounded-lg bg-indigo-500/20 border border-indigo-400/30 flex items-center justify-center text-indigo-400">
                  <Rocket className="w-4 h-4" />
                </div>
                <div>
                  <h2 className="text-base font-semibold text-white">ComfyUI 环境部署与服务控制</h2>
                  <p className="text-xs text-zinc-400">
                    安装目录: <span className="font-mono text-zinc-300">{comfy?.comfy_dir || '/content/ComfyUI'}</span>
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={busy || updatingHub}
                  onClick={handleSelfUpdateHub}
                  title="免中断运行中的 ComfyUI 与 Qwen 模型，直接从 GitHub 拉取管理台最新代码并热刷新"
                  className="studio-btn-secondary text-xs py-1 px-2.5"
                >
                  <RefreshCw className={`w-3.5 h-3.5 text-indigo-400 ${updatingHub ? 'animate-spin' : ''}`} />
                  <span>{updatingHub ? '拉取更新中...' : '在线更新管理台'}</span>
                </button>
                {comfy?.installed ? (
                  <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    已就绪 {comfy.git_commit ? `(${comfy.git_commit})` : ''}
                  </span>
                ) : (
                  <span className="px-2.5 py-1 rounded-full text-xs font-medium bg-amber-500/15 text-amber-300 border border-amber-500/30">
                    待部署
                  </span>
                )}
              </div>
            </div>

            {/* Adaptive Recommendation Banner */}
            {telemetry?.recommendation && (
              <div className="bg-indigo-500/10 border border-indigo-500/20 rounded-lg p-3 mb-4 flex items-start gap-2.5">
                <Sparkles className="w-4 h-4 text-indigo-400 shrink-0 mt-0.5" />
                <div className="text-xs text-indigo-200/90 leading-relaxed">
                  <div>{telemetry.recommendation.summary}</div>
                  <div className="mt-1 font-mono text-[11px] text-indigo-300/80">
                    当前生效启动参数: {(comfy?.planned_args || []).join(' ')}
                  </div>
                </div>
              </div>
            )}

            <div className="flex flex-wrap items-center gap-4 mb-4 text-xs text-zinc-300">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={installManager}
                  onChange={(e) => setInstallManager(e.target.checked)}
                  className="rounded border-white/20 bg-black/40 text-indigo-500 focus:ring-indigo-500"
                />
                <span>部署时预装 ComfyUI-Manager 插件管家</span>
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={installTranslation}
                  onChange={(e) => setInstallTranslation(e.target.checked)}
                  className="rounded border-white/20 bg-black/40 text-indigo-500 focus:ring-indigo-500"
                />
                <span>预装原生画布简体中文汉化包</span>
              </label>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 pt-3 border-t border-white/[0.07]">
            <button
              type="button"
              disabled={busy || comfyStatus === 'installing' || comfyStatus === 'running'}
              onClick={handleDeploy}
              className="studio-btn-secondary"
            >
              <Rocket className="w-4 h-4 text-indigo-400" />
              <span>
                {comfyStatus === 'installing'
                  ? '正在部署中...'
                  : comfy?.installed
                  ? '拉取更新与校验依赖'
                  : '一键部署 ComfyUI'}
              </span>
            </button>

            {comfyStatus === 'running' || comfyStatus === 'starting' ? (
              <>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => handleProcessAction('restart')}
                  className="studio-btn-secondary"
                >
                  <RotateCw className="w-4 h-4 text-amber-400" />
                  <span>重启服务</span>
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => handleProcessAction('stop')}
                  className="studio-btn-danger"
                >
                  <Square className="w-4 h-4" />
                  <span>停止服务</span>
                </button>
              </>
            ) : (
              <button
                type="button"
                disabled={busy || !comfy?.installed || comfyStatus === 'installing'}
                onClick={() => handleProcessAction('start')}
                className="studio-btn-primary"
              >
                <Play className="w-4 h-4" />
                <span>启动 ComfyUI</span>
              </button>
            )}

            {comfyStatus === 'running' && (
              <button
                type="button"
                onClick={() => onNavigate('workspace')}
                className="studio-btn-secondary ml-auto border-indigo-500/30 text-indigo-300"
              >
                <Maximize2 className="w-4 h-4" />
                <span>进入原生画布</span>
              </button>
            )}
          </div>
        </div>

        {/* Card 2: Multi-Line Public Tunnels */}
        <div className="lg:col-span-5 studio-card p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2.5 mb-4">
              <div className="w-9 h-9 rounded-lg bg-amber-500/15 border border-amber-400/30 flex items-center justify-center text-amber-400">
                <Globe className="w-4 h-4" />
              </div>
              <div>
                <h2 className="text-base font-semibold text-white">多线路独立公网穿透隧道</h2>
                <p className="text-xs text-zinc-400">支持 Gradio 国内直通 / Cloudflare / SSH，画布入口独立验证 PIN</p>
              </div>
            </div>

            <div className="space-y-3">
              {(
                [
                  {
                    key: 'hub' as const,
                    title: '集成管理台主隧道',
                    info: tunnels?.hub,
                    localFallback: tunnels?.local_hub_url,
                  },
                  {
                    key: 'comfy' as const,
                    title: '原生 ComfyUI 专属隧道',
                    info: tunnels?.comfy,
                    localFallback: tunnels?.local_comfy_url,
                  },
                ] as const
              ).map(({ key, title, info, localFallback }) => (
                <div
                  key={key}
                  className="bg-[#0b0e16] border border-white/[0.07] rounded-lg p-3 space-y-2"
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span
                        className={`w-2 h-2 rounded-full ${
                          info?.status === 'running'
                            ? 'bg-emerald-400'
                            : info?.status === 'starting'
                            ? 'bg-amber-400 animate-pulse'
                            : 'bg-zinc-600'
                        }`}
                      />
                      <span className="text-xs font-medium text-zinc-200">{title}</span>
                      <span className="text-[11px] font-mono text-zinc-500">:{info?.local_port}</span>
                    </div>

                    {info?.status === 'running' || info?.status === 'starting' ? (
                      <div className="flex flex-wrap items-center justify-end gap-2">
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-white/[0.06] text-zinc-300">
                          {info.provider === 'gradio'
                            ? 'Gradio 国内直通'
                            : info.provider === 'localhost_run'
                            ? 'SSH 线路'
                            : 'Cloudflare'}
                        </span>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => handleTunnelAction(key, 'start', 'auto', true)}
                          className="text-[11px] text-indigo-300 hover:text-indigo-200"
                          title="在当前线路重新分配一个新的随机公网域名"
                        >
                          换新链接
                        </button>
                        {info.provider !== 'gradio' && (
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => handleTunnelAction(key, 'start', 'gradio', true)}
                            className="text-[11px] text-emerald-300 hover:text-emerald-200 font-medium"
                            title="切换为国内网络免改分流规则即可直连的 *.gradio.live 线路"
                          >
                            切国内直通
                          </button>
                        )}
                        {info.provider !== 'cloudflare' && (
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => handleTunnelAction(key, 'start', 'cloudflare', true)}
                            className="text-[11px] text-sky-300 hover:text-sky-200"
                            title="切换为 Cloudflare (*.trycloudflare.com) 穿透线路"
                          >
                            切CF
                          </button>
                        )}
                        {info.provider !== 'localhost_run' && (
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => handleTunnelAction(key, 'start', 'localhost_run', true)}
                            className="text-[11px] text-amber-300 hover:text-amber-200"
                            title="切换为 SSH (localhost.run) 独立穿透线路"
                          >
                            切SSH
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => handleTunnelAction(key, 'stop')}
                          className="text-[11px] text-rose-300 hover:text-rose-200"
                        >
                          断开
                        </button>
                      </div>
                    ) : (
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => handleTunnelAction(key, 'start', 'gradio')}
                          className="text-[11px] text-emerald-400 hover:text-emerald-300 font-medium"
                          title="优先使用国内直通 *.gradio.live 域名"
                        >
                          国内直通
                        </button>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => handleTunnelAction(key, 'start', 'cloudflare')}
                          className="text-[11px] text-indigo-400 hover:text-indigo-300"
                        >
                          CF线路
                        </button>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => handleTunnelAction(key, 'start', 'localhost_run')}
                          className="text-[11px] text-zinc-400 hover:text-zinc-200"
                        >
                          SSH线路
                        </button>
                      </div>
                    )}
                  </div>

                  {info?.public_url ? (
                    <div className="flex items-center gap-1.5">
                      <input
                        readOnly
                        value={info.public_url}
                        className="bg-black/40 border border-white/[0.08] rounded px-2.5 py-1 text-xs font-mono text-emerald-300 w-full focus:outline-none"
                      />
                      <button
                        type="button"
                        onClick={() => copyText(key, info.public_url!)}
                        className="p-1.5 rounded bg-white/[0.06] hover:bg-white/[0.12] text-zinc-300"
                        title="复制链接"
                      >
                        {copiedKey === key ? (
                          <Check className="w-3.5 h-3.5 text-emerald-400" />
                        ) : (
                          <Copy className="w-3.5 h-3.5" />
                        )}
                      </button>
                      <a
                        href={info.public_url}
                        target="_blank"
                        rel="noreferrer"
                        className="p-1.5 rounded bg-indigo-500/20 hover:bg-indigo-500/30 text-indigo-300"
                        title="新标签页打开"
                      >
                        <ExternalLink className="w-3.5 h-3.5" />
                      </a>
                    </div>
                  ) : (
                    <div className="text-[11px] text-zinc-500 font-mono truncate">
                      {info?.error ? (
                        <span className="text-amber-300/80">{info.error}</span>
                      ) : info?.status === 'starting' ? (
                        `正在向 ${
                          info.provider === 'gradio'
                            ? 'Gradio 国内直通'
                            : info.provider === 'localhost_run'
                            ? 'localhost.run SSH'
                            : 'Cloudflare'
                        } 节点申请 HTTPS 域名...`
                      ) : (
                        `本地直连: ${localFallback || ''}`
                      )}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Middle Row: Adaptive VRAM Flags, Hybrid Google Drive & Access PIN */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-8 studio-card p-5 space-y-4">
          <div className="flex items-center gap-2">
            <Sliders className="w-4 h-4 text-indigo-400" />
            <h3 className="text-sm font-semibold text-white">显存策略与 Google Drive 混合存储开关</h3>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs text-zinc-400 mb-1.5">显存调度模式 (VRAM Profile)</label>
              <select
                value={vramMode}
                onChange={(e) => setVramMode(e.target.value)}
                className="studio-input w-full"
              >
                <option value="auto">智能自适应推荐 (Auto - 根据当前 GPU 自动推导)</option>
                <option value="normalvram">标准均衡 (--normalvram · 适合 T4 跑 SDXL/1.5)</option>
                <option value="lowvram">低显存防爆 (--lowvram · 适合 T4 跑 Flux/视频大模型)</option>
                <option value="highvram">大显存常驻 (--highvram · 适合 L4 / A100 极速推理)</option>
                <option value="cpu">纯 CPU 兼容模式 (--cpu)</option>
              </select>
            </div>

            <div>
              <label className="block text-xs text-zinc-400 mb-1.5">附加自定义启动参数</label>
              <input
                type="text"
                value={extraArgs}
                onChange={(e) => setExtraArgs(e.target.value)}
                placeholder="例如: --preview-method auto --dont-upcast-attention"
                className="studio-input w-full font-mono text-xs"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1 text-xs text-zinc-300">
            <label className="flex items-center gap-2.5 bg-white/[0.02] border border-white/[0.06] rounded-lg p-2.5 cursor-pointer">
              <input
                type="checkbox"
                checked={fp16Vae}
                onChange={(e) => setFp16Vae(e.target.checked)}
                className="rounded border-white/20 bg-black/40 text-indigo-500"
              />
              <span>启用 FP16 VAE 省显存 (--fp16-vae)</span>
            </label>

            <label className="flex items-center gap-2.5 bg-white/[0.02] border border-white/[0.06] rounded-lg p-2.5 cursor-pointer">
              <input
                type="checkbox"
                checked={autoTunnel}
                onChange={(e) => setAutoTunnel(e.target.checked)}
                className="rounded border-white/20 bg-black/40 text-indigo-500"
              />
              <span>启动 ComfyUI 时开启公网画布（需 PIN，默认关闭）</span>
            </label>

            <label className="flex items-center gap-2.5 bg-white/[0.02] border border-white/[0.06] rounded-lg p-2.5 cursor-pointer">
              <input
                type="checkbox"
                checked={gdriveOutput}
                onChange={(e) => setGdriveOutput(e.target.checked)}
                className="rounded border-white/20 bg-black/40 text-indigo-500"
              />
              <span className="flex items-center gap-1.5">
                <Cloud className="w-3.5 h-3.5 text-emerald-400" />
                生成结果实时保存至 Google Drive (output/)
              </span>
            </label>

            <label className="flex items-center gap-2.5 bg-white/[0.02] border border-white/[0.06] rounded-lg p-2.5 cursor-pointer">
              <input
                type="checkbox"
                checked={gdriveModels}
                onChange={(e) => setGdriveModels(e.target.checked)}
                className="rounded border-white/20 bg-black/40 text-indigo-500"
              />
              <span className="flex items-center gap-1.5">
                <Cloud className="w-3.5 h-3.5 text-sky-400" />
                零拷贝挂载云盘共享模型库 (extra_model_paths.yaml)
              </span>
            </label>

            <label className="flex items-center gap-2.5 bg-white/[0.02] border border-white/[0.06] rounded-lg p-2.5 cursor-pointer sm:col-span-2">
              <input
                type="checkbox"
                checked={disableMmapGdrive}
                onChange={(e) => setDisableMmapGdrive(e.target.checked)}
                className="rounded border-white/20 bg-black/40 text-indigo-500"
              />
              <span>
                ⚡ 云盘模型极速顺序加载 (--disable-mmap · 消除 Google Drive 随机分页卡顿，提速 10~30 倍，大内存实例默认开启)
              </span>
            </label>

            <label className="flex items-center gap-2.5 bg-white/[0.02] border border-white/[0.06] rounded-lg p-2.5 cursor-pointer sm:col-span-2">
              <input
                type="checkbox"
                checked={gdriveNodes}
                onChange={(e) => setGdriveNodes(e.target.checked)}
                className="rounded border-white/20 bg-black/40 text-indigo-500"
              />
              <span className="flex items-center gap-1.5">
                <Cloud className="w-3.5 h-3.5 text-violet-400" />
                自动记忆并备份已装插件与本地自定义节点至 Google Drive，下次开机自动恢复 (custom_nodes/)
              </span>
            </label>
          </div>

          <div className="flex justify-end">
            <button type="button" disabled={busy} onClick={handleSaveLaunchConfig} className="studio-btn-primary">
              保存启动与云盘策略
            </button>
          </div>
        </div>

        {/* Access PIN Security Card */}
        <div className="lg:col-span-4 studio-card p-5 flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center gap-2 mb-2">
              <KeyRound className="w-4 h-4 text-amber-400" />
              <h3 className="text-sm font-semibold text-white">访问口令保护 (Access PIN)</h3>
            </div>
            <p className="text-xs text-zinc-400 leading-relaxed mb-4">
              防止 Cloudflare 随机公网域名意外泄露时他人操控你的 Colab 实例或浏览私有图库。
            </p>
            <input
              type="password"
              value={newPin}
              onChange={(e) => setNewPin(e.target.value)}
              placeholder="输入新访问口令..."
              className="studio-input w-full font-mono"
            />
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={busy || !newPin.trim()}
              onClick={() => handleUpdatePin(false)}
              className="studio-btn-secondary flex-1"
            >
              更新口令
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => handleUpdatePin(true)}
              className="studio-btn-danger"
            >
              关闭口令
            </button>
          </div>
        </div>
      </div>

      {/* Bottom: Live Unified Log Console */}
      <LogTerminal logs={logs} onClear={onClearLogs} />
    </div>
  );
};
