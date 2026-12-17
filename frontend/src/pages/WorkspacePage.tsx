import React, { useState } from 'react';
import {
  Play,
  Globe,
  ExternalLink,
  RefreshCw,
  RotateCw,
  AlertCircle,
  Zap,
} from 'lucide-react';
import { ComfyStatus, TunnelsState } from '../types';
import { apiFetch } from '../services/api';

interface WorkspacePageProps {
  comfy: ComfyStatus | null;
  tunnels: TunnelsState | null;
  onRefreshOverview: () => void;
  notify: (msg: string, type?: 'success' | 'error') => void;
}

export const WorkspacePage: React.FC<WorkspacePageProps> = ({
  comfy,
  tunnels,
  onRefreshOverview,
  notify,
}) => {
  const [iframeKey, setIframeKey] = useState(0);
  const [busy, setBusy] = useState(false);
  const [channelPref, setChannelPref] = useState<'auto' | 'public' | 'colab'>('auto');

  const host = window.location.hostname;
  const isLocalBrowser = host === '127.0.0.1' || host === 'localhost';
  const isColabProxyBrowser =
    host.endsWith('.colab.dev') || host.endsWith('.googleusercontent.com');

  const colabUrl = tunnels?.comfy?.colab_proxy_url || null;
  const publicUrl = tunnels?.comfy?.public_url || null;
  const localUrl = isLocalBrowser ? tunnels?.local_comfy_url || null : null;

  let targetUrl: string | null = null;
  if (localUrl) {
    targetUrl = localUrl;
  } else if (channelPref === 'public') {
    targetUrl = publicUrl;
  } else if (channelPref === 'colab') {
    targetUrl = colabUrl;
  } else {
    // Auto mode: match the exact channel the user used to open the Hub to avoid cross-site cookie blocks!
    targetUrl = isColabProxyBrowser ? colabUrl || publicUrl : publicUrl || null;
  }

  const activeChannelType: 'local' | 'colab' | 'public' | null =
    targetUrl === localUrl && localUrl
      ? 'local'
      : targetUrl === publicUrl && publicUrl
      ? 'public'
      : targetUrl === colabUrl && colabUrl
      ? 'colab'
      : null;

  const handleStart = async () => {
    setBusy(true);
    try {
      await apiFetch('/api/comfy/start', {
        method: 'POST',
        body: JSON.stringify({}),
      });
      notify('正在启动 ComfyUI...');
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleStartComfyTunnel = async (
    provider: 'auto' | 'gradio' | 'cloudflare' | 'localhost_run' = 'auto',
    forceRestart = false
  ) => {
    setBusy(true);
    try {
      await apiFetch('/api/tunnels/start', {
        method: 'POST',
        body: JSON.stringify({ name: 'comfy', provider, force_restart: forceRestart }),
      });
      setChannelPref('public');
      notify(
        forceRestart
          ? '正在为 ComfyUI 重新申请新穿透域名...'
          : '正在为原生 ComfyUI 开启独立 HTTPS 穿透域名...'
      );
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleRestartComfy = async () => {
    setBusy(true);
    try {
      await apiFetch('/api/comfy/restart', { method: 'POST' });
      notify('正在重启 ComfyUI 以重载新模型与插件节点...');
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  if (comfy?.status !== 'running') {
    return (
      <div className="studio-card p-12 text-center max-w-xl mx-auto mt-12 space-y-4">
        <div className="w-12 h-12 rounded-2xl bg-indigo-500/20 border border-indigo-400/30 flex items-center justify-center text-indigo-400 mx-auto">
          <Play className="w-6 h-6" />
        </div>
        <h2 className="text-lg font-semibold text-white">原生 ComfyUI 节点画布尚未运行</h2>
        <p className="text-xs text-zinc-400 leading-relaxed">
          {comfy?.installed
            ? '启动后优先使用与你当前访问方式一致的直连或公网隧道通道。'
            : '当前实例尚未安装 ComfyUI，请先前往「控制台」执行一键部署。'}
        </p>
        {comfy?.installed && (
          <button
            type="button"
            disabled={busy || comfy.status === 'starting'}
            onClick={handleStart}
            className="studio-btn-primary"
          >
            <Play className="w-4 h-4" />
            <span>{comfy.status === 'starting' ? '正在启动 ComfyUI...' : '立即启动 ComfyUI 画布'}</span>
          </button>
        )}
      </div>
    );
  }

  if (!targetUrl) {
    return (
      <div className="studio-card p-10 text-center max-w-xl mx-auto mt-10 space-y-4">
        <div className="w-12 h-12 rounded-2xl bg-amber-500/20 border border-amber-400/30 flex items-center justify-center text-amber-400 mx-auto">
          <Globe className="w-6 h-6" />
        </div>
        <h2 className="text-lg font-semibold text-white">选择原生 ComfyUI 画布连接线路</h2>
        <p className="text-xs text-zinc-400 leading-relaxed">
          你当前正通过公网穿透链接访问管理台。为避免浏览器拦截跨站 Colab Cookie 导致工作流列表打不开，推荐开启画布专属公网隧道（首次进入输入同一 PIN 即可）。
        </p>
        <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
          <button
            type="button"
            disabled={busy || tunnels?.comfy?.status === 'starting'}
            onClick={() => handleStartComfyTunnel('gradio', true)}
            className="studio-btn-primary"
          >
            <Globe className="w-4 h-4" />
            <span>
              {tunnels?.comfy?.status === 'starting'
                ? '正在申请公网穿透域名...'
                : '开启国内直通隧道 (gradio.live · 推荐)'}
            </span>
          </button>

          <button
            type="button"
            disabled={busy || tunnels?.comfy?.status === 'starting'}
            onClick={() => handleStartComfyTunnel('cloudflare', true)}
            className="studio-btn-secondary"
          >
            <Globe className="w-4 h-4 text-indigo-400" />
            <span>Cloudflare 线路</span>
          </button>

          <button
            type="button"
            disabled={busy || tunnels?.comfy?.status === 'starting'}
            onClick={() => handleStartComfyTunnel('localhost_run', true)}
            className="studio-btn-secondary"
          >
            <Globe className="w-4 h-4 text-amber-400" />
            <span>SSH 备选线路</span>
          </button>

          {colabUrl && (
            <button
              type="button"
              onClick={() => setChannelPref('colab')}
              className="studio-btn-secondary border-emerald-500/30 text-emerald-300"
            >
              <Zap className="w-4 h-4" />
              <span>使用 Colab 官方代理通道</span>
            </button>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col h-[calc(100vh-118px)] studio-card overflow-hidden">
      <div className="px-4 py-2 bg-[#0d1018] border-b border-white/[0.08] flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="w-2 h-2 rounded-full bg-emerald-400" />
          <span className="font-medium text-zinc-200">原生 ComfyUI 画布</span>

          {!localUrl && (
            <div className="inline-flex rounded-lg bg-black/40 p-0.5 border border-white/[0.08]">
              {colabUrl && (
                <button
                  type="button"
                  onClick={() => setChannelPref('colab')}
                  className={`px-2 py-0.5 rounded-md text-[11px] transition-colors ${
                    activeChannelType === 'colab'
                      ? 'bg-emerald-600/80 text-white'
                      : 'text-zinc-400 hover:text-white'
                  }`}
                >
                  Colab直连
                </button>
              )}
              {publicUrl ? (
                <button
                  type="button"
                  onClick={() => setChannelPref('public')}
                  className={`px-2 py-0.5 rounded-md text-[11px] transition-colors ${
                    activeChannelType === 'public'
                      ? 'bg-indigo-600 text-white'
                      : 'text-zinc-400 hover:text-white'
                  }`}
                >
                  公网隧道 (
                  {tunnels?.comfy?.provider === 'gradio'
                    ? 'Gradio'
                    : tunnels?.comfy?.provider === 'localhost_run'
                    ? 'SSH'
                    : 'CF'}
                  )
                </button>
              ) : (
                <button
                  type="button"
                  disabled={busy || tunnels?.comfy?.status === 'starting'}
                  onClick={() => handleStartComfyTunnel('auto', false)}
                  className="px-2 py-0.5 rounded-md text-[11px] text-indigo-300 hover:text-white"
                >
                  {tunnels?.comfy?.status === 'starting' ? '申请隧道中...' : '+ 开启公网隧道'}
                </button>
              )}
            </div>
          )}

          {activeChannelType === 'public' && (
            <>
              <button
                type="button"
                disabled={busy}
                onClick={() => handleStartComfyTunnel('auto', true)}
                className="text-[11px] text-indigo-300 hover:text-indigo-200 underline"
                title="当前隧道加载慢或打不开时，一键更换新的公网域名"
              >
                换新域名
              </button>
              {tunnels?.comfy?.provider !== 'gradio' && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => handleStartComfyTunnel('gradio', true)}
                  className="text-[11px] text-emerald-300 hover:text-emerald-200 underline"
                  title="切换为国内免改规则即可直连的 *.gradio.live 穿透线路"
                >
                  切国内直通
                </button>
              )}
              {tunnels?.comfy?.provider !== 'cloudflare' && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => handleStartComfyTunnel('cloudflare', true)}
                  className="text-[11px] text-sky-300 hover:text-sky-200 underline"
                  title="切换为 Cloudflare (*.trycloudflare.com) 穿透线路"
                >
                  切CF线路
                </button>
              )}
              {tunnels?.comfy?.provider !== 'localhost_run' && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => handleStartComfyTunnel('localhost_run', true)}
                  className="text-[11px] text-amber-300 hover:text-amber-200 underline"
                  title="切换为 SSH (localhost.run) 穿透线路"
                >
                  切SSH线路
                </button>
              )}
            </>
          )}
        </div>

        <div className="flex items-center gap-2">
          <span className="hidden xl:inline-flex items-center gap-1 text-[11px] text-zinc-500 mr-1">
            <AlertCircle className="w-3.5 h-3.5" />
            若浏览器拦截内嵌 Cookie，请点右侧新标签页打开
          </span>
          <button
            type="button"
            onClick={() => setIframeKey((k) => k + 1)}
            className="studio-btn-secondary text-xs py-1 px-2.5"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>刷新画布</span>
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={handleRestartComfy}
            className="studio-btn-secondary text-xs py-1 px-2.5"
          >
            <RotateCw className="w-3.5 h-3.5 text-amber-400" />
            <span>重启重载节点</span>
          </button>
          <a
            href={targetUrl}
            target="_blank"
            rel="noreferrer"
            className="studio-btn-primary text-xs py-1 px-3"
          >
            <span>新标签页全屏打开</span>
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>
      </div>

      <iframe
        key={`${targetUrl}-${iframeKey}`}
        src={targetUrl}
        title="ComfyUI Native Workspace"
        className="w-full flex-1 border-0 bg-[#151515]"
        allow="clipboard-read; clipboard-write; fullscreen"
      />
    </div>
  );
};
