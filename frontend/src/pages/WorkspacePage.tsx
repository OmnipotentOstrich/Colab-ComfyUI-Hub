import React, { useState } from 'react';
import {
  Play,
  Globe,
  ExternalLink,
  RefreshCw,
  RotateCw,
  AlertCircle,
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

  const isLocalBrowser =
    window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost';

  const targetUrl =
    tunnels?.comfy?.public_url ||
    tunnels?.comfy?.colab_proxy_url ||
    (isLocalBrowser ? tunnels?.local_comfy_url : null);

  const handleStartBoth = async () => {
    setBusy(true);
    try {
      await apiFetch('/api/comfy/start', {
        method: 'POST',
        body: JSON.stringify({ open_tunnel: !isLocalBrowser }),
      });
      notify('正在启动 ComfyUI 与专属隧道...');
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleStartComfyTunnel = async () => {
    setBusy(true);
    try {
      await apiFetch('/api/tunnels/start', {
        method: 'POST',
        body: JSON.stringify({ name: 'comfy' }),
      });
      notify('正在为原生 ComfyUI 开启独立 HTTPS 穿透域名...');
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
            ? '点击下方按钮立即拉起 ComfyUI 服务及专属 Cloudflare 独立穿透隧道，随后即可在此页面无缝内嵌使用完整节点图。'
            : '当前实例尚未安装 ComfyUI，请先前往「控制台」执行一键部署。'}
        </p>
        {comfy?.installed && (
          <button
            type="button"
            disabled={busy || comfy.status === 'starting'}
            onClick={handleStartBoth}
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
      <div className="studio-card p-12 text-center max-w-xl mx-auto mt-12 space-y-4">
        <div className="w-12 h-12 rounded-2xl bg-amber-500/20 border border-amber-400/30 flex items-center justify-center text-amber-400 mx-auto">
          <Globe className="w-6 h-6" />
        </div>
        <h2 className="text-lg font-semibold text-white">需要开启 ComfyUI 专属 Cloudflare 隧道</h2>
        <p className="text-xs text-zinc-400 leading-relaxed">
          你当前正通过公网 HTTPS 访问管理台，为保证第三方节点资源路径与 WebSocket 100% 正常，请开启 ComfyUI 独立 HTTPS 隧道。
        </p>
        <button
          type="button"
          disabled={busy || tunnels?.comfy?.status === 'starting'}
          onClick={handleStartComfyTunnel}
          className="studio-btn-primary"
        >
          <Globe className="w-4 h-4" />
          <span>
            {tunnels?.comfy?.status === 'starting'
              ? '正在申请 Cloudflare 隧道域名...'
              : '开启 ComfyUI 专属穿透隧道'}
          </span>
        </button>
      </div>
    );
  }

  return (
    <div className="flex flex-col h-[calc(100vh-118px)] studio-card overflow-hidden">
      <div className="px-4 py-2 bg-[#0d1018] border-b border-white/[0.08] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs">
          <span className="w-2 h-2 rounded-full bg-emerald-400" />
          <span className="font-medium text-zinc-200">原生 ComfyUI 节点工作区</span>
          <span className="font-mono text-zinc-500 hidden sm:inline">({targetUrl})</span>
        </div>

        <div className="flex items-center gap-2">
          <span className="hidden lg:inline-flex items-center gap-1 text-[11px] text-zinc-500 mr-2">
            <AlertCircle className="w-3.5 h-3.5" />
            若刚开启新隧道出现连接提示，点右侧「刷新画布」即可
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
