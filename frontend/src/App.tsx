import React, { useCallback, useEffect, useState } from 'react';
import {
  LayoutDashboard,
  Sparkles,
  Database,
  Puzzle,
  Workflow,
  Images,
  LogOut,
  Bot,
} from 'lucide-react';
import {
  ComfyStatus,
  DownloadTask,
  HubSettings,
  LogEntry,
  NavTab,
  QwenState,
  StudioJob,
  SystemTelemetry,
  TunnelsState,
} from './types';
import {
  apiFetch,
  createRealtimeSocket,
  registerUnauthorizedHandler,
  setStoredToken,
} from './services/api';
import { LockScreen } from './components/LockScreen';
import { TopTelemetryBar } from './components/TopTelemetryBar';
import { DashboardPage } from './pages/DashboardPage';
import { QuickStudioPage } from './pages/QuickStudioPage';
import { ModelHubPage } from './pages/ModelHubPage';
import { NodesPage } from './pages/NodesPage';
import { WorkspacePage } from './pages/WorkspacePage';
import { GalleryPage } from './pages/GalleryPage';
import { QwenChatPage } from './pages/QwenChatPage';

export const App: React.FC = () => {
  const [authChecking, setAuthChecking] = useState(true);
  const [authEnabled, setAuthEnabled] = useState(false);
  const [authenticated, setAuthenticated] = useState(false);

  const [activeTab, setActiveTab] = useState<NavTab>('dashboard');
  const [workspaceVisited, setWorkspaceVisited] = useState(false);
  const [telemetry, setTelemetry] = useState<SystemTelemetry | null>(null);
  const [comfy, setComfy] = useState<ComfyStatus | null>(null);
  const [qwen, setQwen] = useState<QwenState | null>(null);
  const [tunnels, setTunnels] = useState<TunnelsState | null>(null);
  const [settings, setSettings] = useState<HubSettings | null>(null);
  const [downloads, setDownloads] = useState<DownloadTask[]>([]);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [latestJobEvent, setLatestJobEvent] = useState<StudioJob | null>(null);
  const [incomingStudioPrompt, setIncomingStudioPrompt] = useState<string | null>(null);
  const [busyTopAction, setBusyTopAction] = useState(false);

  const [toast, setToast] = useState<{ msg: string; type: 'success' | 'error' } | null>(null);

  const notify = useCallback((msg: string, type: 'success' | 'error' = 'success') => {
    setToast({ msg, type });
    window.setTimeout(() => {
      setToast((cur) => (cur?.msg === msg ? null : cur));
    }, 3600);
  }, []);

  const checkAuth = useCallback(async () => {
    try {
      const res = await apiFetch<{ auth_enabled: boolean; authenticated: boolean }>(
        '/api/auth/status'
      );
      setAuthEnabled(res.auth_enabled);
      setAuthenticated(res.authenticated);
    } catch {
      setAuthenticated(false);
    } finally {
      setAuthChecking(false);
    }
  }, []);

  const fetchOverview = useCallback(async () => {
    try {
      const [ov, lg] = await Promise.all([
        apiFetch<{
          telemetry: SystemTelemetry;
          comfy: ComfyStatus;
          qwen?: QwenState;
          tunnels: TunnelsState;
          settings: HubSettings;
          downloads: DownloadTask[];
        }>('/api/overview'),
        apiFetch<{ logs: LogEntry[] }>('/api/comfy/logs?limit=400'),
      ]);
      setTelemetry(ov.telemetry);
      setComfy(ov.comfy);
      if (ov.qwen) setQwen(ov.qwen);
      setTunnels(ov.tunnels);
      setSettings(ov.settings);
      setDownloads(ov.downloads);
      setLogs(lg.logs);
    } catch {
      // handled by 401 handler if unauthorized
    }
  }, []);

  useEffect(() => {
    if (activeTab === 'workspace') {
      setWorkspaceVisited(true);
    }
  }, [activeTab]);

  useEffect(() => {
    registerUnauthorizedHandler(() => {
      setAuthenticated(false);
    });
    checkAuth();
  }, [checkAuth]);

  useEffect(() => {
    if (!authenticated) return;
    fetchOverview();

    const disposeWs = createRealtimeSocket((msg) => {
      if (msg.type === 'tick') {
        setTelemetry(msg.telemetry);
        setComfy(msg.comfy);
        if (msg.qwen) setQwen(msg.qwen);
        setTunnels(msg.tunnels);
        setDownloads(msg.downloads);
      } else if (msg.type === 'log' && msg.entry) {
        setLogs((prev) => {
          const next = [...prev, msg.entry];
          return next.length > 1200 ? next.slice(next.length - 1200) : next;
        });
      } else if (msg.type === 'studio_job' && msg.job) {
        setLatestJobEvent(msg.job);
      }
    });

    return () => disposeWs();
  }, [authenticated, fetchOverview]);

  const handleClearLogs = async () => {
    await apiFetch('/api/comfy/logs/clear', { method: 'POST' });
    setLogs([]);
  };

  const handleQuickProcess = async (action: 'start' | 'stop' | 'restart') => {
    setBusyTopAction(true);
    try {
      await apiFetch(`/api/comfy/${action}`, {
        method: 'POST',
        body: action === 'start' ? JSON.stringify({}) : undefined,
      });
      notify(
        action === 'start'
          ? 'ComfyUI 正在启动...'
          : action === 'restart'
          ? 'ComfyUI 正在重启...'
          : 'ComfyUI 已停止'
      );
      fetchOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusyTopAction(false);
    }
  };

  const handleUnloadQwenTop = async () => {
    try {
      await apiFetch('/api/qwen/unload', { method: 'POST' });
      notify('已从 GPU 显存卸载 Qwen 模型');
      fetchOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleLogout = async () => {
    await apiFetch('/api/auth/logout', { method: 'POST' });
    setStoredToken('');
    setAuthenticated(false);
  };

  if (authChecking) {
    return (
      <div className="min-h-screen bg-[#090b10] flex items-center justify-center text-zinc-400 text-sm">
        正在连接 Colab ComfyUI Hub...
      </div>
    );
  }

  if (authEnabled && !authenticated) {
    return (
      <LockScreen
        onUnlocked={() => {
          setAuthenticated(true);
        }}
      />
    );
  }

  const navItems: Array<{ id: NavTab; label: string; sub: string; icon: React.ReactNode }> = [
    {
      id: 'dashboard',
      label: '控制台与隧道',
      sub: '部署 / 进程 / 日志',
      icon: <LayoutDashboard className="w-4 h-4" />,
    },
    {
      id: 'qwen',
      label: 'Qwen 对话与部署',
      sub: '独立大模型 / 微调HF',
      icon: <Bot className="w-4 h-4" />,
    },
    {
      id: 'studio',
      label: '简化快捷生图',
      sub: '免节点图 / JSON解析',
      icon: <Sparkles className="w-4 h-4" />,
    },
    {
      id: 'models',
      label: '模型下载中心',
      sub: 'aria2c / HF / Civitai',
      icon: <Database className="w-4 h-4" />,
    },
    {
      id: 'nodes',
      label: '插件节点管理',
      sub: 'Custom Nodes / 依赖',
      icon: <Puzzle className="w-4 h-4" />,
    },
    {
      id: 'workspace',
      label: '原生节点画布',
      sub: '内嵌 ComfyUI',
      icon: <Workflow className="w-4 h-4" />,
    },
    {
      id: 'gallery',
      label: '图库与空间清理',
      sub: '作品打包 / 防爆盘',
      icon: <Images className="w-4 h-4" />,
    },
  ];

  return (
    <div className="min-h-screen bg-[#090b10] text-zinc-100 flex flex-col lg:flex-row">
      {/* Sidebar Navigation */}
      <aside className="lg:w-60 shrink-0 bg-[#0d1018] border-b lg:border-b-0 lg:border-r border-white/[0.08] flex flex-col justify-between">
        <div>
          <div className="px-5 py-4 border-b border-white/[0.07] flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center text-white shadow-md shadow-indigo-950">
              <Sparkles className="w-4 h-4" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-white">Colab ComfyHub</div>
              <div className="text-[11px] text-zinc-400">
                {telemetry?.is_colab ? 'Google Colab 云端实例' : '本地调试实例'}
              </div>
            </div>
          </div>

          <nav className="p-2.5 flex lg:flex-col gap-1 overflow-x-auto">
            {navItems.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`flex items-center gap-3 px-3 py-2.5 rounded-xl text-left transition-all shrink-0 lg:w-full ${
                    active
                      ? 'bg-indigo-600/20 border border-indigo-500/40 text-white shadow-sm'
                      : 'text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.04] border border-transparent'
                  }`}
                >
                  <span className={active ? 'text-indigo-400' : 'text-zinc-400'}>{item.icon}</span>
                  <div>
                    <div className="text-xs font-semibold">{item.label}</div>
                    <div className="hidden lg:block text-[10px] text-zinc-500">{item.sub}</div>
                  </div>
                </button>
              );
            })}
          </nav>
        </div>

        {authEnabled && (
          <div className="hidden lg:block p-3 border-t border-white/[0.07]">
            <button
              type="button"
              onClick={handleLogout}
              className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-lg text-xs text-zinc-400 hover:text-white hover:bg-white/[0.05] transition-colors"
            >
              <LogOut className="w-3.5 h-3.5" />
              <span>锁定工作台</span>
            </button>
          </div>
        )}
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        <TopTelemetryBar
          telemetry={telemetry}
          comfy={comfy}
          qwen={qwen}
          tunnels={tunnels}
          downloads={downloads}
          onStartComfy={() => handleQuickProcess('start')}
          onStopComfy={() => handleQuickProcess('stop')}
          onRestartComfy={() => handleQuickProcess('restart')}
          onUnloadQwen={handleUnloadQwenTop}
          onNavigate={setActiveTab}
          busyAction={busyTopAction}
        />

        <main className={activeTab === 'workspace' ? 'p-2.5 flex-1' : 'p-4 sm:p-6 flex-1 max-w-[1600px] w-full mx-auto'}>
          {activeTab === 'dashboard' && (
            <DashboardPage
              telemetry={telemetry}
              comfy={comfy}
              tunnels={tunnels}
              settings={settings}
              logs={logs}
              onRefreshOverview={fetchOverview}
              onClearLogs={handleClearLogs}
              onNavigate={setActiveTab}
              notify={notify}
            />
          )}
          {activeTab === 'qwen' && (
            <QwenChatPage
              liveQwenState={qwen}
              logs={logs}
              onClearLogs={handleClearLogs}
              onSendPromptToStudio={(promptText) => {
                setIncomingStudioPrompt(promptText);
                setActiveTab('studio');
              }}
              onRefreshOverview={fetchOverview}
              notify={notify}
            />
          )}
          {activeTab === 'studio' && (
            <QuickStudioPage
              comfy={comfy}
              latestJobEvent={latestJobEvent}
              onActiveJobChange={setLatestJobEvent}
              incomingPrompt={incomingStudioPrompt}
              onConsumeIncomingPrompt={() => setIncomingStudioPrompt(null)}
              notify={notify}
            />
          )}
          {activeTab === 'models' && (
            <ModelHubPage
              settings={settings}
              liveTasks={downloads}
              onRefreshOverview={fetchOverview}
              notify={notify}
            />
          )}
          {activeTab === 'nodes' && (
            <NodesPage logs={logs} onClearLogs={handleClearLogs} notify={notify} />
          )}
          {(workspaceVisited || activeTab === 'workspace') && (
            <div className={activeTab === 'workspace' ? 'block' : 'hidden'}>
              <WorkspacePage
                comfy={comfy}
                tunnels={tunnels}
                onRefreshOverview={fetchOverview}
                notify={notify}
              />
            </div>
          )}
          {activeTab === 'gallery' && (
            <GalleryPage onRefreshOverview={fetchOverview} notify={notify} />
          )}
        </main>
      </div>

      {/* Floating Toast Notification */}
      {toast && (
        <div
          className={`fixed bottom-5 right-5 z-50 px-4 py-2.5 rounded-xl shadow-2xl border text-xs font-medium backdrop-blur-md transition-all ${
            toast.type === 'error'
              ? 'bg-rose-950/90 border-rose-500/40 text-rose-200'
              : 'bg-[#141926]/95 border-indigo-500/40 text-zinc-100'
          }`}
        >
          {toast.msg}
        </div>
      )}
    </div>
  );
};
