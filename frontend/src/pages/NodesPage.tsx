import React, { useEffect, useState } from 'react';
import {
  Puzzle,
  GitBranch,
  Download,
  Wrench,
  RefreshCw,
  Trash2,
  CheckCircle2,
  Power,
  ExternalLink,
} from 'lucide-react';
import { CustomNodePreset, InstalledCustomNode, LogEntry } from '../types';
import { apiFetch } from '../services/api';
import { LogTerminal } from '../components/LogTerminal';

interface NodesPageProps {
  logs: LogEntry[];
  onClearLogs: () => void;
  notify: (msg: string, type?: 'success' | 'error') => void;
}

export const NodesPage: React.FC<NodesPageProps> = ({ logs, onClearLogs, notify }) => {
  const [presets, setPresets] = useState<CustomNodePreset[]>([]);
  const [installed, setInstalled] = useState<InstalledCustomNode[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [gitUrl, setGitUrl] = useState('');
  const [loading, setLoading] = useState(false);

  const loadNodes = async () => {
    try {
      const res = await apiFetch<{
        installed: InstalledCustomNode[];
        presets: CustomNodePreset[];
      }>('/api/nodes');
      setInstalled(res.installed);
      setPresets(res.presets);
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  useEffect(() => {
    loadNodes();
    const timer = window.setInterval(loadNodes, 4000);
    return () => window.clearInterval(timer);
  }, []);

  const handleGitInstall = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!gitUrl.trim()) return;
    setLoading(true);
    try {
      await apiFetch('/api/nodes/install', {
        method: 'POST',
        body: JSON.stringify({ repo_url: gitUrl.trim() }),
      });
      setGitUrl('');
      notify('已开始克隆插件并自动安装依赖，请留意下方终端日志');
      loadNodes();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setLoading(false);
    }
  };

  const handleBatchInstall = async (ids: string[]) => {
    if (!ids.length) return;
    setLoading(true);
    try {
      const res = await apiFetch<{ queued: string[] }>('/api/nodes/batch-install', {
        method: 'POST',
        body: JSON.stringify({ preset_ids: ids }),
      });
      setSelectedIds([]);
      notify(
        res.queued.length
          ? `已加入后台安装队列: ${res.queued.join(', ')}`
          : '所选插件均已安装'
      );
      loadNodes();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setLoading(false);
    }
  };

  const handleRepairAll = async (folderName?: string) => {
    try {
      await apiFetch('/api/nodes/repair', {
        method: 'POST',
        body: JSON.stringify({ folder_name: folderName || null }),
      });
      notify('已在后台启动 Python 依赖扫描与自动补装');
      loadNodes();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleNodeAction = async (
    action: 'update' | 'toggle' | 'uninstall',
    folderName: string
  ) => {
    try {
      await apiFetch(`/api/nodes/${action}`, {
        method: 'POST',
        body: JSON.stringify({ folder_name: folderName }),
      });
      notify(
        action === 'update'
          ? `正在更新 ${folderName}...`
          : action === 'toggle'
          ? '插件启用状态已切换（重启 ComfyUI 后生效）'
          : `已卸载 ${folderName}`
      );
      loadNodes();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const selectAllRecommended = () => {
    const rec = presets.filter((p) => p.recommended && !p.installed).map((p) => p.id);
    setSelectedIds(rec);
  };

  return (
    <div className="space-y-6">
      {/* Top Action Bar: Git URL Clone & Dependency Repair */}
      <div className="studio-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Puzzle className="w-4 h-4 text-indigo-400" />
            <h2 className="text-base font-semibold text-white">Custom Nodes 自定义节点管家</h2>
          </div>

          <button
            type="button"
            onClick={() => handleRepairAll()}
            className="studio-btn-secondary text-xs py-1.5"
          >
            <Wrench className="w-3.5 h-3.5 text-amber-400" />
            <span>全量扫描并修复已装插件依赖</span>
          </button>
        </div>

        <form onSubmit={handleGitInstall} className="flex flex-col sm:flex-row gap-3">
          <div className="relative flex-1">
            <GitBranch className="w-4 h-4 text-zinc-500 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="url"
              required
              value={gitUrl}
              onChange={(e) => setGitUrl(e.target.value)}
              placeholder="输入任意 ComfyUI 插件 GitHub 仓库地址 (https://github.com/...) 自动克隆并补齐 pip 依赖"
              className="studio-input w-full pl-9 font-mono text-xs"
            />
          </div>
          <button type="submit" disabled={loading} className="studio-btn-primary shrink-0">
            <Download className="w-4 h-4" />
            <span>克隆并安装依赖</span>
          </button>
        </form>
      </div>

      {/* Curated Presets */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-white">精选高频必备节点库</h3>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={selectAllRecommended}
              className="studio-btn-secondary text-xs py-1.5"
            >
              勾选推荐必备包
            </button>
            {selectedIds.length > 0 && (
              <button
                type="button"
                disabled={loading}
                onClick={() => handleBatchInstall(selectedIds)}
                className="studio-btn-primary text-xs py-1.5"
              >
                <Download className="w-3.5 h-3.5" />
                <span>一键安装已选 ({selectedIds.length})</span>
              </button>
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {presets.map((node) => {
            const checked = selectedIds.includes(node.id);
            return (
              <div
                key={node.id}
                className={`studio-card p-4 flex flex-col justify-between space-y-3 transition-colors ${
                  checked ? 'border-indigo-500/50 bg-indigo-500/10' : ''
                }`}
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <label className="flex items-start gap-2.5 cursor-pointer">
                      {!node.installed && (
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleSelect(node.id)}
                          className="mt-1 rounded border-white/20 bg-black/40 text-indigo-500"
                        />
                      )}
                      <span className="text-sm font-semibold text-white leading-snug">
                        {node.name}
                      </span>
                    </label>
                    <a
                      href={node.repo_url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-zinc-500 hover:text-zinc-300 shrink-0"
                    >
                      <ExternalLink className="w-3.5 h-3.5" />
                    </a>
                  </div>

                  <div className="flex flex-wrap gap-1.5 mt-2">
                    {node.tags.map((tag) => (
                      <span
                        key={tag}
                        className="text-[10px] px-2 py-0.5 rounded bg-white/[0.06] text-zinc-300"
                      >
                        {tag}
                      </span>
                    ))}
                  </div>
                  <p className="text-xs text-zinc-400 mt-2 leading-relaxed">{node.description}</p>
                </div>

                <div className="pt-2.5 border-t border-white/[0.07] flex items-center justify-between">
                  {node.busy_action ? (
                    <span className="text-xs text-amber-300 animate-pulse">
                      正在{node.busy_action === 'installing' ? '安装' : '处理'}...
                    </span>
                  ) : node.installed ? (
                    <span className="inline-flex items-center gap-1 text-xs text-emerald-400 font-medium">
                      <CheckCircle2 className="w-3.5 h-3.5" /> 已安装
                    </span>
                  ) : (
                    <span className="text-[11px] font-mono text-zinc-500">{node.folder_name}</span>
                  )}

                  {!node.installed && !node.busy_action && (
                    <button
                      type="button"
                      onClick={() => handleBatchInstall([node.id])}
                      className="studio-btn-secondary text-xs py-1"
                    >
                      安装
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Installed Nodes Table */}
      <div className="studio-card p-5 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-white">
            已安装插件目录 ({installed.length})
          </h3>
          <button
            type="button"
            onClick={loadNodes}
            className="text-xs text-zinc-400 hover:text-white inline-flex items-center gap-1"
          >
            <RefreshCw className="w-3.5 h-3.5" /> 刷新
          </button>
        </div>

        {installed.length === 0 ? (
          <div className="text-xs text-zinc-500 py-6 text-center">
            custom_nodes 目录为空，请先部署 ComfyUI 或从上方一键安装推荐插件
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-white/[0.08] text-zinc-400">
                  <th className="py-2 pr-4">目录名称</th>
                  <th className="py-2 pr-4">版本 Commit</th>
                  <th className="py-2 pr-4">状态</th>
                  <th className="py-2 text-right">管理操作</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.05]">
                {installed.map((item) => (
                  <tr key={item.folder_name} className="hover:bg-white/[0.02]">
                    <td className="py-2.5 pr-4 font-mono text-zinc-200">{item.base_name}</td>
                    <td className="py-2.5 pr-4 font-mono text-zinc-400">{item.commit || '--'}</td>
                    <td className="py-2.5 pr-4">
                      {item.busy_action ? (
                        <span className="px-2 py-0.5 rounded bg-amber-500/15 text-amber-300">
                          {item.busy_action}...
                        </span>
                      ) : item.enabled ? (
                        <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300">
                          已启用
                        </span>
                      ) : (
                        <span className="px-2 py-0.5 rounded bg-zinc-700/40 text-zinc-400">
                          已禁用 (.disabled)
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 text-right space-x-2.5">
                      <button
                        type="button"
                        onClick={() => handleNodeAction('toggle', item.folder_name)}
                        className="inline-flex items-center gap-1 text-zinc-300 hover:text-white"
                      >
                        <Power className="w-3.5 h-3.5" />
                        <span>{item.enabled ? '禁用' : '启用'}</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => handleNodeAction('update', item.folder_name)}
                        className="inline-flex items-center gap-1 text-indigo-400 hover:text-indigo-300"
                      >
                        <RefreshCw className="w-3.5 h-3.5" />
                        <span>更新</span>
                      </button>
                      {item.has_requirements && (
                        <button
                          type="button"
                          onClick={() => handleRepairAll(item.folder_name)}
                          className="inline-flex items-center gap-1 text-amber-400 hover:text-amber-300"
                        >
                          <Wrench className="w-3.5 h-3.5" />
                          <span>修依赖</span>
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => handleNodeAction('uninstall', item.folder_name)}
                        className="inline-flex items-center gap-1 text-rose-400 hover:text-rose-300"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        <span>卸载</span>
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Node Installation Terminal Log */}
      <LogTerminal logs={logs} onClear={onClearLogs} maxHeightClass="h-56" defaultSource="nodes" />
    </div>
  );
};
