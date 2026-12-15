import React, { useEffect, useRef, useState } from 'react';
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
  FolderUp,
  FileArchive,
  Cloud,
  RotateCw,
  HardDriveUpload,
} from 'lucide-react';
import {
  CustomNodePreset,
  GdriveNodesSyncInfo,
  InstalledCustomNode,
  LogEntry,
} from '../types';
import { apiFetch } from '../services/api';
import { LogTerminal } from '../components/LogTerminal';

interface NodesPageProps {
  logs: LogEntry[];
  onClearLogs: () => void;
  notify: (msg: string, type?: 'success' | 'error') => void;
}

const IGNORED_CLIENT_DIRS = new Set(['.git', '__pycache__', 'node_modules', '.venv', 'venv', '__MACOSX']);

export const NodesPage: React.FC<NodesPageProps> = ({ logs, onClearLogs, notify }) => {
  const [presets, setPresets] = useState<CustomNodePreset[]>([]);
  const [installed, setInstalled] = useState<InstalledCustomNode[]>([]);
  const [gdriveSync, setGdriveSync] = useState<GdriveNodesSyncInfo | null>(null);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [gitUrl, setGitUrl] = useState('');
  const [loading, setLoading] = useState(false);

  // Local Custom Node upload state
  const [customNodeName, setCustomNodeName] = useState('');
  const [overwriteLocal, setOverwriteLocal] = useState(true);
  const [autoDepsLocal, setAutoDepsLocal] = useState(true);
  const [uploadingLocal, setUploadingLocal] = useState(false);

  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const zipInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (folderInputRef.current) {
      folderInputRef.current.setAttribute('webkitdirectory', '');
      folderInputRef.current.setAttribute('directory', '');
    }
  }, []);

  const loadNodes = async () => {
    try {
      const res = await apiFetch<{
        installed: InstalledCustomNode[];
        presets: CustomNodePreset[];
        gdrive_sync?: GdriveNodesSyncInfo;
      }>('/api/nodes');
      setInstalled(res.installed);
      setPresets(res.presets);
      if (res.gdrive_sync) setGdriveSync(res.gdrive_sync);
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  useEffect(() => {
    loadNodes();
    const timer = window.setInterval(loadNodes, 4000);
    return () => window.clearInterval(timer);
  }, []);

  const handleUploadZip = async (file: File) => {
    setUploadingLocal(true);
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('folder_name', customNodeName.trim());
      fd.append('overwrite', String(overwriteLocal));
      fd.append('auto_install_deps', String(autoDepsLocal));

      const res = await apiFetch<{ folder_name: string; backed_up: boolean }>(
        '/api/nodes/upload-zip',
        {
          method: 'POST',
          body: fd,
        }
      );
      setCustomNodeName('');
      notify(
        `本地节点 ${res.folder_name} 已安装${
          res.backed_up ? '并自动备份至 Google Drive' : ''
        }！重启 ComfyUI 后生效`
      );
      loadNodes();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setUploadingLocal(false);
      if (zipInputRef.current) zipInputRef.current.value = '';
    }
  };

  const handleUploadFolder = async (fileList: FileList) => {
    const validFiles: Array<{ file: File; relPath: string }> = [];
    for (let i = 0; i < fileList.length; i++) {
      const f = fileList[i];
      const rel = ((f as any).webkitRelativePath || f.name).replace(/\\/g, '/');
      const parts = rel.split('/');
      if (parts.some((p: string) => IGNORED_CLIENT_DIRS.has(p))) continue;
      if (f.name.endsWith('.pyc') || f.name === '.DS_Store' || f.name === 'Thumbs.db') continue;
      validFiles.push({ file: f, relPath: rel });
    }

    if (validFiles.length === 0) {
      notify('所选文件夹内没有有效的节点代码文件', 'error');
      return;
    }

    setUploadingLocal(true);
    try {
      const fd = new FormData();
      const relPaths: string[] = [];
      validFiles.forEach(({ file, relPath }) => {
        fd.append('files', file);
        relPaths.push(relPath);
      });
      fd.append('rel_paths_json', JSON.stringify(relPaths));
      fd.append('folder_name', customNodeName.trim());
      fd.append('overwrite', String(overwriteLocal));
      fd.append('auto_install_deps', String(autoDepsLocal));

      const res = await apiFetch<{
        folder_name: string;
        file_count: number;
        backed_up: boolean;
      }>('/api/nodes/upload-folder', {
        method: 'POST',
        body: fd,
      });
      setCustomNodeName('');
      notify(
        `本地节点文件夹 ${res.folder_name} (${res.file_count} 个文件) 已上传${
          res.backed_up ? '并同步备份到云盘' : ''
        }！`
      );
      loadNodes();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setUploadingLocal(false);
      if (folderInputRef.current) folderInputRef.current.value = '';
    }
  };

  const handleToggleGdriveAutoSync = async (nextVal: boolean) => {
    try {
      await apiFetch('/api/settings', {
        method: 'PUT',
        body: JSON.stringify({ enable_gdrive_nodes: nextVal }),
      });
      if (nextVal) {
        await apiFetch('/api/nodes/gdrive-sync', { method: 'POST' });
      }
      notify(nextVal ? '已开启插件云盘记忆，当前已装节点均已同步备份' : '已关闭插件云盘自动恢复');
      loadNodes();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleManualSyncToGdrive = async () => {
    setLoading(true);
    try {
      const res = await apiFetch<{ git_count: number; local_count: number }>(
        '/api/nodes/gdrive-sync',
        { method: 'POST' }
      );
      notify(
        `已同步至 Google Drive：记录 ${res.git_count} 个 Git 插件，打包备份 ${res.local_count} 个本地节点`
      );
      loadNodes();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setLoading(false);
    }
  };

  const handleRestoreFromGdrive = async () => {
    setLoading(true);
    try {
      await apiFetch('/api/nodes/gdrive-restore', { method: 'POST' });
      notify('已在后台开始从 Google Drive 恢复所有插件与本地节点，请查看下方日志');
      loadNodes();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setLoading(false);
    }
  };

  const handleRestartComfy = async () => {
    setLoading(true);
    try {
      await apiFetch('/api/comfy/restart', { method: 'POST' });
      notify('正在重启 ComfyUI 以加载新安装的自定义节点...');
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setLoading(false);
    }
  };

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
      {/* Top Grid: Local Custom Node Uploader + Git Clone & Cloud Auto-Restore */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Card A: Upload Local Custom Node (Folder or ZIP) */}
        <div className="lg:col-span-6 studio-card p-5 space-y-4 border-indigo-500/25">
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="w-9 h-9 rounded-lg bg-indigo-500/20 border border-indigo-400/30 flex items-center justify-center text-indigo-400">
                <HardDriveUpload className="w-4 h-4" />
              </div>
              <div>
                <h2 className="text-base font-semibold text-white">上传安装本地自定义节点</h2>
                <p className="text-xs text-zinc-400">
                  无需先传 GitHub，直接从电脑选择节点文件夹或 <span className="font-mono">.zip</span> 包安装至{' '}
                  <span className="font-mono text-zinc-300">custom_nodes/</span>
                </p>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <button
              type="button"
              disabled={uploadingLocal}
              onClick={() => folderInputRef.current?.click()}
              className="studio-btn-primary py-3 flex-col gap-1 h-auto"
            >
              <div className="flex items-center gap-2">
                <FolderUp className="w-4 h-4" />
                <span>{uploadingLocal ? '正在上传安装...' : '选择本地节点文件夹上传'}</span>
              </div>
              <span className="text-[11px] text-indigo-200/80 font-normal">
                自动过滤 .git / __pycache__，保留目录结构
              </span>
            </button>

            <button
              type="button"
              disabled={uploadingLocal}
              onClick={() => zipInputRef.current?.click()}
              className="studio-btn-secondary py-3 flex-col gap-1 h-auto border-white/[0.14]"
            >
              <div className="flex items-center gap-2 text-zinc-100">
                <FileArchive className="w-4 h-4 text-amber-400" />
                <span>{uploadingLocal ? '正在解压安装...' : '上传本地节点 .zip 压缩包'}</span>
              </div>
              <span className="text-[11px] text-zinc-400 font-normal">
                智能识别顶层目录，一键解压至 custom_nodes
              </span>
            </button>

            <input
              ref={folderInputRef}
              type="file"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files && e.target.files.length > 0) {
                  handleUploadFolder(e.target.files);
                }
              }}
            />
            <input
              ref={zipInputRef}
              type="file"
              accept=".zip,application/zip"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleUploadZip(f);
              }}
            />
          </div>

          <div className="space-y-2.5 pt-1">
            <input
              type="text"
              value={customNodeName}
              onChange={(e) => setCustomNodeName(e.target.value)}
              placeholder="可选指定目标目录名 (留空则自动沿用本地文件夹或压缩包名称)"
              className="studio-input w-full text-xs font-mono"
            />
            <div className="flex flex-wrap items-center gap-4 text-xs text-zinc-300">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={overwriteLocal}
                  onChange={(e) => setOverwriteLocal(e.target.checked)}
                  className="rounded border-white/20 bg-black/40 text-indigo-500"
                />
                <span>覆盖更新同名节点（适合本地开发反复调试）</span>
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoDepsLocal}
                  onChange={(e) => setAutoDepsLocal(e.target.checked)}
                  className="rounded border-white/20 bg-black/40 text-indigo-500"
                />
                <span>自动安装 requirements.txt 依赖</span>
              </label>
            </div>
          </div>
        </div>

        {/* Card B: Git URL Clone + Google Drive Memory & Auto-Restore */}
        <div className="lg:col-span-6 studio-card p-5 flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Puzzle className="w-4 h-4 text-indigo-400" />
                <h2 className="text-base font-semibold text-white">GitHub 仓库克隆 & 依赖工具</h2>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleRepairAll()}
                  className="studio-btn-secondary text-xs py-1 px-2.5"
                >
                  <Wrench className="w-3.5 h-3.5 text-amber-400" />
                  <span>全量修依赖</span>
                </button>
                <button
                  type="button"
                  disabled={loading}
                  onClick={handleRestartComfy}
                  className="studio-btn-secondary text-xs py-1 px-2.5"
                >
                  <RotateCw className="w-3.5 h-3.5 text-emerald-400" />
                  <span>重启加载新节点</span>
                </button>
              </div>
            </div>

            <form onSubmit={handleGitInstall} className="flex flex-col sm:flex-row gap-2.5">
              <div className="relative flex-1">
                <GitBranch className="w-4 h-4 text-zinc-500 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="url"
                  required
                  value={gitUrl}
                  onChange={(e) => setGitUrl(e.target.value)}
                  placeholder="https://github.com/作者/插件仓库.git"
                  className="studio-input w-full pl-9 font-mono text-xs"
                />
              </div>
              <button type="submit" disabled={loading} className="studio-btn-primary shrink-0 text-xs">
                <Download className="w-3.5 h-3.5" />
                <span>克隆并装依赖</span>
              </button>
            </form>
          </div>

          {/* Google Drive Custom Nodes Memory & Auto-Restore Subcard */}
          <div className="bg-[#0b0e16] border border-white/[0.08] rounded-xl p-3.5 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label className="inline-flex items-center gap-2 text-xs font-semibold text-zinc-100 cursor-pointer">
                <input
                  type="checkbox"
                  disabled={!gdriveSync?.available}
                  checked={gdriveSync?.enabled ?? false}
                  onChange={(e) => handleToggleGdriveAutoSync(e.target.checked)}
                  className="rounded border-white/20 bg-black/40 text-emerald-500"
                />
                <Cloud className="w-4 h-4 text-emerald-400" />
                <span>Google Drive 云盘记忆与开机自动恢复插件</span>
              </label>

              {gdriveSync?.available && (
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={loading}
                    onClick={handleManualSyncToGdrive}
                    className="text-[11px] px-2 py-1 rounded bg-white/[0.06] hover:bg-white/[0.12] text-zinc-200"
                  >
                    立即备份至云盘
                  </button>
                  <button
                    type="button"
                    disabled={loading}
                    onClick={handleRestoreFromGdrive}
                    className="text-[11px] px-2 py-1 rounded bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300"
                  >
                    从云盘恢复插件
                  </button>
                </div>
              )}
            </div>

            <p className="text-[11px] text-zinc-400 leading-relaxed">
              {gdriveSync?.available ? (
                <>
                  云盘当前已记忆 <strong className="text-zinc-200">{gdriveSync.git_count}</strong> 个 Git 插件与{' '}
                  <strong className="text-emerald-300">{gdriveSync.local_zip_count}</strong> 个本地上传的自定义节点镜像包（存放于{' '}
                  <span className="font-mono">custom_nodes_backup/</span>），下次新开 Colab 实例部署时将自动还原并安装依赖。
                </>
              ) : (
                '当前未挂载 Google Drive；挂载云盘后可自动备份你上传的本地节点与已装插件清单，下次开机免重新上传。'
              )}
            </p>
          </div>
        </div>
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
            已安装自定义节点目录 ({installed.length})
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
            custom_nodes 目录为空，可在左上方直接上传你的本地节点文件夹/ZIP，或安装推荐插件
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-white/[0.08] text-zinc-400">
                  <th className="py-2 pr-4">目录名称</th>
                  <th className="py-2 pr-4">来源与云备份</th>
                  <th className="py-2 pr-4">状态</th>
                  <th className="py-2 text-right">管理操作</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.05]">
                {installed.map((item) => (
                  <tr key={item.folder_name} className="hover:bg-white/[0.02]">
                    <td className="py-2.5 pr-4 font-mono text-zinc-200">{item.base_name}</td>
                    <td className="py-2.5 pr-4 space-x-1.5">
                      {item.source_type === 'local' ? (
                        <span className="px-2 py-0.5 rounded bg-violet-500/20 text-violet-300">
                          本地上传节点
                        </span>
                      ) : (
                        <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 font-mono">
                          Git {item.commit ? `(${item.commit})` : ''}
                        </span>
                      )}
                      {item.backed_up && (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 text-[10px]">
                          云盘已备份
                        </span>
                      )}
                    </td>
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
                      {item.source_type !== 'local' && (
                        <button
                          type="button"
                          onClick={() => handleNodeAction('update', item.folder_name)}
                          className="inline-flex items-center gap-1 text-indigo-400 hover:text-indigo-300"
                        >
                          <RefreshCw className="w-3.5 h-3.5" />
                          <span>更新</span>
                        </button>
                      )}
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
