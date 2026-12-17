import React, { useEffect, useState } from 'react';
import {
  Download,
  Key,
  HardDrive,
  Cloud,
  Search,
  Trash2,
  Plus,
  CheckCircle2,
  XCircle,
  Link2,
  FolderPlus,
  ArrowUpRight,
  Zap,
} from 'lucide-react';
import { DownloadTask, HubSettings, InstalledModel, ModelPreset } from '../types';
import { apiFetch } from '../services/api';

interface ModelHubPageProps {
  settings: HubSettings | null;
  liveTasks: DownloadTask[];
  onRefreshOverview: () => void;
  notify: (msg: string, type?: 'success' | 'error') => void;
}

export const ModelHubPage: React.FC<ModelHubPageProps> = ({
  settings,
  liveTasks,
  onRefreshOverview,
  notify,
}) => {
  const [categories, setCategories] = useState<Array<{ id: string; name: string }>>([]);
  const [presets, setPresets] = useState<ModelPreset[]>([]);
  const [installed, setInstalled] = useState<InstalledModel[]>([]);
  const [subdirs, setSubdirs] = useState<string[]>([
    'checkpoints',
    'diffusion_models',
    'unet',
    'loras',
    'vae',
    'text_encoders',
    'clip',
    'LLM',
    'controlnet',
    'clip_vision',
    'upscale_models',
    'latent_upscale_models',
    'style_models',
    'embeddings',
    'ipadapter',
    'animatediff_models',
    'audio_encoders',
    'sams',
    'ultralytics',
    'insightface',
    'pulid',
    'florence2',
  ]);
  const [selectedCat, setSelectedCat] = useState('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [targetLoc, setTargetLoc] = useState<'local' | 'gdrive'>(
    settings?.default_download_target === 'gdrive' && settings?.gdrive_mounted ? 'gdrive' : 'local'
  );

  useEffect(() => {
    if (settings?.default_download_target === 'gdrive' && settings.gdrive_mounted) {
      setTargetLoc('gdrive');
    } else if (settings?.default_download_target === 'local') {
      setTargetLoc('local');
    }
  }, [settings?.default_download_target, settings?.gdrive_mounted]);

  const handleChangeTargetLoc = async (loc: 'local' | 'gdrive') => {
    setTargetLoc(loc);
    try {
      await apiFetch('/api/settings', {
        method: 'PUT',
        body: JSON.stringify({ default_download_target: loc }),
      });
      onRefreshOverview();
    } catch {
      // ignore
    }
  };

  // Direct URL download form
  const [customUrl, setCustomUrl] = useState('');
  const [customSubdir, setCustomSubdir] = useState('checkpoints');
  const [manualSubdir, setManualSubdir] = useState('');
  const [customFilename, setCustomFilename] = useState('');
  const [saveAsPreset, setSaveAsPreset] = useState(false);
  const [presetTitle, setPresetTitle] = useState('');

  // Token vault drawer
  const [showTokenPanel, setShowTokenPanel] = useState(false);
  const [hfTokenInput, setHfTokenInput] = useState('');
  const [civitaiTokenInput, setCivitaiTokenInput] = useState('');

  const loadCatalog = async () => {
    try {
      const res = await apiFetch<{
        presets: { categories: Array<{ id: string; name: string }>; models: ModelPreset[] };
        installed: InstalledModel[];
        subdirs: string[];
      }>('/api/models');
      setCategories(res.presets.categories);
      setPresets(res.presets.models);
      setInstalled(res.installed);
      if (res.subdirs?.length) setSubdirs(res.subdirs);
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  useEffect(() => {
    loadCatalog();
  }, []);

  // Refresh installed list whenever a download transitions to completed
  const completedCount = liveTasks.filter((t) => t.status === 'completed').length;
  useEffect(() => {
    if (completedCount > 0) {
      loadCatalog();
    }
  }, [completedCount]);

  const handleSaveTokens = async () => {
    const payload: Record<string, string> = {};
    if (hfTokenInput.trim()) payload.hf_token = hfTokenInput.trim();
    if (civitaiTokenInput.trim()) payload.civitai_token = civitaiTokenInput.trim();
    try {
      await apiFetch('/api/settings', {
        method: 'PUT',
        body: JSON.stringify(payload),
      });
      setHfTokenInput('');
      setCivitaiTokenInput('');
      setShowTokenPanel(false);
      notify('API Token 已安全保存并持久化');
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleClearTokens = async (which: 'hf_token' | 'civitai_token') => {
    try {
      await apiFetch('/api/settings', {
        method: 'PUT',
        body: JSON.stringify({ [which]: '' }),
      });
      notify('已清除该 Token');
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const enqueuePreset = async (m: ModelPreset) => {
    try {
      await apiFetch('/api/models/download', {
        method: 'POST',
        body: JSON.stringify({
          url: m.url,
          subdir: m.subdir,
          filename: m.filename,
          target_location: targetLoc,
          title: m.name,
          preset_id: m.id,
        }),
      });
      notify(`已加入极速下载队列: ${m.name}`);
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleDirectDownload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!customUrl.trim()) return;
    const effectiveSubdir =
      customSubdir === '__custom__' ? manualSubdir.trim().replace(/^models\//, '') : customSubdir;
    if (!effectiveSubdir) {
      notify('请输入自定义模型子目录名称', 'error');
      return;
    }
    try {
      if (saveAsPreset && presetTitle.trim()) {
        await apiFetch('/api/models/presets', {
          method: 'POST',
          body: JSON.stringify({
            name: presetTitle.trim(),
            url: customUrl.trim(),
            subdir: effectiveSubdir,
            filename: customFilename.trim(),
          }),
        });
      }
      await apiFetch('/api/models/download', {
        method: 'POST',
        body: JSON.stringify({
          url: customUrl.trim(),
          subdir: effectiveSubdir,
          filename: customFilename.trim() || undefined,
          target_location: targetLoc,
          title: presetTitle.trim() || customFilename.trim() || undefined,
        }),
      });
      setCustomUrl('');
      setCustomFilename('');
      setPresetTitle('');
      notify('下载任务已提交至 aria2c 多线程引擎');
      loadCatalog();
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleCancelTask = async (id: string) => {
    await apiFetch(`/api/models/tasks/${id}/cancel`, { method: 'POST' });
    onRefreshOverview();
  };

  const handleClearFinished = async () => {
    await apiFetch('/api/models/tasks/clear', { method: 'POST' });
    onRefreshOverview();
  };

  const handleDeleteModel = async (m: InstalledModel) => {
    try {
      await apiFetch('/api/models/delete', {
        method: 'POST',
        body: JSON.stringify({
          subdir: m.subdir,
          filename: m.filename,
          location: m.location,
        }),
      });
      notify(`已删除模型 ${m.filename}`);
      loadCatalog();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleCopyToGdrive = async (m: InstalledModel) => {
    try {
      await apiFetch('/api/models/copy-to-gdrive', {
        method: 'POST',
        body: JSON.stringify({ subdir: m.subdir, filename: m.filename }),
      });
      notify(`已加入后台云盘转存队列：${m.filename}，可在上方「下载任务队列」查看实时写入进度！`);
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleCacheToLocal = async (
    m: InstalledModel,
    explicitUrl?: string,
    allowFallback = false
  ) => {
    try {
      const res = await apiFetch<{ source?: string; resolved_url?: string }>(
        '/api/models/cache-to-local',
        {
          method: 'POST',
          body: JSON.stringify({
            subdir: m.subdir,
            filename: m.filename,
            source_url: explicitUrl,
            allow_gdrive_fallback: allowFallback,
          }),
        }
      );
      if (res.source === 'huggingface') {
        notify(
          `已匹配 HuggingFace 官方源，正在用 16 线程直拉 ${m.filename} 至本地高速盘 (~300-500MB/s)！`
        );
      } else {
        notify(`已启动云盘回退顺序预热：${m.filename}`);
      }
      onRefreshOverview();
    } catch (err: any) {
      const msg = String(err?.message || '');
      if (msg.includes('HF_URL_NOT_FOUND')) {
        const input = window.prompt(
          `未能自动在 HuggingFace 搜索到与「${m.filename}」同名同体积的公开直链。\n\n` +
            `• 请粘贴它的 HuggingFace 下载直链（系统将永久记忆到云盘，今后一键直拉）；\n` +
            `• 若这是未上传 HF 的私人本地模型，直接留空点「确定」将从云盘回退预热：`,
          ''
        );
        if (input === null) return;
        if (input.trim()) {
          await handleCacheToLocal(m, input.trim(), false);
        } else {
          await handleCacheToLocal(m, undefined, true);
        }
        return;
      }
      notify(msg, 'error');
    }
  };

  const handleCacheAllGdriveToLocal = async () => {
    try {
      const res = await apiFetch<{
        queued_count: number;
        hf_count?: number;
        fallback_count?: number;
      }>('/api/models/cache-all-to-local', {
        method: 'POST',
      });
      notify(
        res.queued_count > 0
          ? `已启动 ${res.queued_count} 个模型极速预热（其中 ${res.hf_count ?? res.queued_count} 个已匹配 HuggingFace 16 线程直拉）！`
          : '所有云盘模型均已预热在本地高速盘中'
      );
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleDeleteCustomPreset = async (id: string) => {
    await apiFetch(`/api/models/presets/${id}`, { method: 'DELETE' });
    loadCatalog();
  };

  const filteredPresets = presets.filter((m) => {
    if (selectedCat !== 'all' && m.category !== selectedCat) return false;
    if (
      searchQuery &&
      !`${m.name} ${m.filename} ${m.description}`.toLowerCase().includes(searchQuery.toLowerCase())
    ) {
      return false;
    }
    return true;
  });

  return (
    <div className="space-y-6">
      {/* Top Bar: Storage Target Toggle & HF/Civitai Token Vault */}
      <div className="studio-card p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-xs font-medium text-zinc-400">下载存储目标:</span>
          <div className="inline-flex rounded-lg bg-[#0a0d14] p-1 border border-white/[0.08]">
            <button
              type="button"
              onClick={() => handleChangeTargetLoc('local')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
                targetLoc === 'local'
                  ? 'bg-indigo-600 text-white'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              <HardDrive className="w-3.5 h-3.5" />
              <span>Colab 高速临时盘 (省云盘空间·推荐)</span>
            </button>
            <button
              type="button"
              disabled={!settings?.gdrive_mounted}
              onClick={() => handleChangeTargetLoc('gdrive')}
              title={settings?.gdrive_mounted ? '直接下载并持久化到 Google Drive' : '当前未挂载 Google Drive'}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors disabled:opacity-40 ${
                targetLoc === 'gdrive'
                  ? 'bg-emerald-600 text-white'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              <Cloud className="w-3.5 h-3.5" />
              <span>Google Drive 云盘持久化</span>
            </button>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <span
            className={`text-xs px-2.5 py-1 rounded-full border ${
              settings?.has_hf_token
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                : 'bg-white/[0.03] border-white/[0.08] text-zinc-400'
            }`}
          >
            HF Token: {settings?.has_hf_token ? settings.hf_token_preview : '未配置'}
          </span>
          <span
            className={`text-xs px-2.5 py-1 rounded-full border ${
              settings?.has_civitai_token
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                : 'bg-white/[0.03] border-white/[0.08] text-zinc-400'
            }`}
          >
            Civitai Key: {settings?.has_civitai_token ? settings.civitai_token_preview : '未配置'}
          </span>
          <button
            type="button"
            onClick={() => setShowTokenPanel((v) => !v)}
            className="studio-btn-secondary text-xs py-1.5"
          >
            <Key className="w-3.5 h-3.5 text-amber-400" />
            <span>配置鉴权 Token</span>
          </button>
        </div>
      </div>

      {showTokenPanel && (
        <div className="studio-card p-5 border-amber-500/30 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="text-xs font-medium text-zinc-300">HuggingFace Access Token (hf_...)</label>
                {settings?.has_hf_token && (
                  <button
                    type="button"
                    onClick={() => handleClearTokens('hf_token')}
                    className="text-[11px] text-rose-300 hover:underline"
                  >
                    清除已存 Token
                  </button>
                )}
              </div>
              <input
                type="password"
                value={hfTokenInput}
                onChange={(e) => setHfTokenInput(e.target.value)}
                placeholder="用于下载受保护/需同意协议的模型..."
                className="studio-input w-full font-mono"
              />
            </div>

            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="text-xs font-medium text-zinc-300">Civitai API Key</label>
                {settings?.has_civitai_token && (
                  <button
                    type="button"
                    onClick={() => handleClearTokens('civitai_token')}
                    className="text-[11px] text-rose-300 hover:underline"
                  >
                    清除已存 Key
                  </button>
                )}
              </div>
              <input
                type="password"
                value={civitaiTokenInput}
                onChange={(e) => setCivitaiTokenInput(e.target.value)}
                placeholder="自动处理 Civitai 307 CDN 重定向并提取真实文件名..."
                className="studio-input w-full font-mono"
              />
            </div>
          </div>
          <div className="flex justify-end gap-2">
            <button type="button" onClick={() => setShowTokenPanel(false)} className="studio-btn-secondary">
              取消
            </button>
            <button type="button" onClick={handleSaveTokens} className="studio-btn-primary">
              保存 Token
            </button>
          </div>
        </div>
      )}

      {/* Direct URL / Civitai / HuggingFace Downloader */}
      <form onSubmit={handleDirectDownload} className="studio-card p-5 space-y-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-white">
          <Link2 className="w-4 h-4 text-indigo-400" />
          <span>任意直链 / HuggingFace / Civitai 16 线程极速拉取</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-3">
          <input
            type="url"
            required
            value={customUrl}
            onChange={(e) => setCustomUrl(e.target.value)}
            placeholder="粘贴单文件直链、Civitai 链接，或 HuggingFace 完整模型仓库地址 (如 LLM/Florence2 仓库主页)..."
            className="studio-input md:col-span-6 font-mono text-xs"
          />
          <select
            value={customSubdir}
            onChange={(e) => setCustomSubdir(e.target.value)}
            className="studio-input md:col-span-2"
          >
            <option value="__custom__">➕ 手动自定义目录...</option>
            {subdirs.map((sd) => (
              <option key={sd} value={sd}>
                models/{sd}
              </option>
            ))}
          </select>
          <input
            type="text"
            value={customFilename}
            onChange={(e) => setCustomFilename(e.target.value)}
            placeholder="可选重命名 (留空自动推断)"
            className="studio-input md:col-span-2 text-xs"
          />
          <button type="submit" className="studio-btn-primary md:col-span-2">
            <Download className="w-4 h-4" />
            <span>立即拉取</span>
          </button>
        </div>

        {customSubdir === '__custom__' && (
          <div className="flex items-center gap-2 pt-1">
            <span className="text-xs font-mono text-zinc-400">目标路径: models/</span>
            <input
              type="text"
              required
              value={manualSubdir}
              onChange={(e) => setManualSubdir(e.target.value)}
              placeholder="输入任意子目录，如 diffusion_models 或 ultralytics/bbox"
              className="studio-input py-1.5 text-xs font-mono w-80"
            />
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3 pt-1 text-xs text-zinc-400">
          <label className="inline-flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={saveAsPreset}
              onChange={(e) => setSaveAsPreset(e.target.checked)}
              className="rounded border-white/20 bg-black/40 text-indigo-500"
            />
            <span className="flex items-center gap-1">
              <FolderPlus className="w-3.5 h-3.5 text-indigo-400" />
              同时永久收藏至我的预设模型库
            </span>
          </label>
          {saveAsPreset && (
            <input
              type="text"
              value={presetTitle}
              onChange={(e) => setPresetTitle(e.target.value)}
              placeholder="输入预设展示名称 (如: 麦橘写实 v7)..."
              className="studio-input py-1 text-xs w-64"
            />
          )}
        </div>
      </form>

      {/* Active & Recent Download Queue */}
      {liveTasks.length > 0 && (
        <div className="studio-card p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">下载任务队列 ({liveTasks.length})</h3>
            <button
              type="button"
              onClick={handleClearFinished}
              className="text-xs text-zinc-400 hover:text-zinc-200"
            >
              清理已完成记录
            </button>
          </div>
          <div className="space-y-2.5">
            {liveTasks.map((task) => (
              <div
                key={task.id}
                className="bg-[#0b0e16] border border-white/[0.07] rounded-lg p-3 space-y-2"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold text-zinc-200">{task.title}</span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-white/[0.06] text-zinc-300">
                      models/{task.subdir}
                    </span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-indigo-500/15 text-indigo-300">
                      {task.engine} · {task.target_location === 'gdrive' ? '云盘' : '临时盘'}
                    </span>
                  </div>

                  <div className="flex items-center gap-3 text-xs font-mono">
                    {task.status === 'downloading' && (
                      <>
                        <span className="text-sky-300">{task.speed_text}</span>
                        <span className="text-zinc-400">
                          {task.downloaded_text} / {task.total_text} (ETA {task.eta_text})
                        </span>
                      </>
                    )}
                    {task.status === 'completed' && (
                      <span className="text-emerald-400 flex items-center gap-1">
                        <CheckCircle2 className="w-3.5 h-3.5" /> 下载完成
                      </span>
                    )}
                    {task.status === 'error' && (
                      <span className="text-rose-400 flex items-center gap-1">
                        <XCircle className="w-3.5 h-3.5" /> 失败
                      </span>
                    )}
                    {(task.status === 'downloading' || task.status === 'queued') && (
                      <button
                        type="button"
                        onClick={() => handleCancelTask(task.id)}
                        className="text-rose-300 hover:text-rose-200 text-xs"
                      >
                        取消
                      </button>
                    )}
                  </div>
                </div>

                <div className="w-full h-1.5 bg-white/[0.06] rounded-full overflow-hidden">
                  <div
                    className={`h-full transition-all duration-300 ${
                      task.status === 'completed'
                        ? 'bg-emerald-500'
                        : task.status === 'error'
                        ? 'bg-rose-500'
                        : 'bg-sky-500'
                    }`}
                    style={{ width: `${task.progress}%` }}
                  />
                </div>
                {task.error && <div className="text-xs text-rose-300">{task.error}</div>}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Curated Model Presets Catalog */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setSelectedCat('all')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                selectedCat === 'all'
                  ? 'bg-indigo-600 text-white'
                  : 'bg-white/[0.05] text-zinc-300 hover:bg-white/[0.1]'
              }`}
            >
              全部精选 ({presets.length})
            </button>
            {categories.map((c) => (
              <button
                key={c.id}
                type="button"
                onClick={() => setSelectedCat(c.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  selectedCat === c.id
                    ? 'bg-indigo-600 text-white'
                    : 'bg-white/[0.05] text-zinc-300 hover:bg-white/[0.1]'
                }`}
              >
                {c.name}
              </button>
            ))}
          </div>

          <div className="relative">
            <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="搜索模型名称或特性..."
              className="studio-input pl-8 py-1.5 text-xs w-56"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {filteredPresets.map((m) => (
            <div key={m.id} className="studio-card p-4 flex flex-col justify-between space-y-3">
              <div>
                <div className="flex items-start justify-between gap-2">
                  <h4 className="text-sm font-semibold text-white leading-snug">{m.name}</h4>
                  {m.size_gb > 0 && (
                    <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-white/[0.06] text-zinc-300 shrink-0">
                      {m.size_gb} GB
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-1.5 mt-2">
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300">
                    models/{m.subdir}
                  </span>
                  <span className="text-[10px] px-2 py-0.5 rounded bg-amber-500/10 text-amber-300">
                    {m.vram_recommend}
                  </span>
                </div>

                <p className="text-xs text-zinc-400 mt-2.5 leading-relaxed">{m.description}</p>
              </div>

              <div className="pt-3 border-t border-white/[0.07] flex items-center justify-between gap-2">
                {m.installed ? (
                  <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-400">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    已就绪 ({m.installed_location === 'gdrive' ? 'Google Drive' : '高速临时盘'})
                  </span>
                ) : (
                  <span className="text-[11px] font-mono text-zinc-500 truncate">{m.filename}</span>
                )}

                <div className="flex items-center gap-1.5 shrink-0">
                  {m.is_custom && (
                    <button
                      type="button"
                      onClick={() => handleDeleteCustomPreset(m.id)}
                      className="p-1.5 rounded hover:bg-rose-500/20 text-zinc-400 hover:text-rose-300"
                      title="移除自定义预设"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => enqueuePreset(m)}
                    className={m.installed ? 'studio-btn-secondary text-xs py-1.5' : 'studio-btn-primary text-xs py-1.5'}
                  >
                    {m.installed ? (
                      <>
                        <Plus className="w-3.5 h-3.5" />
                        <span>重新拉取</span>
                      </>
                    ) : (
                      <>
                        <Download className="w-3.5 h-3.5" />
                        <span>一键下载</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Installed Models Inventory */}
      <div className="studio-card p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-white">
              当前可用模型资产 ({installed.length})
            </h3>
            <span className="text-xs text-zinc-400">
              云盘模型点击「⚡ HF极速预热」将自动匹配并从 HuggingFace 16 线程直拉至本地高速盘 (~300-500MB/s)
            </span>
          </div>
          {installed.some(
            (m) =>
              m.location === 'gdrive' &&
              !installed.some(
                (x) => x.location === 'local' && x.subdir === m.subdir && x.filename === m.filename
              )
          ) && (
            <button
              type="button"
              onClick={handleCacheAllGdriveToLocal}
              className="studio-btn-secondary text-xs py-1.5 border-amber-500/30 text-amber-300"
            >
              <Zap className="w-3.5 h-3.5 text-amber-400" />
              <span>一键从 HF 极速预热全部云盘模型</span>
            </button>
          )}
        </div>

        {installed.length === 0 ? (
          <div className="text-xs text-zinc-500 py-6 text-center">
            尚未检测到已安装的模型文件，可在上方一键下载精选模型
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-white/[0.08] text-zinc-400">
                  <th className="py-2 pr-4">模型文件名</th>
                  <th className="py-2 pr-4">类型目录</th>
                  <th className="py-2 pr-4">存放位置</th>
                  <th className="py-2 pr-4">体积</th>
                  <th className="py-2 text-right">操作</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.05]">
                {installed.map((m) => (
                  <tr key={`${m.location}-${m.subdir}-${m.filename}`} className="hover:bg-white/[0.02]">
                    <td className="py-2.5 pr-4 font-mono text-zinc-200">{m.filename}</td>
                    <td className="py-2.5 pr-4 font-mono text-zinc-400">{m.subdir}</td>
                    <td className="py-2.5 pr-4">
                      {m.location === 'gdrive' ? (
                        <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300">
                          Google Drive 云盘
                        </span>
                      ) : (
                        <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300">
                          Colab 临时盘
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-zinc-300">
                      {m.size_gb >= 0.1 ? `${m.size_gb} GB` : `${m.size_mb} MB`}
                    </td>
                    <td className="py-2.5 text-right space-x-2">
                      {m.location === 'local' && settings?.gdrive_mounted && (() => {
                        const cleanName = m.filename.replace('/ (完整模型目录)', '').replace(/^\/+|\/+$/g, '');
                        const isCopying = liveTasks.some(
                          (t) =>
                            t.engine === '云盘转存' &&
                            t.subdir === m.subdir &&
                            t.filename === cleanName &&
                            (t.status === 'downloading' || t.status === 'queued')
                        );
                        return (
                          <button
                            type="button"
                            disabled={isCopying}
                            onClick={() => handleCopyToGdrive(m)}
                            className="inline-flex items-center gap-1 text-emerald-400 hover:text-emerald-300 disabled:opacity-50"
                          >
                            <ArrowUpRight className="w-3.5 h-3.5" />
                            <span>{isCopying ? '云盘写入中...' : '转存云盘'}</span>
                          </button>
                        );
                      })()}
                      {m.location === 'gdrive' && (() => {
                        const cleanName = m.filename.replace('/ (完整模型目录)', '').replace(/^\/+|\/+$/g, '');
                        const alreadyCachedLocal = installed.some(
                          (x) => x.location === 'local' && x.subdir === m.subdir && x.filename === m.filename
                        );
                        const isPrewarming = liveTasks.some(
                          (t) =>
                            (t.engine === 'HF极速预热' || t.engine === '高速盘预热') &&
                            t.subdir === m.subdir &&
                            t.filename === cleanName &&
                            (t.status === 'downloading' || t.status === 'queued')
                        );
                        if (alreadyCachedLocal) {
                          return (
                            <span className="inline-flex items-center gap-1 text-[11px] text-amber-300/90">
                              <Zap className="w-3 h-3" />
                              <span>已预热高速盘</span>
                            </span>
                          );
                        }
                        return (
                          <button
                            type="button"
                            disabled={isPrewarming}
                            onClick={() => handleCacheToLocal(m)}
                            className="inline-flex items-center gap-1 text-amber-400 hover:text-amber-300 disabled:opacity-50"
                            title="自动匹配 HuggingFace 官方源并通过 16 线程 aria2c 直拉至本地 NVMe SSD (~300-500MB/s)"
                          >
                            <Zap className="w-3.5 h-3.5" />
                            <span>{isPrewarming ? 'HF直拉预热中...' : 'HF极速预热'}</span>
                          </button>
                        );
                      })()}
                      <button
                        type="button"
                        onClick={() => handleDeleteModel(m)}
                        className="inline-flex items-center gap-1 text-rose-400 hover:text-rose-300"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        <span>删除</span>
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
