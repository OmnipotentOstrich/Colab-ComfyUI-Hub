import React, { useEffect, useState } from 'react';
import {
  Sparkles,
  Upload,
  Dices,
  Play,
  StopCircle,
  PlusCircle,
  Trash2,
  Download,
  Image as ImageIcon,
  Layers,
  X,
  Check,
  RefreshCw,
  ChevronDown,
  ChevronRight,
} from 'lucide-react';
import { ComfyStatus, QuickApp, StudioJob, WorkflowField } from '../types';
import { apiFetch } from '../services/api';

interface QuickStudioPageProps {
  comfy: ComfyStatus | null;
  latestJobEvent: StudioJob | null;
  onActiveJobChange?: (job: StudioJob | null) => void;
  incomingPrompt?: string | null;
  onConsumeIncomingPrompt?: () => void;
  notify: (msg: string, type?: 'success' | 'error') => void;
}

export const QuickStudioPage: React.FC<QuickStudioPageProps> = ({
  comfy,
  latestJobEvent,
  onActiveJobChange,
  incomingPrompt,
  onConsumeIncomingPrompt,
  notify,
}) => {
  const [apps, setApps] = useState<QuickApp[]>([]);
  const [selectedAppId, setSelectedAppId] = useState<string>('');
  const [formValues, setFormValues] = useState<Record<string, any>>({});
  const [randomizeSeed, setRandomizeSeed] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [activeJob, setActiveJob] = useState<StudioJob | null>(latestJobEvent);
  const [selectedPreviewIdx, setSelectedPreviewIdx] = useState(0);
  const [showCustomParsedFields, setShowCustomParsedFields] = useState(true);

  // Import Custom API JSON Modal state
  const [showImporter, setShowImporter] = useState(false);
  const [importName, setImportName] = useState('');
  const [importDesc, setImportDesc] = useState('');
  const [parsedWorkflow, setParsedWorkflow] = useState<Record<string, any> | null>(null);
  const [parsedFields, setParsedFields] = useState<WorkflowField[]>([]);

  const loadApps = async (preferId?: string) => {
    try {
      const res = await apiFetch<{ apps: QuickApp[] }>('/api/studio/apps');
      setApps(res.apps);
      const targetId =
        preferId ||
        (res.apps.some((a) => a.id === selectedAppId) ? selectedAppId : res.apps[0]?.id || '');
      if (targetId) {
        selectApp(targetId, res.apps);
      }
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const selectApp = (id: string, list: QuickApp[] = apps) => {
    setSelectedAppId(id);
    const found = list.find((a) => a.id === id);
    if (found) {
      const defaults: Record<string, any> = {};
      found.fields.forEach((f) => {
        defaults[f.key] = f.default;
      });
      setFormValues(defaults);
    }
  };

  useEffect(() => {
    loadApps();
  }, []);

  useEffect(() => {
    if (incomingPrompt && apps.length > 0) {
      const targetApp = apps.find((a) => a.id === selectedAppId) || apps[0];
      const posField =
        targetApp.fields.find((f) => f.field_type === 'textarea' && f.label.includes('正向')) ||
        targetApp.fields.find((f) => f.field_type === 'textarea');
      if (posField) {
        setFormValues((prev) => ({ ...prev, [posField.key]: incomingPrompt }));
        notify('已将 Qwen 生成的提示词自动填入正向提示词框！');
      }
      if (onConsumeIncomingPrompt) onConsumeIncomingPrompt();
    }
  }, [incomingPrompt, apps, selectedAppId]);

  useEffect(() => {
    if (latestJobEvent && (!activeJob || latestJobEvent.prompt_id === activeJob.prompt_id)) {
      setActiveJob(latestJobEvent);
      if (latestJobEvent.status === 'completed') {
        setSelectedPreviewIdx(0);
      }
    }
  }, [latestJobEvent]);

  const currentApp = apps.find((a) => a.id === selectedAppId) || null;

  const handleImageUpload = async (fieldKey: string, file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    try {
      const res = await apiFetch<{ ok: boolean; name: string }>('/api/studio/upload-image', {
        method: 'POST',
        body: fd,
      });
      setFormValues((prev) => ({ ...prev, [fieldKey]: res.name }));
      notify(`参考图 ${file.name} 上传成功`);
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleGenerate = async () => {
    if (!currentApp) return;
    if (comfy?.status !== 'running') {
      notify('ComfyUI 尚未启动，请先在顶部或控制台启动 ComfyUI 服务', 'error');
      return;
    }
    setSubmitting(true);
    try {
      const res = await apiFetch<{ ok: boolean; job: StudioJob }>('/api/studio/execute', {
        method: 'POST',
        body: JSON.stringify({
          app_id: currentApp.id,
          overrides: formValues,
          randomize_seed: randomizeSeed,
        }),
      });
      setActiveJob(res.job);
      if (onActiveJobChange) onActiveJobChange(res.job);
      if (res.job.used_seeds) {
        setFormValues((prev) => ({ ...prev, ...res.job.used_seeds }));
      }
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setSubmitting(false);
    }
  };

  const handleInterrupt = async () => {
    try {
      await apiFetch('/api/studio/interrupt', { method: 'POST' });
      notify('已发送中断信号');
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleJsonFileSelected = async (file: File) => {
    try {
      const text = await file.text();
      const rawJson = JSON.parse(text);
      const res = await apiFetch<{
        ok: boolean;
        node_count: number;
        fields: WorkflowField[];
        workflow: Record<string, any>;
      }>('/api/studio/parse', {
        method: 'POST',
        body: JSON.stringify({ workflow: rawJson }),
      });
      setParsedWorkflow(res.workflow);
      setParsedFields(res.fields);
      if (!importName) {
        setImportName(file.name.replace(/\.json$/i, ''));
      }
      const stdCount = res.fields.filter((f) => f.group !== 'custom').length;
      const customCount = res.fields.length - stdCount;
      notify(
        `成功识别 ${res.node_count} 个节点：自动匹配 ${stdCount} 项核心参数${
          customCount > 0 ? `，并发现 ${customCount} 项自定义节点参数可供勾选` : ''
        }`
      );
    } catch (err: any) {
      notify(err.message || '解析工作流 JSON 失败', 'error');
    }
  };

  const handleSaveCustomApp = async () => {
    if (!parsedWorkflow || !importName.trim()) return;
    try {
      const res = await apiFetch<{ ok: boolean; app: QuickApp }>('/api/studio/apps', {
        method: 'POST',
        body: JSON.stringify({
          name: importName.trim(),
          description: importDesc.trim(),
          workflow: parsedWorkflow,
          custom_fields: parsedFields,
        }),
      });
      setShowImporter(false);
      setParsedWorkflow(null);
      setParsedFields([]);
      setImportName('');
      setImportDesc('');
      notify('已保存为快捷生图应用（已自动持久化）');
      await loadApps(res.app.id);
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleDeleteApp = async (id: string) => {
    try {
      await apiFetch(`/api/studio/apps/${id}`, { method: 'DELETE' });
      notify('已删除自定义应用');
      loadApps();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const exposedFields = (currentApp?.fields || []).filter((f) => f.exposed !== false);
  const currentOutputs = activeJob?.outputs || [];
  const mainOutput = currentOutputs[selectedPreviewIdx] || currentOutputs[0] || null;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
      {/* Left Column: App Templates & Custom JSON Importer */}
      <div className="lg:col-span-3 space-y-3">
        <div className="studio-card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <Layers className="w-4 h-4 text-indigo-400" />
              <span>工作流快捷模板</span>
            </h2>
            <button
              type="button"
              onClick={() => loadApps(selectedAppId)}
              title="刷新已安装模型下拉列表"
              className="p-1 rounded hover:bg-white/[0.08] text-zinc-400 hover:text-white"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
          </div>

          <button
            type="button"
            onClick={() => setShowImporter(true)}
            className="w-full py-2 px-3 rounded-lg border border-dashed border-indigo-400/40 bg-indigo-500/10 hover:bg-indigo-500/20 text-indigo-300 text-xs font-medium flex items-center justify-center gap-1.5 transition-colors"
          >
            <PlusCircle className="w-3.5 h-3.5" />
            <span>导入 ComfyUI API JSON</span>
          </button>

          <div className="space-y-2 max-h-[600px] overflow-y-auto pr-1">
            {apps.map((app) => {
              const active = app.id === selectedAppId;
              return (
                <div
                  key={app.id}
                  onClick={() => selectApp(app.id)}
                  className={`p-3 rounded-lg border cursor-pointer transition-all ${
                    active
                      ? 'bg-indigo-600/20 border-indigo-500/50 text-white'
                      : 'bg-white/[0.02] border-white/[0.06] hover:bg-white/[0.05] text-zinc-300'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-xs font-semibold leading-snug">{app.name}</span>
                    {!app.builtin && (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDeleteApp(app.id);
                        }}
                        className="text-zinc-500 hover:text-rose-400 p-0.5"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                  <p className="text-[11px] text-zinc-400 mt-1 line-clamp-2">{app.description}</p>
                  <div className="flex items-center gap-2 mt-2 text-[10px]">
                    <span
                      className={`px-1.5 py-0.5 rounded ${
                        app.builtin
                          ? 'bg-white/[0.07] text-zinc-300'
                          : 'bg-emerald-500/15 text-emerald-300'
                      }`}
                    >
                      {app.builtin ? '内置模板' : '自定义应用'}
                    </span>
                    <span className="text-zinc-500">{app.node_count} 节点</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Middle Column: Dynamic Parameter Form */}
      <div className="lg:col-span-5 studio-card p-5 flex flex-col justify-between">
        {currentApp ? (
          <>
            <div className="space-y-4">
              <div className="border-b border-white/[0.07] pb-3">
                <h2 className="text-base font-semibold text-white">{currentApp.name}</h2>
                <p className="text-xs text-zinc-400 mt-0.5">{currentApp.description}</p>
              </div>

              <div className="space-y-3.5 max-h-[600px] overflow-y-auto pr-1">
                {exposedFields.map((field) => {
                  const val = formValues[field.key] ?? field.default ?? '';
                  return (
                    <div key={field.key}>
                      <div className="flex items-center justify-between mb-1">
                        <label className="text-xs font-medium text-zinc-300">{field.label}</label>
                        <span className="text-[10px] font-mono text-zinc-500">
                          #{field.node_id} · {field.class_type}
                        </span>
                      </div>

                      {field.field_type === 'textarea' ? (
                        <textarea
                          rows={field.label.includes('负向') ? 2 : 4}
                          value={val}
                          onChange={(e) =>
                            setFormValues((p) => ({ ...p, [field.key]: e.target.value }))
                          }
                          className="studio-input w-full resize-y leading-relaxed"
                        />
                      ) : field.field_type === 'select' || field.field_type === 'model_select' ? (
                        <select
                          value={val}
                          onChange={(e) =>
                            setFormValues((p) => ({ ...p, [field.key]: e.target.value }))
                          }
                          className="studio-input w-full"
                        >
                          {(field.options && field.options.length > 0 ? field.options : [val]).map(
                            (opt) => (
                              <option key={opt} value={opt}>
                                {opt}
                              </option>
                            )
                          )}
                        </select>
                      ) : field.field_type === 'image' ? (
                        <div className="flex items-center gap-2">
                          <input
                            type="text"
                            value={val}
                            onChange={(e) =>
                              setFormValues((p) => ({ ...p, [field.key]: e.target.value }))
                            }
                            className="studio-input flex-1 font-mono text-xs"
                            placeholder="已上传文件名..."
                          />
                          <label className="studio-btn-secondary cursor-pointer shrink-0">
                            <Upload className="w-3.5 h-3.5 text-indigo-400" />
                            <span>上传图片</span>
                            <input
                              type="file"
                              accept="image/*"
                              className="hidden"
                              onChange={(e) => {
                                const f = e.target.files?.[0];
                                if (f) handleImageUpload(field.key, f);
                              }}
                            />
                          </label>
                        </div>
                      ) : field.field_type === 'seed' ? (
                        <div className="space-y-1.5">
                          <div className="flex items-center gap-2">
                            <input
                              type="number"
                              disabled={randomizeSeed}
                              value={val}
                              onChange={(e) =>
                                setFormValues((p) => ({
                                  ...p,
                                  [field.key]: Number(e.target.value),
                                }))
                              }
                              className="studio-input flex-1 font-mono disabled:opacity-50"
                            />
                            <button
                              type="button"
                              onClick={() => {
                                setRandomizeSeed(false);
                                setFormValues((p) => ({
                                  ...p,
                                  [field.key]: Math.floor(Math.random() * 1_000_000_000),
                                }));
                              }}
                              className="studio-btn-secondary px-2.5"
                              title="掷骰子生成固定种子"
                            >
                              <Dices className="w-4 h-4 text-indigo-400" />
                            </button>
                          </div>
                          <label className="inline-flex items-center gap-2 text-xs text-zinc-400 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={randomizeSeed}
                              onChange={(e) => setRandomizeSeed(e.target.checked)}
                              className="rounded border-white/20 bg-black/40 text-indigo-500"
                            />
                            <span>每次点击出图自动随机种子</span>
                          </label>
                        </div>
                      ) : field.field_type === 'boolean' ? (
                        <label className="inline-flex items-center gap-2.5 text-xs text-zinc-300 cursor-pointer bg-white/[0.02] border border-white/[0.07] rounded-lg px-3 py-2">
                          <input
                            type="checkbox"
                            checked={Boolean(val)}
                            onChange={(e) =>
                              setFormValues((p) => ({ ...p, [field.key]: e.target.checked }))
                            }
                            className="rounded border-white/20 bg-black/40 text-indigo-500"
                          />
                          <span>{val ? '已启用 (True)' : '已关闭 (False)'}</span>
                        </label>
                      ) : field.field_type === 'text' ? (
                        <input
                          type="text"
                          value={String(val)}
                          onChange={(e) =>
                            setFormValues((p) => ({ ...p, [field.key]: e.target.value }))
                          }
                          className="studio-input w-full text-xs"
                        />
                      ) : (
                        <div className="flex items-center gap-3">
                          {field.min !== undefined && field.max !== undefined && (
                            <input
                              type="range"
                              min={field.min}
                              max={field.max}
                              step={field.step ?? (field.field_type === 'float' ? 0.1 : 1)}
                              value={Number(val) || 0}
                              onChange={(e) =>
                                setFormValues((p) => ({
                                  ...p,
                                  [field.key]:
                                    field.field_type === 'float'
                                      ? parseFloat(e.target.value)
                                      : parseInt(e.target.value, 10),
                                }))
                              }
                              className="flex-1 accent-indigo-500"
                            />
                          )}
                          <input
                            type="number"
                            step={field.step ?? (field.field_type === 'float' ? 0.05 : 1)}
                            value={val}
                            onChange={(e) =>
                              setFormValues((p) => ({
                                ...p,
                                [field.key]:
                                  field.field_type === 'float'
                                    ? parseFloat(e.target.value)
                                    : parseInt(e.target.value, 10),
                              }))
                            }
                            className="studio-input w-24 font-mono text-center"
                          />
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="pt-4 mt-4 border-t border-white/[0.08] flex items-center gap-2.5">
              <button
                type="button"
                disabled={submitting || activeJob?.status === 'running'}
                onClick={handleGenerate}
                className="studio-btn-primary flex-1 py-2.5 text-base"
              >
                <Sparkles className="w-4 h-4" />
                <span>
                  {activeJob?.status === 'running'
                    ? '正在生成中...'
                    : submitting
                    ? '正在提交队列...'
                    : '立即生成 (Queue Prompt)'}
                </span>
              </button>

              {activeJob?.status === 'running' && (
                <button type="button" onClick={handleInterrupt} className="studio-btn-danger py-2.5">
                  <StopCircle className="w-4 h-4" />
                  <span>中断</span>
                </button>
              )}
            </div>
          </>
        ) : (
          <div className="text-zinc-500 text-sm py-12 text-center">请从左侧选择一个工作流模板</div>
        )}
      </div>

      {/* Right Column: Live Progress & Generated Output Preview */}
      <div className="lg:col-span-4 studio-card p-5 flex flex-col justify-between space-y-4">
        <div>
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Play className="w-4 h-4 text-emerald-400" />
              <span>实时出图预览台</span>
            </h3>
            {activeJob && (
              <span className="text-xs font-mono text-zinc-400">
                {activeJob.status === 'running'
                  ? `${activeJob.progress}%`
                  : activeJob.status === 'completed'
                  ? '已完成'
                  : activeJob.status}
              </span>
            )}
          </div>

          {/* Live Progress Bar */}
          {activeJob && (
            <div className="bg-[#0b0e16] border border-white/[0.07] rounded-lg p-3 mb-4 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="text-zinc-200 truncate">{activeJob.current_node_title}</span>
                {activeJob.max_steps > 0 && (
                  <span className="font-mono text-indigo-300 shrink-0">
                    {activeJob.step} / {activeJob.max_steps} 步
                  </span>
                )}
              </div>
              <div className="w-full h-2 bg-white/[0.07] rounded-full overflow-hidden">
                <div
                  className={`h-full transition-all duration-300 ${
                    activeJob.status === 'error'
                      ? 'bg-rose-500'
                      : activeJob.status === 'completed'
                      ? 'bg-emerald-500'
                      : 'bg-indigo-500'
                  }`}
                  style={{ width: `${Math.max(4, activeJob.progress)}%` }}
                />
              </div>
              {activeJob.error && (
                <div className="text-xs text-rose-300 pt-1">{activeJob.error}</div>
              )}
            </div>
          )}

          {/* Output Media Canvas */}
          <div className="aspect-square rounded-xl bg-[#080a10] border border-white/[0.07] flex items-center justify-center overflow-hidden relative">
            {mainOutput ? (
              mainOutput.filename.match(/\.(mp4|webm)$/i) ? (
                <video
                  src={mainOutput.preview_url}
                  controls
                  autoPlay
                  loop
                  className="max-w-full max-h-full object-contain"
                />
              ) : (
                <img
                  src={mainOutput.preview_url}
                  alt={mainOutput.filename}
                  className="max-w-full max-h-full object-contain"
                />
              )
            ) : activeJob?.live_preview ? (
              <div className="relative w-full h-full flex items-center justify-center">
                <img
                  src={activeJob.live_preview}
                  alt="Live latent preview"
                  className="max-w-full max-h-full object-contain opacity-95"
                />
                <span className="absolute top-2.5 left-2.5 px-2 py-0.5 rounded-md bg-black/75 border border-indigo-400/30 text-[11px] text-indigo-300 font-medium backdrop-blur-sm">
                  ⚡ 实时采样潜空间预览
                </span>
              </div>
            ) : (
              <div className="text-center p-6 text-zinc-600 space-y-2">
                <ImageIcon className="w-10 h-10 mx-auto opacity-40" />
                <p className="text-xs">配置左侧参数并点击「立即生成」，结果将在此实时呈现并自动同步至图库</p>
              </div>
            )}
          </div>

          {currentOutputs.length > 1 && (
            <div className="flex items-center gap-2 mt-3 overflow-x-auto pb-1">
              {currentOutputs.map((out, idx) => (
                <button
                  key={out.filename + idx}
                  type="button"
                  onClick={() => setSelectedPreviewIdx(idx)}
                  className={`w-14 h-14 rounded-lg overflow-hidden border-2 shrink-0 ${
                    idx === selectedPreviewIdx ? 'border-indigo-500' : 'border-transparent opacity-60'
                  }`}
                >
                  <img
                    src={out.preview_url}
                    alt={out.filename}
                    className="w-full h-full object-cover"
                  />
                </button>
              ))}
            </div>
          )}
        </div>

        {mainOutput && (
          <div className="flex items-center justify-between gap-2 pt-3 border-t border-white/[0.07]">
            <span className="text-xs font-mono text-zinc-400 truncate">{mainOutput.filename}</span>
            <a
              href={mainOutput.preview_url}
              download={mainOutput.filename}
              className="studio-btn-secondary text-xs py-1.5"
            >
              <Download className="w-3.5 h-3.5" />
              <span>下载原图</span>
            </a>
          </div>
        )}
      </div>

      {/* Custom API JSON Importer Modal */}
      {showImporter && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="studio-card w-full max-w-2xl max-h-[88vh] flex flex-col border-white/[0.15]">
            <div className="px-5 py-4 border-b border-white/[0.08] flex items-center justify-between">
              <div>
                <h3 className="text-base font-semibold text-white">导入自定义 ComfyUI API JSON 工作流</h3>
                <p className="text-xs text-zinc-400 mt-0.5">
                  自动识别提示词、模型下拉、参考图上传、画布尺寸与 KSampler 参数，生成简化版生图应用
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowImporter(false)}
                className="p-1.5 rounded hover:bg-white/[0.1] text-zinc-400"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="p-5 overflow-y-auto space-y-4">
              <label className="block border-2 border-dashed border-white/[0.15] hover:border-indigo-400/50 rounded-xl p-5 text-center cursor-pointer bg-white/[0.02] transition-colors">
                <Upload className="w-6 h-6 text-indigo-400 mx-auto mb-2" />
                <div className="text-xs font-medium text-zinc-200">
                  点击选择从 ComfyUI 导出的 <span className="font-mono text-indigo-300">workflow_api.json</span>
                </div>
                <div className="text-[11px] text-zinc-500 mt-1">
                  提示：需在原生 ComfyUI 设置开启 Dev Mode 后点击「Save (API Format)」导出
                </div>
                <input
                  type="file"
                  accept=".json,application/json"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleJsonFileSelected(f);
                  }}
                />
              </label>

              {parsedWorkflow && (
                <>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <label className="block text-xs text-zinc-400 mb-1">快捷应用名称</label>
                      <input
                        type="text"
                        value={importName}
                        onChange={(e) => setImportName(e.target.value)}
                        placeholder="例如: Flux 写实人像工作流"
                        className="studio-input w-full"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-zinc-400 mb-1">简短描述</label>
                      <input
                        type="text"
                        value={importDesc}
                        onChange={(e) => setImportDesc(e.target.value)}
                        placeholder="可选说明..."
                        className="studio-input w-full"
                      />
                    </div>
                  </div>

                  <div className="space-y-3">
                    <div className="text-xs font-semibold text-zinc-300">
                      1. 标准核心参数（已默认暴露到简化表单，可自定义中文名称）：
                    </div>
                    <div className="space-y-2 max-h-52 overflow-y-auto pr-1">
                      {parsedFields.map((pf, idx) => {
                        if (pf.group === 'custom') return null;
                        return (
                          <div
                            key={pf.key}
                            className="flex items-center gap-3 bg-[#0b0e16] border border-white/[0.07] rounded-lg px-3 py-2"
                          >
                            <input
                              type="checkbox"
                              checked={pf.exposed}
                              onChange={(e) => {
                                const next = [...parsedFields];
                                next[idx] = { ...pf, exposed: e.target.checked };
                                setParsedFields(next);
                              }}
                              className="rounded border-white/20 bg-black/40 text-indigo-500"
                            />
                            <input
                              type="text"
                              value={pf.label}
                              onChange={(e) => {
                                const next = [...parsedFields];
                                next[idx] = { ...pf, label: e.target.value };
                                setParsedFields(next);
                              }}
                              className="bg-black/40 border border-white/[0.08] rounded px-2 py-1 text-xs text-zinc-200 flex-1"
                            />
                            <span className="text-[11px] font-mono text-zinc-500 shrink-0">
                              #{pf.node_id} {pf.class_type}.{pf.input_key}
                            </span>
                          </div>
                        );
                      })}
                    </div>

                    {parsedFields.some((pf) => pf.group === 'custom') && (
                      <div className="pt-1">
                        <button
                          type="button"
                          onClick={() => setShowCustomParsedFields((v) => !v)}
                          className="flex items-center gap-1.5 text-xs font-semibold text-indigo-300 hover:text-indigo-200 mb-2"
                        >
                          {showCustomParsedFields ? (
                            <ChevronDown className="w-3.5 h-3.5" />
                          ) : (
                            <ChevronRight className="w-3.5 h-3.5" />
                          )}
                          <span>
                            2. 🧩 自定义与高级节点参数（共{' '}
                            {parsedFields.filter((f) => f.group === 'custom').length}{' '}
                            项，按需勾选暴露到面板）
                          </span>
                        </button>
                        {showCustomParsedFields && (
                          <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
                            {parsedFields.map((pf, idx) => {
                              if (pf.group !== 'custom') return null;
                              return (
                                <div
                                  key={pf.key}
                                  className="flex items-center gap-3 bg-[#0b0e16]/80 border border-indigo-500/15 rounded-lg px-3 py-2"
                                >
                                  <input
                                    type="checkbox"
                                    checked={pf.exposed}
                                    onChange={(e) => {
                                      const next = [...parsedFields];
                                      next[idx] = { ...pf, exposed: e.target.checked };
                                      setParsedFields(next);
                                    }}
                                    className="rounded border-white/20 bg-black/40 text-indigo-500"
                                  />
                                  <input
                                    type="text"
                                    value={pf.label}
                                    onChange={(e) => {
                                      const next = [...parsedFields];
                                      next[idx] = { ...pf, label: e.target.value };
                                      setParsedFields(next);
                                    }}
                                    className="bg-black/40 border border-white/[0.08] rounded px-2 py-1 text-xs text-zinc-200 flex-1"
                                  />
                                  <span className="text-[10px] font-mono text-zinc-500 shrink-0">
                                    #{pf.node_id} {pf.class_type}.{pf.input_key}
                                  </span>
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>

            <div className="px-5 py-3.5 border-t border-white/[0.08] flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowImporter(false)}
                className="studio-btn-secondary"
              >
                取消
              </button>
              <button
                type="button"
                disabled={!parsedWorkflow || !importName.trim()}
                onClick={handleSaveCustomApp}
                className="studio-btn-primary"
              >
                <Check className="w-4 h-4" />
                <span>保存为快捷应用</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
