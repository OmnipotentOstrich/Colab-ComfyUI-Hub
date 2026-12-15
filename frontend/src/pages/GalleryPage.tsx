import React, { useEffect, useState } from 'react';
import {
  Images,
  HardDrive,
  Archive,
  Trash2,
  RefreshCw,
  Sparkles,
  X,
  Copy,
  Download,
  Film,
  CheckSquare,
} from 'lucide-react';
import { GalleryItem, StorageBreakdownItem } from '../types';
import { apiFetch, downloadZipBlob, withAuthUrl } from '../services/api';

interface GalleryPageProps {
  onRefreshOverview: () => void;
  notify: (msg: string, type?: 'success' | 'error') => void;
}

export const GalleryPage: React.FC<GalleryPageProps> = ({ onRefreshOverview, notify }) => {
  const [subTab, setSubTab] = useState<'media' | 'storage'>('media');
  const [mediaFilter, setMediaFilter] = useState<'all' | 'image' | 'video'>('all');
  const [items, setItems] = useState<GalleryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [outputDir, setOutputDir] = useState('');
  const [selectedPaths, setSelectedPaths] = useState<string[]>([]);
  const [zipping, setZipping] = useState(false);

  // Lightbox metadata inspector
  const [inspectItem, setInspectItem] = useState<GalleryItem | null>(null);
  const [inspectMeta, setInspectMeta] = useState<any>(null);

  // Storage Breakdown
  const [breakdown, setBreakdown] = useState<StorageBreakdownItem[]>([]);
  const [cleanableMb, setCleanableMb] = useState(0);
  const [includeInputClean, setIncludeInputClean] = useState(false);
  const [cleaning, setCleaning] = useState(false);

  const loadGallery = async () => {
    try {
      const res = await apiFetch<{
        output_dir: string;
        total: number;
        items: GalleryItem[];
      }>(`/api/gallery?media_type=${mediaFilter}&page=1&page_size=100`);
      setItems(res.items);
      setTotal(res.total);
      setOutputDir(res.output_dir);
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const loadStorage = async () => {
    try {
      const res = await apiFetch<{
        items: StorageBreakdownItem[];
        cleanable_mb: number;
      }>('/api/storage/breakdown');
      setBreakdown(res.items);
      setCleanableMb(res.cleanable_mb);
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  useEffect(() => {
    loadGallery();
  }, [mediaFilter]);

  useEffect(() => {
    if (subTab === 'storage') {
      loadStorage();
    }
  }, [subTab]);

  const openInspector = async (item: GalleryItem) => {
    setInspectItem(item);
    setInspectMeta(null);
    if (item.kind === 'image') {
      try {
        const meta = await apiFetch(`/api/gallery/metadata?path=${encodeURIComponent(item.rel_path)}`);
        setInspectMeta(meta);
      } catch {
        // ignore metadata extraction error
      }
    }
  };

  const toggleSelect = (relPath: string) => {
    setSelectedPaths((prev) =>
      prev.includes(relPath) ? prev.filter((p) => p !== relPath) : [...prev, relPath]
    );
  };

  const handleBatchZip = async (all = false) => {
    setZipping(true);
    try {
      await downloadZipBlob(all ? [] : selectedPaths);
      notify('ZIP 压缩包已开始下载');
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setZipping(false);
    }
  };

  const handleDelete = async (paths: string[]) => {
    if (!paths.length) return;
    try {
      const res = await apiFetch<{ deleted: number }>('/api/gallery/delete', {
        method: 'POST',
        body: JSON.stringify({ rel_paths: paths }),
      });
      notify(`已删除 ${res.deleted} 个文件`);
      setSelectedPaths((prev) => prev.filter((p) => !paths.includes(p)));
      if (inspectItem && paths.includes(inspectItem.rel_path)) {
        setInspectItem(null);
      }
      loadGallery();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleCleanCache = async () => {
    setCleaning(true);
    try {
      const res = await apiFetch<{
        freed_mb: number;
        breakdown: { items: StorageBreakdownItem[]; cleanable_mb: number };
      }>('/api/storage/clean', {
        method: 'POST',
        body: JSON.stringify({ include_input: includeInputClean }),
      });
      setBreakdown(res.breakdown.items);
      setCleanableMb(res.breakdown.cleanable_mb);
      notify(`清理完成！共释放 ${res.freed_mb} MB 磁盘空间`);
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setCleaning(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Sub-navigation Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex rounded-xl bg-[#111520] p-1 border border-white/[0.08]">
          <button
            type="button"
            onClick={() => setSubTab('media')}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold transition-colors ${
              subTab === 'media' ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:text-white'
            }`}
          >
            <Images className="w-4 h-4" />
            <span>生成图库预览 ({total})</span>
          </button>
          <button
            type="button"
            onClick={() => setSubTab('storage')}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold transition-colors ${
              subTab === 'storage' ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:text-white'
            }`}
          >
            <HardDrive className="w-4 h-4" />
            <span>磁盘空间急救清理</span>
          </button>
        </div>

        {subTab === 'media' && (
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-lg bg-white/[0.04] p-1 border border-white/[0.07] text-xs">
              {(
                [
                  { id: 'all', label: '全部' },
                  { id: 'image', label: '图片' },
                  { id: 'video', label: '视频' },
                ] as const
              ).map((f) => (
                <button
                  key={f.id}
                  type="button"
                  onClick={() => setMediaFilter(f.id)}
                  className={`px-2.5 py-1 rounded ${
                    mediaFilter === f.id ? 'bg-white/[0.12] text-white' : 'text-zinc-400'
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>

            {selectedPaths.length > 0 ? (
              <>
                <button
                  type="button"
                  disabled={zipping}
                  onClick={() => handleBatchZip(false)}
                  className="studio-btn-primary text-xs py-1.5"
                >
                  <Archive className="w-3.5 h-3.5" />
                  <span>打包选中 ({selectedPaths.length})</span>
                </button>
                <button
                  type="button"
                  onClick={() => handleDelete(selectedPaths)}
                  className="studio-btn-danger text-xs py-1.5"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>删除选中</span>
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedPaths([])}
                  className="text-xs text-zinc-400 hover:text-white px-2"
                >
                  取消选择
                </button>
              </>
            ) : (
              <>
                {items.length > 0 && (
                  <button
                    type="button"
                    disabled={zipping}
                    onClick={() => handleBatchZip(true)}
                    className="studio-btn-secondary text-xs py-1.5"
                  >
                    <Archive className="w-3.5 h-3.5 text-indigo-400" />
                    <span>{zipping ? '正在打包...' : '全量打包导出 (.zip)'}</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={loadGallery}
                  className="studio-btn-secondary text-xs py-1.5"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>刷新</span>
                </button>
              </>
            )}
          </div>
        )}
      </div>

      {subTab === 'media' ? (
        <>
          <div className="text-xs text-zinc-500">
            当前图库目录: <span className="font-mono text-zinc-300">{outputDir}</span>
          </div>

          {items.length === 0 ? (
            <div className="studio-card p-14 text-center text-zinc-500 space-y-2">
              <Images className="w-10 h-10 mx-auto opacity-40" />
              <p className="text-sm">当前输出目录暂无生成作品</p>
              <p className="text-xs">在「简化生图」或「原生画布」中生成的图片与视频都会实时展示在这里</p>
            </div>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6 gap-3.5">
              {items.map((item) => {
                const selected = selectedPaths.includes(item.rel_path);
                return (
                  <div
                    key={item.rel_path}
                    className={`group studio-card overflow-hidden relative transition-all ${
                      selected ? 'ring-2 ring-indigo-500' : ''
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => toggleSelect(item.rel_path)}
                      className={`absolute top-2 left-2 z-10 w-6 h-6 rounded-md flex items-center justify-center border transition-opacity ${
                        selected
                          ? 'bg-indigo-600 border-indigo-400 text-white opacity-100'
                          : 'bg-black/60 border-white/30 text-white/70 opacity-0 group-hover:opacity-100'
                      }`}
                    >
                      <CheckSquare className="w-3.5 h-3.5" />
                    </button>

                    <div
                      onClick={() => openInspector(item)}
                      className="aspect-square bg-[#080a10] flex items-center justify-center overflow-hidden cursor-pointer"
                    >
                      {item.kind === 'video' ? (
                        <div className="relative w-full h-full flex items-center justify-center">
                          <video
                            src={withAuthUrl(item.url)}
                            muted
                            loop
                            onMouseEnter={(e) => e.currentTarget.play()}
                            onMouseLeave={(e) => e.currentTarget.pause()}
                            className="w-full h-full object-cover"
                          />
                          <span className="absolute bottom-2 right-2 px-1.5 py-0.5 rounded bg-black/70 text-[10px] text-white flex items-center gap-1">
                            <Film className="w-3 h-3" /> {item.ext.toUpperCase()}
                          </span>
                        </div>
                      ) : (
                        <img
                          src={withAuthUrl(item.url)}
                          alt={item.filename}
                          loading="lazy"
                          className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                        />
                      )}
                    </div>

                    <div className="p-2.5 flex items-center justify-between gap-1 text-[11px]">
                      <span className="font-mono text-zinc-300 truncate">{item.filename}</span>
                      <span className="text-zinc-500 shrink-0">{item.size_kb}KB</span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </>
      ) : (
        /* Storage Breakdown & Emergency Cleaner */
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-8 studio-card p-5 space-y-4">
            <h3 className="text-base font-semibold text-white">目录空间占用明细</h3>
            <div className="space-y-3">
              {breakdown.map((b) => (
                <div
                  key={b.key}
                  className="bg-[#0b0e16] border border-white/[0.07] rounded-lg p-3.5 flex items-center justify-between gap-4"
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-zinc-200">{b.label}</span>
                      <span
                        className={`text-[10px] px-2 py-0.5 rounded ${
                          b.location === 'gdrive'
                            ? 'bg-emerald-500/15 text-emerald-300'
                            : 'bg-indigo-500/15 text-indigo-300'
                        }`}
                      >
                        {b.location === 'gdrive' ? 'Google Drive' : 'Colab 临时盘'}
                      </span>
                      {b.cleanable && (
                        <span className="text-[10px] px-2 py-0.5 rounded bg-amber-500/15 text-amber-300">
                          可安全清理
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="font-mono text-sm font-semibold text-white shrink-0">
                    {b.size_gb >= 0.1 ? `${b.size_gb} GB` : `${b.size_mb} MB`}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="lg:col-span-4 studio-card p-5 flex flex-col justify-between space-y-4">
            <div className="space-y-3">
              <div className="flex items-center gap-2 text-amber-400">
                <Sparkles className="w-5 h-5" />
                <h3 className="text-base font-semibold text-white">磁盘防爆急救箱</h3>
              </div>
              <p className="text-xs text-zinc-400 leading-relaxed">
                一键清空 ComfyUI 预览缓存 (<span className="font-mono">temp/</span>)、未完成的{' '}
                <span className="font-mono">.aria2</span> 下载碎片以及 Linux{' '}
                <span className="font-mono">pip</span> 安装包缓存，不影响已下载的模型与输出图库。
              </p>

              <div className="bg-amber-500/10 border border-amber-500/20 rounded-lg p-3 text-xs text-amber-200">
                预计可立即释放缓存: <strong className="font-mono">{cleanableMb} MB</strong>
              </div>

              <label className="flex items-center gap-2 text-xs text-zinc-300 cursor-pointer pt-1">
                <input
                  type="checkbox"
                  checked={includeInputClean}
                  onChange={(e) => setIncludeInputClean(e.target.checked)}
                  className="rounded border-white/20 bg-black/40 text-indigo-500"
                />
                <span>同时清空已上传的图生图参考底图 (input/)</span>
              </label>
            </div>

            <button
              type="button"
              disabled={cleaning}
              onClick={handleCleanCache}
              className="studio-btn-primary w-full py-2.5"
            >
              <Trash2 className="w-4 h-4" />
              <span>{cleaning ? '正在清理...' : '一键释放临时缓存'}</span>
            </button>
          </div>
        </div>
      )}

      {/* Media Lightbox & PNG Generation Metadata Inspector */}
      {inspectItem && (
        <div className="fixed inset-0 z-50 bg-black/85 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="studio-card w-full max-w-5xl max-h-[90vh] overflow-hidden grid grid-cols-1 lg:grid-cols-12 border-white/[0.15]">
            <div className="lg:col-span-8 bg-[#05070b] flex items-center justify-center p-4 max-h-[85vh]">
              {inspectItem.kind === 'video' ? (
                <video
                  src={withAuthUrl(inspectItem.url)}
                  controls
                  autoPlay
                  loop
                  className="max-w-full max-h-[78vh] object-contain"
                />
              ) : (
                <img
                  src={withAuthUrl(inspectItem.url)}
                  alt={inspectItem.filename}
                  className="max-w-full max-h-[78vh] object-contain"
                />
              )}
            </div>

            <div className="lg:col-span-4 p-5 flex flex-col justify-between overflow-y-auto max-h-[85vh] space-y-4">
              <div className="space-y-4">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h4 className="text-sm font-semibold text-white break-all">
                      {inspectItem.filename}
                    </h4>
                    <p className="text-xs text-zinc-400 font-mono mt-0.5">
                      {inspectMeta?.width && inspectMeta?.height
                        ? `${inspectMeta.width} × ${inspectMeta.height} · `
                        : ''}
                      {inspectItem.size_kb} KB
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setInspectItem(null)}
                    className="p-1 rounded hover:bg-white/[0.1] text-zinc-400"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>

                {inspectMeta?.summary && (
                  <div className="space-y-3 text-xs">
                    {inspectMeta.summary.models?.length > 0 && (
                      <div>
                        <div className="text-zinc-400 mb-1">使用模型</div>
                        <div className="font-mono text-indigo-300 bg-indigo-500/10 border border-indigo-500/20 rounded px-2.5 py-1.5 break-all">
                          {inspectMeta.summary.models.join(', ')}
                        </div>
                      </div>
                    )}

                    {inspectMeta.summary.prompts?.map((pText: string, i: number) => (
                      <div key={i}>
                        <div className="flex items-center justify-between text-zinc-400 mb-1">
                          <span>提示词 #{i + 1}</span>
                          <button
                            type="button"
                            onClick={() => {
                              navigator.clipboard.writeText(pText);
                              notify('已复制提示词');
                            }}
                            className="inline-flex items-center gap-1 text-indigo-400 hover:underline"
                          >
                            <Copy className="w-3 h-3" /> 复制
                          </button>
                        </div>
                        <div className="bg-black/40 border border-white/[0.07] rounded p-2.5 text-zinc-200 max-h-36 overflow-y-auto leading-relaxed">
                          {pText}
                        </div>
                      </div>
                    ))}

                    {inspectMeta.summary.samplers?.[0] && (
                      <div className="grid grid-cols-2 gap-2 font-mono text-[11px] bg-white/[0.03] border border-white/[0.07] rounded-lg p-2.5 text-zinc-300">
                        <div>Seed: {inspectMeta.summary.samplers[0].seed ?? '--'}</div>
                        <div>Steps: {inspectMeta.summary.samplers[0].steps ?? '--'}</div>
                        <div>CFG: {inspectMeta.summary.samplers[0].cfg ?? '--'}</div>
                        <div>Sampler: {inspectMeta.summary.samplers[0].sampler ?? '--'}</div>
                      </div>
                    )}
                  </div>
                )}
              </div>

              <div className="pt-3 border-t border-white/[0.08] flex items-center gap-2">
                <a
                  href={withAuthUrl(inspectItem.url)}
                  download={inspectItem.filename}
                  className="studio-btn-primary flex-1 text-xs"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>下载原文件</span>
                </a>
                <button
                  type="button"
                  onClick={() => handleDelete([inspectItem.rel_path])}
                  className="studio-btn-danger text-xs"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>删除</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
