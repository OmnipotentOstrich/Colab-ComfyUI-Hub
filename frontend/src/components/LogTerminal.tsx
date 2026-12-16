import React, { useEffect, useRef, useState } from 'react';
import { Terminal, Trash2, ArrowDownCircle, Search } from 'lucide-react';
import { LogEntry } from '../types';

interface LogTerminalProps {
  logs: LogEntry[];
  onClear: () => void;
  maxHeightClass?: string;
  defaultSource?: string;
}

export const LogTerminal: React.FC<LogTerminalProps> = ({
  logs,
  onClear,
  maxHeightClass = 'h-[360px]',
  defaultSource = 'all',
}) => {
  const [sourceFilter, setSourceFilter] = useState(defaultSource);
  const [keyword, setKeyword] = useState('');
  const [autoScroll, setAutoScroll] = useState(true);
  const containerRef = useRef<HTMLDivElement>(null);

  const filtered = logs.filter((item) => {
    if (sourceFilter !== 'all' && item.source !== sourceFilter) return false;
    if (keyword && !item.text.toLowerCase().includes(keyword.toLowerCase())) return false;
    return true;
  });

  useEffect(() => {
    if (autoScroll && containerRef.current) {
      containerRef.current.scrollTop = containerRef.current.scrollHeight;
    }
  }, [filtered.length, autoScroll]);

  return (
    <div className="studio-card overflow-hidden flex flex-col">
      <div className="px-4 py-2.5 bg-[#0d1018] border-b border-white/[0.07] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Terminal className="w-4 h-4 text-indigo-400" />
          <span className="text-xs font-semibold text-zinc-200">实时运行终端日志</span>
          <div className="flex items-center gap-1 ml-2">
            {[
              { id: 'all', label: '全部' },
              { id: 'comfy', label: 'ComfyUI' },
              { id: 'qwen', label: 'Qwen引擎' },
              { id: 'deploy', label: '环境部署' },
              { id: 'nodes', label: '插件' },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setSourceFilter(tab.id)}
                className={`px-2 py-0.5 rounded text-[11px] font-medium transition-colors ${
                  sourceFilter === tab.id
                    ? 'bg-indigo-500/25 text-indigo-300 border border-indigo-500/30'
                    : 'text-zinc-400 hover:text-zinc-200 hover:bg-white/[0.05]'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-zinc-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={keyword}
              onChange={(e) => setKeyword(e.target.value)}
              placeholder="过滤日志..."
              className="bg-[#080a10] border border-white/[0.08] rounded-md pl-7 pr-2.5 py-1 text-xs text-zinc-200 placeholder-zinc-500 focus:outline-none focus:border-indigo-500 w-36"
            />
          </div>
          <button
            type="button"
            onClick={() => setAutoScroll((v) => !v)}
            className={`inline-flex items-center gap-1 px-2 py-1 rounded text-xs border transition-colors ${
              autoScroll
                ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300'
                : 'bg-white/[0.04] border-white/[0.08] text-zinc-400'
            }`}
          >
            <ArrowDownCircle className="w-3.5 h-3.5" />
            <span>跟随底部</span>
          </button>
          <button
            type="button"
            onClick={onClear}
            title="清空日志"
            className="p-1.5 rounded hover:bg-white/[0.08] text-zinc-400 hover:text-zinc-200 transition-colors"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div
        ref={containerRef}
        className={`${maxHeightClass} overflow-y-auto p-3.5 bg-[#07090e] font-mono text-xs leading-relaxed space-y-0.5`}
      >
        {filtered.length === 0 ? (
          <div className="text-zinc-600 py-8 text-center">暂无日志输出，启动或部署任务后将在此实时滚动显示...</div>
        ) : (
          filtered.map((item) => {
            const timeStr = new Date(item.ts * 1000).toTimeString().slice(0, 8);
            const colorClass =
              item.level === 'error'
                ? 'text-rose-400'
                : item.level === 'warn'
                ? 'text-amber-300'
                : item.level === 'cmd'
                ? 'text-sky-300 font-semibold'
                : 'text-zinc-300';
            return (
              <div key={item.seq} className="flex items-start gap-2 hover:bg-white/[0.02] px-1 rounded">
                <span className="text-zinc-600 select-none shrink-0">{timeStr}</span>
                <span className="text-[10px] uppercase px-1.5 py-0.2 rounded bg-white/[0.05] text-zinc-400 select-none shrink-0 mt-0.5">
                  {item.source}
                </span>
                <span className={`break-all whitespace-pre-wrap ${colorClass}`}>{item.text}</span>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
