import React, { useState } from 'react';
import { Lock, Sparkles, ArrowRight, ShieldCheck } from 'lucide-react';
import { apiFetch, setStoredToken } from '../services/api';

interface LockScreenProps {
  onUnlocked: () => void;
}

export const LockScreen: React.FC<LockScreenProps> = ({ onUnlocked }) => {
  const [pin, setPin] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!pin.trim()) return;
    setLoading(true);
    setError('');
    try {
      const res = await apiFetch<{ ok: boolean; token: string }>('/api/auth/login', {
        method: 'POST',
        body: JSON.stringify({ pin: pin.trim() }),
      });
      if (res.token) {
        setStoredToken(res.token);
      }
      onUnlocked();
    } catch (err: any) {
      setError(err.message || '口令验证失败');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#090b10] flex items-center justify-center p-4 relative overflow-hidden">
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_top,_rgba(99,102,241,0.16),_transparent_55%)] pointer-events-none" />
      <div className="w-full max-w-md studio-card p-8 relative z-10 border-white/[0.12]">
        <div className="flex items-center gap-3 mb-6">
          <div className="w-11 h-11 rounded-xl bg-indigo-500/20 border border-indigo-400/30 flex items-center justify-center text-indigo-400">
            <Sparkles className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-lg font-semibold text-white tracking-tight">Colab ComfyUI Hub</h1>
            <p className="text-xs text-zinc-400">云端集成管理与生图工作台</p>
          </div>
        </div>

        <div className="bg-indigo-500/10 border border-indigo-500/20 rounded-lg p-3.5 mb-6 flex items-start gap-2.5">
          <ShieldCheck className="w-4 h-4 text-indigo-400 shrink-0 mt-0.5" />
          <p className="text-xs text-indigo-200/90 leading-relaxed">
            公网穿透安全保护已启用。请输入 Google Colab 单元格输出面板中显示的 <strong>访问口令 (Access PIN)</strong>。
          </p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block text-xs font-medium text-zinc-400 mb-1.5">访问口令 (PIN)</label>
            <div className="relative">
              <Lock className="w-4 h-4 text-zinc-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
              <input
                type="password"
                autoFocus
                value={pin}
                onChange={(e) => setPin(e.target.value)}
                placeholder="输入 6 位数字或自定义口令..."
                className="studio-input w-full pl-10 py-2.5 text-base tracking-widest font-mono"
              />
            </div>
          </div>

          {error && (
            <div className="text-xs text-rose-300 bg-rose-500/15 border border-rose-500/30 rounded-lg px-3 py-2">
              {error}
            </div>
          )}

          <button type="submit" disabled={loading || !pin.trim()} className="studio-btn-primary w-full py-2.5">
            <span>{loading ? '正在验证...' : '解锁进入工作台'}</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </form>
      </div>
    </div>
  );
};
