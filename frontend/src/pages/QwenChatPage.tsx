import React, { useEffect, useRef, useState } from 'react';
import {
  Bot,
  Send,
  StopCircle,
  Plus,
  Trash2,
  ImagePlus,
  Sparkles,
  Copy,
  Check,
  ZapOff,
  HardDrive,
  Cloud,
  Globe,
  Key,
  RefreshCw,
  Rocket,
  ChevronDown,
  ChevronRight,
  BrainCircuit,
  MessageSquare,
  Boxes,
  X,
} from 'lucide-react';
import {
  LogEntry,
  QwenChatMessage,
  QwenPreset,
  QwenRolePreset,
  QwenState,
  TunnelInfo,
} from '../types';
import { apiFetch, getStoredToken } from '../services/api';
import { LogTerminal } from '../components/LogTerminal';

interface QwenChatPageProps {
  liveQwenState: QwenState | null;
  logs: LogEntry[];
  onClearLogs: () => void;
  onSendPromptToStudio: (promptText: string) => void;
  onRefreshOverview: () => void;
  notify: (msg: string, type?: 'success' | 'error') => void;
}

interface SessionMeta {
  id: string;
  title: string;
  model: string;
  updated_at: number;
  message_count: number;
}

function splitInlineThinking(rawContent: string, explicitThinking?: string): {
  thinking: string;
  answer: string;
} {
  let thinking = explicitThinking || '';
  let answer = rawContent || '';
  const openIdx = answer.indexOf('<think>');
  if (openIdx !== -1) {
    const closeIdx = answer.indexOf('</think>');
    if (closeIdx !== -1 && closeIdx > openIdx) {
      const extracted = answer.slice(openIdx + 7, closeIdx).trim();
      thinking = [thinking, extracted].filter(Boolean).join('\n');
      answer = (answer.slice(0, openIdx) + answer.slice(closeIdx + 8)).trim();
    } else {
      // Still streaming inside <think>...
      const extracted = answer.slice(openIdx + 7).trim();
      thinking = [thinking, extracted].filter(Boolean).join('\n');
      answer = answer.slice(0, openIdx).trim();
    }
  }
  return { thinking, answer };
}

function extractBestPromptForStudio(content: string): string {
  const { answer } = splitInlineThinking(content);
  const codeMatches = [...answer.matchAll(/```(?:[a-zA-Z0-9_-]*)\n([\s\S]*?)```/g)];
  if (codeMatches.length > 0) {
    return codeMatches[codeMatches.length - 1][1].trim();
  }
  return answer.trim();
}

interface AnswerSegment {
  type: 'text' | 'code';
  lang: string;
  content: string;
}

function parseAnswerSegments(answer: string): AnswerSegment[] {
  if (!answer) return [];
  const segments: AnswerSegment[] = [];
  const regex = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  let lastIdx = 0;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(answer)) !== null) {
    if (match.index > lastIdx) {
      const textPart = answer.slice(lastIdx, match.index);
      if (textPart.trim()) {
        segments.push({ type: 'text', lang: '', content: textPart });
      }
    }
    segments.push({
      type: 'code',
      lang: match[1] || 'prompt / code',
      content: match[2].replace(/\n$/, ''),
    });
    lastIdx = regex.lastIndex;
  }
  if (lastIdx < answer.length) {
    const rest = answer.slice(lastIdx);
    if (rest) {
      segments.push({ type: 'text', lang: '', content: rest });
    }
  }
  return segments;
}

export const QwenChatPage: React.FC<QwenChatPageProps> = ({
  liveQwenState,
  logs,
  onClearLogs,
  onSendPromptToStudio,
  onRefreshOverview,
  notify,
}) => {
  const [subTab, setSubTab] = useState<'chat' | 'deploy' | 'api'>('chat');
  const [qwenState, setQwenState] = useState<QwenState | null>(liveQwenState);
  const [presets, setPresets] = useState<QwenPreset[]>([]);
  const [roles, setRoles] = useState<QwenRolePreset[]>([]);
  const [tunnel, setTunnel] = useState<TunnelInfo | null>(null);
  const [localApiUrl, setLocalApiUrl] = useState('http://127.0.0.1:8001/v1');
  const [apiKey, setApiKey] = useState('');
  const [apiRequireKey, setApiRequireKey] = useState(true);
  const [gdriveMounted, setGdriveMounted] = useState(false);

  // Chat state
  const [sessions, setSessions] = useState<SessionMeta[]>([]);
  const [currentSessionId, setCurrentSessionId] = useState<string>('');
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [systemPrompt, setSystemPrompt] = useState<string>(
    '你是一个专业、准确、友好的 AI 助手，请用清晰有条理的中文回答用户问题。'
  );
  const [messages, setMessages] = useState<QwenChatMessage[]>([]);
  const [inputText, setInputText] = useState('');
  const [pendingImages, setPendingImages] = useState<string[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [temperature, setTemperature] = useState(0.7);
  const [maxTokens, setMaxTokens] = useState(4096);
  const [numCtx, setNumCtx] = useState(131072);
  const [enableThinking, setEnableThinking] = useState(true);
  const [expandedThinks, setExpandedThinks] = useState<Record<number, boolean>>({});
  const [copiedId, setCopiedId] = useState('');

  // Deploy mode switcher: 'modular_gguf' (4-slot split GGUF + LoRA + mmproj) | 'hf_repo'
  const [deployModeTab, setDeployModeTab] = useState<'modular_gguf' | 'hf_repo'>('modular_gguf');

  // 4-Module Split GGUF state (default 128K context = 131072)
  const [shardUrlsText, setShardUrlsText] = useState('');
  const [autoCompleteShards, setAutoCompleteShards] = useState(true);
  const [loraUrlsText, setLoraUrlsText] = useState('');
  const [mmprojUrlInput, setMmprojUrlInput] = useState('');
  const [ggufAliasInput, setGgufAliasInput] = useState('');
  const [ggufCtxSize, setGgufCtxSize] = useState(131072);
  const [ggufKvType, setGgufKvType] = useState('q8_0');
  const [ggufNgl, setGgufNgl] = useState(99);
  const [ggufFlashAttn, setGgufFlashAttn] = useState(true);
  const [ggufExtraArgs, setGgufExtraArgs] = useState('');

  // Custom HF Import state
  const [hfRepoInput, setHfRepoInput] = useState('');
  const [hfAliasInput, setHfAliasInput] = useState('');
  const [hfAdapterInput, setHfAdapterInput] = useState('');
  const [hfImportMode, setHfImportMode] = useState<
    'ollama_auto' | 'ollama_q8_0' | 'ollama_q4_K_M' | 'transformers'
  >('ollama_auto');
  const [hfLoad4Bit, setHfLoad4Bit] = useState(false);
  const [hfCustomSys, setHfCustomSys] = useState('');
  const [quickOllamaTag, setQuickOllamaTag] = useState('');
  const [busy, setBusy] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const chatScrollRef = useRef<HTMLDivElement | null>(null);
  const imgInputRef = useRef<HTMLInputElement | null>(null);

  const loadQwenOverview = async () => {
    try {
      const res = await apiFetch<{
        state: QwenState;
        catalog: { presets: QwenPreset[]; roles: QwenRolePreset[] };
        tunnel: TunnelInfo;
        local_api_url: string;
        api_key: string;
        api_require_key: boolean;
        gdrive_mounted: boolean;
      }>('/api/qwen/overview');
      setQwenState(res.state);
      setPresets(res.catalog.presets || []);
      setRoles(res.catalog.roles || []);
      setTunnel(res.tunnel);
      setLocalApiUrl(res.local_api_url);
      setApiKey(res.api_key);
      setApiRequireKey(res.api_require_key);
      setGdriveMounted(res.gdrive_mounted);

      const inst = res.state.installed_models || [];
      if (inst.length > 0 && (!selectedModel || !inst.some((m) => m.name === selectedModel))) {
        setSelectedModel(inst[0].name);
      } else if (inst.length === 0 && subTab === 'chat' && !res.state.ollama_ready) {
        setSubTab('deploy');
      }
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const loadSessions = async () => {
    try {
      const res = await apiFetch<{ sessions: SessionMeta[] }>('/api/qwen/sessions');
      setSessions(res.sessions);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadQwenOverview();
    loadSessions();
  }, []);

  useEffect(() => {
    if (liveQwenState) {
      setQwenState(liveQwenState);
      const inst = liveQwenState.installed_models || [];
      if (inst.length > 0 && !selectedModel) {
        setSelectedModel(inst[0].name);
      }
    }
  }, [liveQwenState]);

  // Poll tasks while running
  const hasRunningTask = (qwenState?.tasks || []).some((t) => t.status === 'running');
  useEffect(() => {
    if (!hasRunningTask) return;
    const t = window.setInterval(loadQwenOverview, 2000);
    return () => window.clearInterval(t);
  }, [hasRunningTask]);

  useEffect(() => {
    if (chatScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
    }
  }, [messages]);

  const copyToClipboard = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(''), 1800);
  };

  const handleAttachImages = (files: FileList | File[]) => {
    Array.from(files).forEach((file) => {
      if (!file.type.startsWith('image/')) return;
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === 'string') {
          setPendingImages((prev) => [...prev, reader.result as string]);
        }
      };
      reader.readAsDataURL(file);
    });
  };

  const handleNewChat = () => {
    setCurrentSessionId('');
    setMessages([]);
    setPendingImages([]);
  };

  const handleSelectSession = async (id: string) => {
    try {
      const res = await apiFetch<{
        session: {
          id: string;
          model: string;
          system_prompt: string;
          messages: QwenChatMessage[];
        };
      }>(`/api/qwen/sessions/${id}`);
      setCurrentSessionId(res.session.id);
      setMessages(res.session.messages || []);
      if (res.session.system_prompt !== undefined) {
        setSystemPrompt(res.session.system_prompt);
      }
      if (res.session.model) {
        setSelectedModel(res.session.model);
      }
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleDeleteSession = async (id: string) => {
    await apiFetch(`/api/qwen/sessions/${id}`, { method: 'DELETE' });
    if (currentSessionId === id) {
      handleNewChat();
    }
    loadSessions();
  };

  const persistSession = async (updatedMessages: QwenChatMessage[], sid?: string) => {
    try {
      const res = await apiFetch<{ session: { id: string } }>('/api/qwen/sessions', {
        method: 'POST',
        body: JSON.stringify({
          id: sid || currentSessionId || undefined,
          model: selectedModel,
          system_prompt: systemPrompt,
          messages: updatedMessages,
        }),
      });
      setCurrentSessionId(res.session.id);
      loadSessions();
    } catch {
      // ignore background save failure
    }
  };

  const streamAssistantReply = async (nextHistory: QwenChatMessage[]) => {
    if (!selectedModel) {
      notify('请先选择或部署一个 Qwen 模型！', 'error');
      setSubTab('deploy');
      return;
    }

    const assistantPlaceholder: QwenChatMessage = { role: 'assistant', content: '', thinking: '' };
    setMessages([...nextHistory, assistantPlaceholder]);
    setStreaming(true);

    const payloadMessages: QwenChatMessage[] = [];
    if (systemPrompt.trim()) {
      payloadMessages.push({ role: 'system', content: systemPrompt.trim() });
    }
    payloadMessages.push(...nextHistory);

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    let accContent = '';
    let accThinking = '';

    try {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      const tok = getStoredToken();
      if (tok) headers['Authorization'] = `Bearer ${tok}`;

      const resp = await fetch('/api/qwen/chat', {
        method: 'POST',
        headers,
        credentials: 'include',
        signal: ctrl.signal,
        body: JSON.stringify({
          model: selectedModel,
          messages: payloadMessages,
          temperature,
          max_tokens: maxTokens,
          num_ctx: numCtx,
          enable_thinking: enableThinking,
        }),
      });

      if (!resp.ok || !resp.body) {
        throw new Error(`对话请求失败 (HTTP ${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          if (!line.trim()) continue;
          const frame = JSON.parse(line);
          if (frame.error) {
            throw new Error(frame.error);
          }
          if (frame.thinking) accThinking += frame.thinking;
          if (frame.content) accContent += frame.content;

          setMessages((prev) => {
            const copy = [...prev];
            copy[copy.length - 1] = {
              role: 'assistant',
              content: accContent,
              thinking: accThinking || undefined,
            };
            return copy;
          });
        }
      }

      const finalMessages: QwenChatMessage[] = [
        ...nextHistory,
        {
          role: 'assistant',
          content: accContent,
          thinking: accThinking || undefined,
        },
      ];
      setMessages(finalMessages);
      await persistSession(finalMessages);
      onRefreshOverview();
    } catch (err: any) {
      if (err.name !== 'AbortError') {
        notify(err.message || '生成回复出错', 'error');
        setMessages((prev) => {
          const copy = [...prev];
          copy[copy.length - 1] = {
            role: 'assistant',
            content: accContent || `❌ 请求出错: ${err.message}`,
            thinking: accThinking || undefined,
          };
          return copy;
        });
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  };

  const handleSendMessage = async () => {
    if ((!inputText.trim() && pendingImages.length === 0) || streaming) return;
    if (!selectedModel) {
      notify('请先选择或部署一个 Qwen 模型！', 'error');
      setSubTab('deploy');
      return;
    }

    const userMsg: QwenChatMessage = {
      role: 'user',
      content: inputText.trim(),
      images: pendingImages.length > 0 ? [...pendingImages] : undefined,
    };
    const nextHistory: QwenChatMessage[] = [...messages, userMsg];
    setInputText('');
    setPendingImages([]);
    await streamAssistantReply(nextHistory);
  };

  const handleRegenerateLast = async () => {
    if (streaming || messages.length === 0) return;
    let lastUserIdx = -1;
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i].role === 'user') {
        lastUserIdx = i;
        break;
      }
    }
    if (lastUserIdx === -1) return;
    await streamAssistantReply(messages.slice(0, lastUserIdx + 1));
  };

  // ---------- Engine & Model Deployment Handlers ----------
  const handleStartEngine = async () => {
    setBusy(true);
    try {
      await apiFetch('/api/qwen/start', { method: 'POST' });
      notify('正在自动安装/启动独立 Ollama 推理引擎，请留意下方实时日志');
      loadQwenOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleStopEngine = async () => {
    setBusy(true);
    try {
      await apiFetch('/api/qwen/stop', { method: 'POST' });
      notify('已停止独立 Qwen / Ollama 引擎并释放显存');
      loadQwenOverview();
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleUnloadVram = async () => {
    setBusy(true);
    try {
      const res = await apiFetch<{ unloaded: string[] }>('/api/qwen/unload', { method: 'POST' });
      notify(
        res.unloaded.length
          ? `已从显存卸载: ${res.unloaded.join(', ')}`
          : '当前无驻留显存的 Qwen 模型'
      );
      loadQwenOverview();
      onRefreshOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleSwitchStorage = async (loc: 'local' | 'gdrive') => {
    setBusy(true);
    try {
      await apiFetch('/api/qwen/storage', {
        method: 'POST',
        body: JSON.stringify({ location: loc }),
      });
      notify(
        loc === 'gdrive'
          ? '已切换至 Google Drive 持久化模型库（下次开 Colab 免重新下载）'
          : '已切换至 Colab 高速临时盘模型库'
      );
      loadQwenOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handlePullTag = async (tag: string) => {
    if (!tag.trim()) return;
    try {
      await apiFetch('/api/qwen/pull', {
        method: 'POST',
        body: JSON.stringify({ tag: tag.trim() }),
      });
      setQuickOllamaTag('');
      notify(`已开始拉取模型: ${tag}`);
      loadQwenOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleDeployPreset = async (p: QwenPreset) => {
    if (p.engine === 'llamacpp' && p.shard_urls && p.shard_urls.length > 0) {
      setBusy(true);
      try {
        await apiFetch('/api/qwen/deploy-modular-gguf', {
          method: 'POST',
          body: JSON.stringify({
            shard_urls: p.shard_urls,
            alias: p.alias || p.id,
            auto_complete_shards: true,
            lora_urls: p.lora_urls || [],
            mmproj_url: p.mmproj_url || undefined,
            ctx_size: p.ctx_size || 131072,
            n_gpu_layers: p.n_gpu_layers ?? 99,
            flash_attn: p.flash_attn ?? true,
            kv_cache_type: p.kv_cache_type || 'q8_0',
            extra_args: '',
          }),
        });
        notify(`已启动一键部署: ${p.name}，请在上方进度栏查看实时下载速率！`);
        loadQwenOverview();
      } catch (err: any) {
        notify(err.message, 'error');
      } finally {
        setBusy(false);
      }
      return;
    }
    await handlePullTag(p.tag);
  };

  const handleDeployModularGGUF = async (e: React.FormEvent) => {
    e.preventDefault();
    const shards = shardUrlsText
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (shards.length === 0) {
      notify('请至少粘贴一条主模型分片 GGUF 直链或路径', 'error');
      return;
    }
    const loras = loraUrlsText
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);

    setBusy(true);
    try {
      await apiFetch('/api/qwen/deploy-modular-gguf', {
        method: 'POST',
        body: JSON.stringify({
          shard_urls: shards,
          alias: ggufAliasInput.trim() || undefined,
          auto_complete_shards: autoCompleteShards,
          lora_urls: loras,
          mmproj_url: mmprojUrlInput.trim() || undefined,
          ctx_size: ggufCtxSize,
          n_gpu_layers: ggufNgl,
          flash_attn: ggufFlashAttn,
          kv_cache_type: ggufKvType,
          extra_args: ggufExtraArgs.trim(),
        }),
      });
      notify('已启动多模块分片 GGUF 并发下载与 128K 部署任务，请在下方查看实时速率！');
      setShardUrlsText('');
      setLoraUrlsText('');
      setMmprojUrlInput('');
      setGgufAliasInput('');
      loadQwenOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleBuildLlamaServer = async (force = false) => {
    setBusy(true);
    try {
      await apiFetch('/api/qwen/llama-server/build', {
        method: 'POST',
        body: JSON.stringify({ force_rebuild: force }),
      });
      notify('已在后台启动 CUDA 版 llama-server 极速编译（完成后将自动缓存至 Google Drive）');
      loadQwenOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleImportCustomHF = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!hfRepoInput.trim()) return;
    setBusy(true);
    try {
      await apiFetch('/api/qwen/import-hf', {
        method: 'POST',
        body: JSON.stringify({
          repo_or_path: hfRepoInput.trim(),
          alias: hfAliasInput.trim() || undefined,
          adapter_repo_or_path: hfAdapterInput.trim() || undefined,
          mode: hfImportMode,
          load_in_4bit: hfLoad4Bit,
          system_prompt: hfCustomSys,
        }),
      });
      notify('已启动自定义 HuggingFace 微调模型拉取与构建任务！');
      setHfRepoInput('');
      setHfAliasInput('');
      setHfAdapterInput('');
      loadQwenOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteModel = async (name: string) => {
    if (!window.confirm(`确定删除模型 ${name}？此操作无法撤销。`)) return;
    try {
      const res = await apiFetch<{ ok: boolean }>('/api/qwen/models/delete', {
        method: 'POST',
        body: JSON.stringify({ name }),
      });
      if (!res.ok) throw new Error('模型不存在或已被移除，请刷新列表');
      notify(`已删除模型 ${name}`);
      loadQwenOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleCancelQwenTask = async (taskId: string) => {
    try {
      await apiFetch(`/api/qwen/tasks/${taskId}/cancel`, { method: 'POST' });
      notify('已请求取消该下载任务并清理临时分片');
      loadQwenOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleClearQwenTasks = async () => {
    try {
      await apiFetch('/api/qwen/tasks/clear', { method: 'POST' });
      loadQwenOverview();
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const handleQwenTunnel = async (
    action: 'start' | 'stop',
    provider: 'auto' | 'gradio' | 'cloudflare' | 'localhost_run' = 'auto'
  ) => {
    setBusy(true);
    try {
      const res = await apiFetch<{ tunnel: TunnelInfo }>(`/api/tunnels/${action}`, {
        method: 'POST',
        body: JSON.stringify(
          action === 'start' ? { name: 'qwen', provider, force_restart: true } : { name: 'qwen' }
        ),
      });
      setTunnel(res.tunnel);
      notify(action === 'start' ? '正在开启独立 Qwen OpenAI API 公网隧道...' : '已关闭 Qwen 公网隧道');
      window.setTimeout(loadQwenOverview, 3500);
    } catch (err: any) {
      notify(err.message, 'error');
    } finally {
      setBusy(false);
    }
  };

  const handleUpdateApiKey = async (regenerate = false, toggleRequire?: boolean) => {
    try {
      const res = await apiFetch<{ api_key: string; api_require_key: boolean }>(
        '/api/qwen/api-key',
        {
          method: 'POST',
          body: JSON.stringify({
            regenerate,
            api_key: !regenerate ? apiKey : undefined,
            require_key: toggleRequire,
          }),
        }
      );
      setApiKey(res.api_key);
      setApiRequireKey(res.api_require_key);
      notify('OpenAI API 鉴权配置已更新');
    } catch (err: any) {
      notify(err.message, 'error');
    }
  };

  const installedModels = qwenState?.installed_models || [];
  const publicOpenAiBase = tunnel?.public_url ? `${tunnel.public_url}/v1` : localApiUrl;

  return (
    <div className="space-y-5">
      {/* Top Sub-Tab Switcher & Engine Quick Status */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex rounded-xl bg-[#111520] p-1 border border-white/[0.08]">
          <button
            type="button"
            onClick={() => setSubTab('chat')}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold transition-colors ${
              subTab === 'chat' ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:text-white'
            }`}
          >
            <MessageSquare className="w-4 h-4" />
            <span>可视化多模态对话</span>
          </button>
          <button
            type="button"
            onClick={() => setSubTab('deploy')}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold transition-colors ${
              subTab === 'deploy' ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:text-white'
            }`}
          >
            <Boxes className="w-4 h-4" />
            <span>模型部署 & 自定义 HF 微调导入 ({installedModels.length})</span>
          </button>
          <button
            type="button"
            onClick={() => setSubTab('api')}
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold transition-colors ${
              subTab === 'api' ? 'bg-indigo-600 text-white' : 'text-zinc-400 hover:text-white'
            }`}
          >
            <Globe className="w-4 h-4" />
            <span>独立公网 OpenAI API 网关</span>
          </button>
        </div>

        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs border ${
              qwenState?.llama_server_ready
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                : qwenState?.llama_server_installed
                ? 'bg-indigo-500/10 border-indigo-500/25 text-indigo-300'
                : 'bg-white/[0.04] border-white/[0.08] text-zinc-400'
            }`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                qwenState?.llama_server_ready
                  ? 'bg-emerald-400 animate-pulse'
                  : qwenState?.llama_server_installed
                  ? 'bg-indigo-400'
                  : 'bg-zinc-500'
              }`}
            />
            {qwenState?.llama_server_ready
              ? 'llama-server 推理中'
              : qwenState?.llama_server_installed
              ? 'llama-server 已就绪'
              : 'llama-server 待首次自动构建'}
          </span>

          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs border ${
              qwenState?.ollama_ready
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                : 'bg-white/[0.04] border-white/[0.08] text-zinc-400'
            }`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                qwenState?.ollama_ready ? 'bg-emerald-400 animate-pulse' : 'bg-zinc-500'
              }`}
            />
            {qwenState?.ollama_ready ? 'Ollama 运行中' : 'Ollama 未启动'}
          </span>

          <button
            type="button"
            disabled={busy}
            onClick={handleUnloadVram}
            className="studio-btn-secondary text-xs py-1.5 border-rose-500/35 bg-rose-500/10 hover:bg-rose-500/20 text-rose-200"
          >
            <ZapOff className="w-3.5 h-3.5 text-rose-400" />
            <span>
              一键卸载显存
              {(qwenState?.loaded_vram_total_gb || 0) > 0
                ? ` (${qwenState?.loaded_vram_total_gb} GB)`
                : ''}
            </span>
          </button>
        </div>
      </div>

      {/* ==================== TAB 1: CHAT & VISION STUDIO ==================== */}
      {subTab === 'chat' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Left Sidebar: Sessions & Role/Parameter Settings */}
          <div className="lg:col-span-3 space-y-4">
            <div className="studio-card p-4 space-y-3">
              <button
                type="button"
                onClick={handleNewChat}
                className="studio-btn-primary w-full text-xs py-2"
              >
                <Plus className="w-4 h-4" />
                <span>开启新对话</span>
              </button>

              <div className="text-[11px] font-semibold text-zinc-400 pt-1">
                云盘历史会话 ({sessions.length})
              </div>
              <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
                {sessions.length === 0 ? (
                  <div className="text-xs text-zinc-600 py-3 text-center">暂无保存的历史会话</div>
                ) : (
                  sessions.map((s) => (
                    <div
                      key={s.id}
                      onClick={() => handleSelectSession(s.id)}
                      className={`group flex items-center justify-between gap-2 px-2.5 py-2 rounded-lg text-xs cursor-pointer transition-colors ${
                        currentSessionId === s.id
                          ? 'bg-indigo-600/20 border border-indigo-500/40 text-white'
                          : 'hover:bg-white/[0.05] text-zinc-300'
                      }`}
                    >
                      <span className="truncate">{s.title}</span>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDeleteSession(s.id);
                        }}
                        className="opacity-0 group-hover:opacity-100 text-zinc-500 hover:text-rose-400"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))
                )}
              </div>
            </div>

            {/* Role Presets & Generation Parameters */}
            <div className="studio-card p-4 space-y-3">
              <div className="text-xs font-semibold text-white">角色预设与推理参数</div>
              <div>
                <label className="block text-[11px] text-zinc-400 mb-1">快捷角色模板</label>
                <select
                  onChange={(e) => {
                    const found = roles.find((r) => r.id === e.target.value);
                    if (found) setSystemPrompt(found.system_prompt);
                  }}
                  className="studio-input w-full text-xs"
                >
                  {roles.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.name}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-[11px] text-zinc-400 mb-1">
                  System Prompt (微调模型若需无干预可清空)
                </label>
                <textarea
                  rows={3}
                  value={systemPrompt}
                  onChange={(e) => setSystemPrompt(e.target.value)}
                  placeholder="输入系统级指令..."
                  className="studio-input w-full text-xs leading-relaxed"
                />
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs">
                <div>
                  <label className="block text-[11px] text-zinc-400 mb-1">
                    Temperature ({temperature})
                  </label>
                  <input
                    type="range"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={temperature}
                    onChange={(e) => setTemperature(parseFloat(e.target.value))}
                    className="w-full accent-indigo-500"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-zinc-400 mb-1">Max Tokens</label>
                  <input
                    type="number"
                    value={maxTokens}
                    onChange={(e) => setMaxTokens(Number(e.target.value) || 4096)}
                    className="studio-input w-full py-1 text-xs font-mono"
                  />
                </div>
              </div>

              <div>
                <label className="block text-[11px] text-zinc-400 mb-1">
                  上下文窗口长度 (Context Size · 默认 128K)
                </label>
                <select
                  value={numCtx}
                  onChange={(e) => setNumCtx(Number(e.target.value))}
                  className="studio-input w-full py-1.5 text-xs font-mono"
                >
                  <option value={131072}>131072 (128K 默认长上下文)</option>
                  <option value={65536}>65536 (64K)</option>
                  <option value={32768}>32768 (32K)</option>
                  <option value={16384}>16384 (16K)</option>
                  <option value={8192}>8192 (8K 省显存)</option>
                </select>
              </div>

              <div className="flex items-center justify-between pt-1">
                <label className="inline-flex items-center gap-2 text-xs text-zinc-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={enableThinking}
                    onChange={(e) => setEnableThinking(e.target.checked)}
                    className="rounded border-white/20 bg-black/40 text-indigo-500"
                  />
                  <span>启用 Qwen3 深度思考 (/think)</span>
                </label>
              </div>
            </div>
          </div>

          {/* Right Main Chat Window */}
          <div className="lg:col-span-9 studio-card flex flex-col h-[calc(100vh-195px)] min-h-[540px] overflow-hidden">
            {/* Chat Header: Active Model Picker */}
            <div className="px-4 py-3 bg-[#0d1018] border-b border-white/[0.08] flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5 flex-1 min-w-[240px]">
                <Bot className="w-4 h-4 text-indigo-400 shrink-0" />
                <span className="text-xs text-zinc-400 shrink-0">当前对话模型:</span>
                {installedModels.length > 0 ? (
                  <select
                    value={selectedModel}
                    onChange={(e) => setSelectedModel(e.target.value)}
                    className="studio-input py-1.5 text-xs font-mono max-w-md flex-1"
                  >
                    {installedModels.map((m) => (
                      <option key={m.name} value={m.name}>
                        {m.name} (
                        {m.engine === 'llamacpp'
                          ? `llama.cpp 零拷贝 · ${Math.round((m.ctx_size || 131072) / 1024)}K`
                          : m.engine === 'transformers'
                          ? 'Transformers 微调直载'
                          : 'Ollama'}
                        {m.loaded_in_vram ? ` · 显存驻留 ${m.vram_gb}GB` : ''})
                      </option>
                    ))}
                  </select>
                ) : (
                  <button
                    type="button"
                    onClick={() => setSubTab('deploy')}
                    className="text-xs text-amber-300 hover:underline font-medium"
                  >
                    尚未部署任何模型，点击前往导入你的 HuggingFace 模型或一键拉取预设 →
                  </button>
                )}
              </div>

              <div className="flex items-center gap-2">
                {((qwenState?.loaded_vram_total_gb || 0) > 0 || qwenState?.llama_server_ready) && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={handleUnloadVram}
                    className="px-2.5 py-1 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 border border-rose-500/30 text-rose-200 text-xs inline-flex items-center gap-1"
                    title="释放当前 Qwen 占用的 GPU 显存给 ComfyUI 生图/生视频"
                  >
                    <ZapOff className="w-3.5 h-3.5" />
                    <span>释放显存</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={loadQwenOverview}
                  className="p-1.5 rounded hover:bg-white/[0.08] text-zinc-400 hover:text-white"
                  title="刷新模型状态"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            {/* Messages Scroll Area */}
            <div ref={chatScrollRef} className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-5">
              {messages.length === 0 ? (
                <div className="h-full flex flex-col items-center justify-center text-center max-w-lg mx-auto space-y-3 text-zinc-500">
                  <div className="w-12 h-12 rounded-2xl bg-indigo-500/15 border border-indigo-400/25 flex items-center justify-center text-indigo-400">
                    <BrainCircuit className="w-6 h-6" />
                  </div>
                  <h3 className="text-base font-semibold text-zinc-200">
                    独立 Qwen 对话与多模态工作台
                  </h3>
                  <p className="text-xs leading-relaxed">
                    完全独立于 ComfyUI 运行。你可以直接与自己微调的 HuggingFace Qwen 模型测试对话、上传或粘贴参考图让视觉模型反推绘画 Prompt，并将结果一键送入「简化快捷生图」。
                  </p>
                </div>
              ) : (
                messages.map((msg, idx) => {
                  const isUser = msg.role === 'user';
                  const { thinking, answer } = splitInlineThinking(msg.content, msg.thinking);
                  const thinkOpen = expandedThinks[idx] ?? true;

                  return (
                    <div
                      key={idx}
                      className={`flex flex-col ${isUser ? 'items-end' : 'items-start'}`}
                    >
                      <div
                        className={`max-w-[88%] rounded-2xl px-4 py-3 text-sm leading-relaxed space-y-2.5 ${
                          isUser
                            ? 'bg-indigo-600 text-white'
                            : 'bg-[#171c2b] border border-white/[0.08] text-zinc-100'
                        }`}
                      >
                        {msg.images && msg.images.length > 0 && (
                          <div className="flex flex-wrap gap-2">
                            {msg.images.map((imgSrc, iIdx) => (
                              <img
                                key={iIdx}
                                src={
                                  imgSrc.startsWith('data:')
                                    ? imgSrc
                                    : `data:image/png;base64,${imgSrc}`
                                }
                                alt="attachment"
                                className="max-h-48 rounded-lg border border-white/20 object-contain"
                              />
                            ))}
                          </div>
                        )}

                        {!isUser && thinking && (
                          <div className="bg-black/35 border border-white/[0.07] rounded-xl overflow-hidden text-xs">
                            <button
                              type="button"
                              onClick={() =>
                                setExpandedThinks((p) => ({ ...p, [idx]: !thinkOpen }))
                              }
                              className="w-full px-3 py-1.5 flex items-center gap-1.5 text-zinc-400 hover:text-zinc-200 bg-white/[0.02]"
                            >
                              {thinkOpen ? (
                                <ChevronDown className="w-3.5 h-3.5" />
                              ) : (
                                <ChevronRight className="w-3.5 h-3.5" />
                              )}
                              <span>💭 深度思考过程</span>
                            </button>
                            {thinkOpen && (
                              <div className="px-3 py-2 text-zinc-400 whitespace-pre-wrap border-t border-white/[0.05] font-mono text-[11px]">
                                {thinking}
                              </div>
                            )}
                          </div>
                        )}

                        {isUser ? (
                          <div className="whitespace-pre-wrap break-words">{answer}</div>
                        ) : answer ? (
                          <div className="space-y-2.5">
                            {parseAnswerSegments(answer).map((seg, sIdx) =>
                              seg.type === 'code' ? (
                                <div
                                  key={sIdx}
                                  className="rounded-xl overflow-hidden border border-white/[0.1] bg-[#0a0d15]"
                                >
                                  <div className="px-3 py-1.5 bg-white/[0.04] border-b border-white/[0.07] flex items-center justify-between gap-2 text-[11px]">
                                    <span className="font-mono text-zinc-400">{seg.lang}</span>
                                    <div className="flex items-center gap-3">
                                      <button
                                        type="button"
                                        onClick={() =>
                                          copyToClipboard(`code-${idx}-${sIdx}`, seg.content)
                                        }
                                        className="inline-flex items-center gap-1 text-zinc-300 hover:text-white"
                                      >
                                        {copiedId === `code-${idx}-${sIdx}` ? (
                                          <Check className="w-3 h-3 text-emerald-400" />
                                        ) : (
                                          <Copy className="w-3 h-3" />
                                        )}
                                        <span>复制代码段</span>
                                      </button>
                                      <button
                                        type="button"
                                        onClick={() => onSendPromptToStudio(seg.content.trim())}
                                        className="inline-flex items-center gap-1 text-indigo-400 hover:text-indigo-300 font-medium"
                                      >
                                        <Sparkles className="w-3 h-3" />
                                        <span>送入生图台</span>
                                      </button>
                                    </div>
                                  </div>
                                  <pre className="p-3 text-xs font-mono text-emerald-200/95 whitespace-pre-wrap break-words overflow-x-auto">
                                    {seg.content}
                                  </pre>
                                </div>
                              ) : (
                                <div key={sIdx} className="whitespace-pre-wrap break-words">
                                  {seg.content}
                                </div>
                              )
                            )}
                          </div>
                        ) : streaming && idx === messages.length - 1 ? (
                          <div className="text-zinc-400 text-xs">思考生成中...</div>
                        ) : null}
                      </div>

                      {!isUser && answer && (
                        <div className="flex items-center gap-3 mt-1.5 px-1 text-[11px] text-zinc-400">
                          <button
                            type="button"
                            onClick={() => copyToClipboard(`msg-${idx}`, answer)}
                            className="inline-flex items-center gap-1 hover:text-zinc-200"
                          >
                            {copiedId === `msg-${idx}` ? (
                              <Check className="w-3 h-3 text-emerald-400" />
                            ) : (
                              <Copy className="w-3 h-3" />
                            )}
                            <span>复制全文</span>
                          </button>

                          {!streaming && idx === messages.length - 1 && (
                            <button
                              type="button"
                              onClick={handleRegenerateLast}
                              className="inline-flex items-center gap-1 hover:text-zinc-200"
                            >
                              <RefreshCw className="w-3 h-3" />
                              <span>重新生成</span>
                            </button>
                          )}

                          <button
                            type="button"
                            onClick={() =>
                              onSendPromptToStudio(extractBestPromptForStudio(msg.content))
                            }
                            className="inline-flex items-center gap-1 text-indigo-400 hover:text-indigo-300 font-medium"
                          >
                            <Sparkles className="w-3 h-3" />
                            <span>一键填入简化生图台</span>
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })
              )}
            </div>

            {/* Bottom Input Box with Multimodal Image Upload & Paste */}
            <div className="p-3.5 bg-[#0d1018] border-t border-white/[0.08] space-y-2.5">
              {pendingImages.length > 0 && (
                <div className="flex items-center gap-2 overflow-x-auto pb-1">
                  {pendingImages.map((src, idx) => (
                    <div key={idx} className="relative w-16 h-16 rounded-lg overflow-hidden border border-white/20 shrink-0">
                      <img src={src} alt="preview" className="w-full h-full object-cover" />
                      <button
                        type="button"
                        onClick={() =>
                          setPendingImages((p) => p.filter((_, i) => i !== idx))
                        }
                        className="absolute top-0.5 right-0.5 bg-black/75 rounded-full p-0.5 text-white hover:text-rose-400"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </div>
                  ))}
                </div>
              )}

              <div className="flex items-end gap-2">
                <button
                  type="button"
                  onClick={() => imgInputRef.current?.click()}
                  title="上传图片（需使用 Qwen2.5-VL 等多模态模型）"
                  className="studio-btn-secondary p-2.5 shrink-0"
                >
                  <ImagePlus className="w-4 h-4 text-indigo-400" />
                </button>
                <input
                  ref={imgInputRef}
                  type="file"
                  accept="image/*"
                  multiple
                  className="hidden"
                  onChange={(e) => {
                    if (e.target.files) handleAttachImages(e.target.files);
                    e.target.value = '';
                  }}
                />

                <textarea
                  rows={2}
                  value={inputText}
                  onChange={(e) => setInputText(e.target.value)}
                  onPaste={(e) => {
                    if (e.clipboardData?.files?.length) {
                      handleAttachImages(e.clipboardData.files);
                    }
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault();
                      handleSendMessage();
                    }
                  }}
                  placeholder="输入对话内容（Enter 发送，Shift+Enter 换行，支持直接 Ctrl+V 粘贴图片进行多模态识图）..."
                  className="studio-input flex-1 resize-none leading-relaxed"
                />

                {streaming ? (
                  <button
                    type="button"
                    onClick={() => abortRef.current?.abort()}
                    className="studio-btn-danger py-2.5 px-4 shrink-0"
                  >
                    <StopCircle className="w-4 h-4" />
                    <span>停止</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={handleSendMessage}
                    disabled={!inputText.trim() && pendingImages.length === 0}
                    className="studio-btn-primary py-2.5 px-5 shrink-0"
                  >
                    <Send className="w-4 h-4" />
                    <span>发送</span>
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ==================== TAB 2: DEPLOY & CUSTOM HUGGINGFACE IMPORTER ==================== */}
      {subTab === 'deploy' && (
        <div className="space-y-6">
          {/* Row 1: Engine Control & Storage Location */}
          <div className="studio-card p-5 flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-3">
              {qwenState?.ollama_ready ? (
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleStopEngine}
                  className="studio-btn-danger text-xs"
                >
                  停止 Ollama 服务
                </button>
              ) : (
                <button
                  type="button"
                  disabled={busy || qwenState?.status === 'installing'}
                  onClick={handleStartEngine}
                  className="studio-btn-primary text-xs"
                >
                  <Rocket className="w-4 h-4" />
                  <span>
                    {qwenState?.status === 'installing'
                      ? '正在安装并拉起引擎...'
                      : qwenState?.ollama_installed
                      ? '启动独立 Ollama 推理服务'
                      : '一键安装并启动 Ollama 引擎'}
                  </span>
                </button>
              )}

              <button
                type="button"
                disabled={busy}
                onClick={handleUnloadVram}
                className="studio-btn-secondary text-xs"
              >
                <ZapOff className="w-3.5 h-3.5 text-amber-400" />
                <span>一键清空 Qwen 显存占用</span>
              </button>

              <button
                type="button"
                disabled={busy || qwenState?.llama_building}
                onClick={() => handleBuildLlamaServer(Boolean(qwenState?.llama_server_installed))}
                className="studio-btn-secondary text-xs"
              >
                <RefreshCw className={`w-3.5 h-3.5 text-indigo-400 ${qwenState?.llama_building ? 'animate-spin' : ''}`} />
                <span>
                  {qwenState?.llama_building
                    ? '正在编译 CUDA llama-server...'
                    : qwenState?.llama_server_installed
                    ? '升级最新版 llama.cpp 引擎'
                    : '预编译 CUDA llama-server'}
                </span>
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <span className="text-xs text-zinc-400">Qwen 模型存储位置:</span>
              <div className="inline-flex rounded-lg bg-[#0a0d14] p-1 border border-white/[0.08]">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => handleSwitchStorage('local')}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
                    qwenState?.storage_location !== 'gdrive'
                      ? 'bg-indigo-600 text-white'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  <HardDrive className="w-3.5 h-3.5" />
                  <span>Colab 高速临时盘</span>
                </button>
                <button
                  type="button"
                  disabled={busy || !gdriveMounted}
                  onClick={() => handleSwitchStorage('gdrive')}
                  title={gdriveMounted ? '将模型存入 Google Drive，下次重开 Colab 免重新下载' : '未挂载 Google Drive'}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors disabled:opacity-40 ${
                    qwenState?.storage_location === 'gdrive'
                      ? 'bg-emerald-600 text-white'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  <Cloud className="w-3.5 h-3.5" />
                  <span>Google Drive 云盘持久化</span>
                </button>
              </div>
            </div>
          </div>

          {/* Row 2: Custom Deployment Card with Mode Switcher (4-Module Split GGUF vs HF Repo) */}
          <div className="studio-card p-5 space-y-4 border-indigo-500/30">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-3.5">
              <div className="inline-flex rounded-lg bg-[#0a0d14] p-1 border border-white/[0.08]">
                <button
                  type="button"
                  onClick={() => setDeployModeTab('modular_gguf')}
                  className={`px-3.5 py-1.5 rounded-md text-xs font-semibold transition-colors ${
                    deployModeTab === 'modular_gguf'
                      ? 'bg-indigo-600 text-white'
                      : 'text-zinc-400 hover:text-white'
                  }`}
                >
                  🧩 多分片 / 四模块 GGUF 组合部署 (llama.cpp 零拷贝 · 默认 128K)
                </button>
                <button
                  type="button"
                  onClick={() => setDeployModeTab('hf_repo')}
                  className={`px-3.5 py-1.5 rounded-md text-xs font-semibold transition-colors ${
                    deployModeTab === 'hf_repo'
                      ? 'bg-indigo-600 text-white'
                      : 'text-zinc-400 hover:text-white'
                  }`}
                >
                  🧬 HuggingFace 完整微调仓库导入 (Safetensors / 单 GGUF)
                </button>
              </div>
              <span className="text-[11px] text-emerald-300/90 font-mono">
                零双倍空间拷贝 · 原地挂载分片 + Repair LoRA + 视觉 mmproj
              </span>
            </div>

            {deployModeTab === 'modular_gguf' ? (
              <form onSubmit={handleDeployModularGGUF} className="space-y-4">
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
                  {/* Slot 1: Main Model Shards */}
                  <div className="lg:col-span-7 space-y-1.5">
                    <div className="flex items-center justify-between">
                      <label className="text-xs font-medium text-zinc-200">
                        1. 主模型分片直链或云盘路径 *（每行一条，支持 2 个或更多分片）
                      </label>
                      <label className="inline-flex items-center gap-1.5 text-[11px] text-indigo-300 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={autoCompleteShards}
                          onChange={(e) => setAutoCompleteShards(e.target.checked)}
                          className="rounded border-white/20 bg-black/40 text-indigo-500"
                        />
                        <span>仅填 00001 时自动推导补齐全部分片</span>
                      </label>
                    </div>
                    <textarea
                      rows={3}
                      required
                      value={shardUrlsText}
                      onChange={(e) => setShardUrlsText(e.target.value)}
                      placeholder={`粘贴全部分片直链（每行一条），例如:\nhttps://huggingface.co/.../Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf\nhttps://huggingface.co/.../Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf`}
                      className="studio-input w-full font-mono text-xs leading-relaxed"
                    />
                  </div>

                  {/* Slots 2 & 3: Repair LoRA + Multimodal Vision mmproj */}
                  <div className="lg:col-span-5 space-y-3">
                    <div>
                      <label className="block text-xs font-medium text-zinc-200 mb-1">
                        2. Repair LoRA / 附加 GGUF LoRA 直链（可选，推荐填入）
                      </label>
                      <input
                        type="text"
                        value={loraUrlsText}
                        onChange={(e) => setLoraUrlsText(e.target.value)}
                        placeholder="如: https://huggingface.co/.../Qwen4-...-Repair-LoRA.gguf"
                        className="studio-input w-full font-mono text-xs"
                      />
                    </div>

                    <div>
                      <label className="block text-xs font-medium text-zinc-200 mb-1">
                        3. 视觉识别模块 (mmproj .gguf) 直链（可选，填入后支持看图问答）
                      </label>
                      <input
                        type="text"
                        value={mmprojUrlInput}
                        onChange={(e) => setMmprojUrlInput(e.target.value)}
                        placeholder="如: https://huggingface.co/.../mmproj-Qwen4-35B-A3B-BF16.gguf"
                        className="studio-input w-full font-mono text-xs"
                      />
                    </div>
                  </div>
                </div>

                {/* Slot 4: 128K Context, KV Cache Quantization & GPU Offload Params */}
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-12 gap-3 items-end pt-1">
                  <div className="lg:col-span-3">
                    <label className="block text-xs text-zinc-400 mb-1">自定义模型别名 (可选)</label>
                    <input
                      type="text"
                      value={ggufAliasInput}
                      onChange={(e) => setGgufAliasInput(e.target.value)}
                      placeholder="留空自动提取模型名"
                      className="studio-input w-full font-mono text-xs"
                    />
                  </div>

                  <div className="lg:col-span-3">
                    <label className="block text-xs text-zinc-300 mb-1">
                      默认上下文长度 (--ctx-size)
                    </label>
                    <select
                      value={ggufCtxSize}
                      onChange={(e) => setGgufCtxSize(Number(e.target.value))}
                      className="studio-input w-full font-mono text-xs"
                    >
                      <option value={131072}>131072 (128K 默认)</option>
                      <option value={65536}>65536 (64K)</option>
                      <option value={32768}>32768 (32K)</option>
                      <option value={16384}>16384 (16K)</option>
                    </select>
                  </div>

                  <div className="lg:col-span-2">
                    <label className="block text-xs text-zinc-400 mb-1">KV Cache 显存精度</label>
                    <select
                      value={ggufKvType}
                      onChange={(e) => setGgufKvType(e.target.value)}
                      className="studio-input w-full font-mono text-xs"
                    >
                      <option value="q8_0">q8_0 (省一半显存·推荐)</option>
                      <option value="q4_0">q4_0 (极限省显存)</option>
                      <option value="f16">f16 (原始精度)</option>
                    </select>
                  </div>

                  <div className="lg:col-span-2">
                    <label className="block text-xs text-zinc-400 mb-1">附加参数 (可选)</label>
                    <input
                      type="text"
                      value={ggufExtraArgs}
                      onChange={(e) => setGgufExtraArgs(e.target.value)}
                      placeholder="如: --n-cpu-moe 0"
                      className="studio-input w-full font-mono text-xs"
                    />
                  </div>

                  <div className="lg:col-span-2">
                    <button type="submit" disabled={busy} className="studio-btn-primary w-full">
                      <Rocket className="w-4 h-4" />
                      <span>拉取并部署</span>
                    </button>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-5 text-xs text-zinc-400">
                  <label className="inline-flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={ggufFlashAttn}
                      onChange={(e) => setGgufFlashAttn(e.target.checked)}
                      className="rounded border-white/20 bg-black/40 text-indigo-500"
                    />
                    <span>开启 Flash Attention (--flash-attn on · 128K 长上下文必备)</span>
                  </label>
                  <div className="inline-flex items-center gap-2">
                    <span>GPU 卸载层数 (-ngl):</span>
                    <input
                      type="number"
                      value={ggufNgl}
                      onChange={(e) => setGgufNgl(Number(e.target.value))}
                      className="studio-input py-0.5 px-2 w-16 text-xs font-mono text-center"
                    />
                  </div>
                </div>
              </form>
            ) : (
              <form onSubmit={handleImportCustomHF} className="space-y-4">
                <div>
                  <p className="text-xs text-zinc-400">
                    适用于拉取完整的 HuggingFace 微调 Safetensors 仓库（含外挂 PEFT LoRA）或单文件 GGUF。
                  </p>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-12 gap-3">
                  <div className="md:col-span-6">
                    <label className="block text-xs text-zinc-300 mb-1">
                      主模型 HuggingFace 仓库 ID / 链接 / 云盘路径 *
                    </label>
                    <input
                      type="text"
                      required
                      value={hfRepoInput}
                      onChange={(e) => setHfRepoInput(e.target.value)}
                      placeholder="如: your-name/qwen2.5-7b-finetune 或 /content/drive/MyDrive/my_qwen"
                      className="studio-input w-full font-mono text-xs"
                    />
                  </div>

                  <div className="md:col-span-3">
                    <label className="block text-xs text-zinc-300 mb-1">自定义模型别名</label>
                    <input
                      type="text"
                      value={hfAliasInput}
                      onChange={(e) => setHfAliasInput(e.target.value)}
                      placeholder="如: my-qwen-ft (可选)"
                      className="studio-input w-full font-mono text-xs"
                    />
                  </div>

                  <div className="md:col-span-3">
                    <label className="block text-xs text-zinc-300 mb-1">部署引擎与精度转换</label>
                    <select
                      value={hfImportMode}
                      onChange={(e) => setHfImportMode(e.target.value as any)}
                      className="studio-input w-full text-xs"
                    >
                      <option value="ollama_auto">导入 Ollama (FP16 原精度 / GGUF)</option>
                      <option value="ollama_q8_0">导入 Ollama 并量化为 Q8_0 (推荐)</option>
                      <option value="ollama_q4_K_M">导入 Ollama 并量化为 Q4_K_M (省显存)</option>
                      <option value="transformers">
                        Transformers 原生直载 (免转换·支持 LoRA/VL 微调)
                      </option>
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
                  <div className="md:col-span-5">
                    <label className="block text-xs text-zinc-400 mb-1">
                      可选：外挂 LoRA Adapter 仓库 ID 或云盘路径
                    </label>
                    <input
                      type="text"
                      value={hfAdapterInput}
                      onChange={(e) => setHfAdapterInput(e.target.value)}
                      placeholder="如: your-name/qwen-lora-adapter (完整合并权重请留空)"
                      className="studio-input w-full font-mono text-xs"
                    />
                  </div>

                  <div className="md:col-span-5">
                    <label className="block text-xs text-zinc-400 mb-1">
                      可选：内置默认 System Prompt
                    </label>
                    <input
                      type="text"
                      value={hfCustomSys}
                      onChange={(e) => setHfCustomSys(e.target.value)}
                      placeholder="可选固化至模型的系统提示词..."
                      className="studio-input w-full text-xs"
                    />
                  </div>

                  <div className="md:col-span-2">
                    <button type="submit" disabled={busy} className="studio-btn-primary w-full">
                      <span>拉取并部署</span>
                    </button>
                  </div>
                </div>

                {hfImportMode === 'transformers' && (
                  <label className="inline-flex items-center gap-2 text-xs text-zinc-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={hfLoad4Bit}
                      onChange={(e) => setHfLoad4Bit(e.target.checked)}
                      className="rounded border-white/20 bg-black/40 text-indigo-500"
                    />
                    <span>启用 bitsandbytes 4-bit (NF4) 低显存量化加载</span>
                  </label>
                )}
              </form>
            )}
          </div>

          {/* Active Deployment / Pull Tasks */}
          {qwenState?.tasks && qwenState.tasks.length > 0 && (
            <div className="studio-card p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h4 className="text-sm font-semibold text-white">模型部署与拉取进度</h4>
                {qwenState.tasks.some((t) => t.status !== 'running') && (
                  <button
                    type="button"
                    onClick={handleClearQwenTasks}
                    className="text-xs text-zinc-400 hover:text-white"
                  >
                    清理已结束记录
                  </button>
                )}
              </div>
              <div className="space-y-2.5">
                {qwenState.tasks.map((t) => (
                  <div
                    key={t.id}
                    className="bg-[#0b0e16] border border-white/[0.07] rounded-lg p-3 space-y-2"
                  >
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-semibold text-zinc-200">{t.title}</span>
                      <div className="flex items-center gap-2.5 shrink-0">
                        <span
                          className={`font-mono ${
                            t.status === 'error'
                              ? 'text-rose-400'
                              : t.status === 'cancelled'
                              ? 'text-amber-400'
                              : t.status === 'completed'
                              ? 'text-emerald-400'
                              : 'text-sky-300'
                          }`}
                        >
                          {t.status === 'completed'
                            ? '100% 已完成'
                            : t.status === 'cancelled'
                            ? '已取消'
                            : t.status === 'error'
                            ? '失败'
                            : `${t.progress}%`}
                        </span>
                        {t.status === 'running' && (
                          <button
                            type="button"
                            onClick={() => handleCancelQwenTask(t.id)}
                            className="px-2 py-0.5 rounded bg-rose-500/15 hover:bg-rose-500/25 text-rose-300 border border-rose-500/30 text-[11px]"
                          >
                            取消任务
                          </button>
                        )}
                      </div>
                    </div>
                    <div className="w-full h-1.5 bg-white/[0.06] rounded-full overflow-hidden">
                      <div
                        className={`h-full transition-all duration-300 ${
                          t.status === 'error'
                            ? 'bg-rose-500'
                            : t.status === 'cancelled'
                            ? 'bg-amber-500'
                            : t.status === 'completed'
                            ? 'bg-emerald-500'
                            : 'bg-indigo-500'
                        }`}
                        style={{ width: `${Math.max(4, t.progress)}%` }}
                      />
                    </div>
                    <div className="text-[11px] font-mono text-zinc-400 break-all">{t.detail}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Installed Qwen Models Inventory */}
          <div className="studio-card p-5 space-y-3">
            <h4 className="text-sm font-semibold text-white">
              已就绪的可对话模型 ({installedModels.length})
            </h4>
            {installedModels.length === 0 ? (
              <div className="text-xs text-zinc-500 py-5 text-center">
                当前存储位置尚无已部署的 Qwen 模型，请在上方导入你的微调仓库或在下方一键拉取官方模型
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-white/[0.08] text-zinc-400">
                      <th className="py-2 pr-4">模型名称 (API model ID)</th>
                      <th className="py-2 pr-4">推理后端</th>
                      <th className="py-2 pr-4">磁盘体积</th>
                      <th className="py-2 pr-4">当前显存状态</th>
                      <th className="py-2 text-right">操作</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05]">
                    {installedModels.map((m) => (
                      <tr key={m.name} className="hover:bg-white/[0.02]">
                        <td className="py-2.5 pr-4 font-mono text-zinc-100">{m.name}</td>
                        <td className="py-2.5 pr-4 space-x-1.5">
                          <span
                            className={`px-2 py-0.5 rounded text-[11px] ${
                              m.engine === 'llamacpp'
                                ? 'bg-emerald-500/20 text-emerald-300'
                                : m.engine === 'transformers'
                                ? 'bg-violet-500/20 text-violet-300'
                                : 'bg-indigo-500/15 text-indigo-300'
                            }`}
                          >
                            {m.engine === 'llamacpp'
                              ? `llama.cpp 零拷贝 (${m.shard_count || 1}分片${
                                  m.lora_count ? `+${m.lora_count}LoRA` : ''
                                }${m.has_mmproj ? '+视觉' : ''} · ${Math.round(
                                  (m.ctx_size || 131072) / 1024
                                )}K)`
                              : m.engine === 'transformers'
                              ? 'Transformers 原生直载'
                              : 'Ollama'}
                          </span>
                        </td>
                        <td className="py-2.5 pr-4 font-mono text-zinc-300">{m.size_gb} GB</td>
                        <td className="py-2.5 pr-4">
                          {m.loaded_in_vram ? (
                            <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300">
                              显存驻留中 ({m.vram_gb} GB)
                            </span>
                          ) : (
                            <span className="text-zinc-500">待机 (不占显存)</span>
                          )}
                        </td>
                        <td className="py-2.5 text-right space-x-3">
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedModel(m.name);
                              setSubTab('chat');
                            }}
                            className="text-indigo-400 hover:text-indigo-300 font-medium"
                          >
                            开始对话
                          </button>
                          <button
                            type="button"
                            onClick={() => handleDeleteModel(m.name)}
                            className="text-rose-400 hover:text-rose-300"
                          >
                            删除
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Dedicated One-Click Model Preset */}
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h4 className="text-sm font-semibold text-white">⚡ 专属模型一键部署</h4>
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={quickOllamaTag}
                  onChange={(e) => setQuickOllamaTag(e.target.value)}
                  placeholder="可选：输入任意其他 Ollama 标签直接拉取..."
                  className="studio-input py-1.5 text-xs font-mono w-72"
                />
                <button
                  type="button"
                  disabled={!quickOllamaTag.trim()}
                  onClick={() => handlePullTag(quickOllamaTag)}
                  className="studio-btn-secondary text-xs py-1.5"
                >
                  直接拉取
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
              {presets.map((p) => {
                const isInstalled = installedModels.some((m) => m.name === p.tag);
                return (
                  <div
                    key={p.id}
                    className="studio-card p-5 flex flex-col justify-between space-y-3 border-indigo-500/30"
                  >
                    <div>
                      <div className="flex items-start justify-between gap-2">
                        <span className="text-sm font-semibold text-white">{p.name}</span>
                        <span className="text-xs font-mono px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 shrink-0">
                          {p.size_gb} GB
                        </span>
                      </div>
                      <div className="text-[11px] text-emerald-300/90 mt-1.5 font-medium">
                        {p.vram_recommend}
                      </div>
                      <p className="text-xs text-zinc-400 mt-2 leading-relaxed">
                        {p.description}
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => {
                        if (isInstalled) {
                          setSelectedModel(p.tag);
                          setSubTab('chat');
                        } else {
                          handleDeployPreset(p);
                        }
                      }}
                      className={
                        isInstalled
                          ? 'studio-btn-secondary w-full text-xs py-2 border-emerald-500/30 text-emerald-300'
                          : 'studio-btn-primary w-full text-xs py-2'
                      }
                    >
                      <Rocket className="w-4 h-4" />
                      <span>
                        {isInstalled ? '已就绪 · 立即开始对话' : `一键拉取并部署 (${p.tag})`}
                      </span>
                    </button>
                  </div>
                );
              })}
            </div>
          </div>

          <LogTerminal
            logs={logs}
            onClear={onClearLogs}
            maxHeightClass="h-56"
            defaultSource="qwen"
          />
        </div>
      )}

      {/* ==================== TAB 3: PUBLIC OPENAI COMPATIBLE API GATEWAY ==================== */}
      {subTab === 'api' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-6 studio-card p-5 space-y-4">
            <div className="flex items-center gap-2.5">
              <Globe className="w-5 h-5 text-indigo-400" />
              <div>
                <h3 className="text-base font-semibold text-white">
                  独立公网 OpenAI 兼容网关 (:8001/v1)
                </h3>
                <p className="text-xs text-zinc-400">
                  采用端口隔离架构，仅对外暴露 <span className="font-mono">/v1/models</span> 与{' '}
                  <span className="font-mono">/v1/chat/completions</span>，绝不暴露你的管理台与私有图库
                </p>
              </div>
            </div>

            <div className="bg-[#0b0e16] border border-white/[0.08] rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-zinc-300">专属公网穿透状态</span>
                {tunnel?.status === 'running' || tunnel?.status === 'starting' ? (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => handleQwenTunnel('stop')}
                    className="studio-btn-danger text-xs py-1 px-2.5"
                  >
                    关闭 API 公网隧道
                  </button>
                ) : (
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => handleQwenTunnel('start', 'gradio')}
                      className="studio-btn-primary text-xs py-1.5"
                    >
                      开启国内直通 API (gradio.live)
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => handleQwenTunnel('start', 'cloudflare')}
                      className="studio-btn-secondary text-xs py-1.5"
                    >
                      Cloudflare 线路
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => handleQwenTunnel('start', 'localhost_run')}
                      className="studio-btn-secondary text-xs py-1.5"
                    >
                      SSH 备选线路
                    </button>
                  </div>
                )}
              </div>

              <div>
                <label className="block text-[11px] text-zinc-400 mb-1">
                  OpenAI API Base URL (填入 Cherry Studio / Cursor / 代码脚本)
                </label>
                <div className="flex items-center gap-2">
                  <input
                    readOnly
                    value={publicOpenAiBase}
                    className="studio-input flex-1 font-mono text-xs text-emerald-300"
                  />
                  <button
                    type="button"
                    onClick={() => copyToClipboard('base-url', publicOpenAiBase)}
                    className="studio-btn-secondary py-2 px-3"
                  >
                    {copiedId === 'base-url' ? (
                      <Check className="w-4 h-4 text-emerald-400" />
                    ) : (
                      <Copy className="w-4 h-4" />
                    )}
                  </button>
                </div>
              </div>
            </div>

            <div className="bg-[#0b0e16] border border-white/[0.08] rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-zinc-300 flex items-center gap-1.5">
                  <Key className="w-3.5 h-3.5 text-amber-400" />
                  API Key 鉴权密钥
                </span>
                <label className="inline-flex items-center gap-1.5 text-xs text-zinc-400 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={apiRequireKey}
                    onChange={(e) => handleUpdateApiKey(false, e.target.checked)}
                    className="rounded border-white/20 bg-black/40 text-indigo-500"
                  />
                  <span>强制校验 Bearer Key</span>
                </label>
              </div>

              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  className="studio-input flex-1 font-mono text-xs text-amber-300"
                />
                <button
                  type="button"
                  onClick={() => copyToClipboard('api-key', apiKey)}
                  className="studio-btn-secondary py-2 px-3"
                  title="复制 API Key"
                >
                  {copiedId === 'api-key' ? (
                    <Check className="w-4 h-4 text-emerald-400" />
                  ) : (
                    <Copy className="w-4 h-4" />
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => handleUpdateApiKey(false)}
                  className="studio-btn-secondary text-xs py-2"
                >
                  保存自定义
                </button>
                <button
                  type="button"
                  onClick={() => handleUpdateApiKey(true)}
                  className="studio-btn-secondary text-xs py-2"
                >
                  随机重置
                </button>
              </div>
            </div>
          </div>

          <div className="lg:col-span-6 studio-card p-5 space-y-3">
            <h3 className="text-base font-semibold text-white">外部调用代码示例 (OpenAI 标准 SDK)</h3>
            <p className="text-xs text-zinc-400">
              无论是 Ollama 模型还是你以 <span className="font-mono">Transformers 原生直载</span> 部署的微调模型，均通过同一标准接口调用：
            </p>
            <pre className="bg-[#07090e] border border-white/[0.08] rounded-xl p-4 font-mono text-xs text-zinc-200 overflow-x-auto leading-relaxed">
{`from openai import OpenAI

client = OpenAI(
    base_url="${publicOpenAiBase}",
    api_key="${apiKey || 'sk-colab-none'}",
)

resp = client.chat.completions.create(
    model="${selectedModel || 'qwen3:8b'}",
    messages=[
        {"role": "user", "content": "你好，请介绍一下你自己！"}
    ],
    stream=True,
)

for chunk in resp:
    print(chunk.choices[0].delta.content or "", end="", flush=True)`}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
};
