const TOKEN_KEY = 'colab_comfy_hub_token';

type UnauthorizedHandler = () => void;
let onUnauthorized: UnauthorizedHandler | null = null;

export function registerUnauthorizedHandler(cb: UnauthorizedHandler) {
  onUnauthorized = cb;
}

export function getStoredToken(): string {
  return localStorage.getItem(TOKEN_KEY) || '';
}

export function setStoredToken(token: string) {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

export function withAuthUrl(path: string): string {
  const tok = getStoredToken();
  if (!tok) return path;
  const sep = path.includes('?') ? '&' : '?';
  return `${path}${sep}token=${encodeURIComponent(tok)}`;
}

export async function apiFetch<T = any>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers || {});
  const tok = getStoredToken();
  if (tok) {
    headers.set('Authorization', `Bearer ${tok}`);
  }
  if (!(options.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const resp = await fetch(path, {
    ...options,
    headers,
    credentials: 'include',
  });

  if (resp.status === 401) {
    if (onUnauthorized && !path.includes('/api/auth/login')) {
      onUnauthorized();
    }
    let detail = '访问未授权，请重新输入口令';
    try {
      const errBody = await resp.json();
      if (errBody?.detail) detail = errBody.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  if (!resp.ok) {
    let detail = `请求失败 (HTTP ${resp.status})`;
    try {
      const errBody = await resp.json();
      if (errBody?.detail) detail = errBody.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  return resp.json() as Promise<T>;
}

export async function downloadZipBlob(relPaths: string[] = []): Promise<void> {
  const headers = new Headers({ 'Content-Type': 'application/json' });
  const tok = getStoredToken();
  if (tok) {
    headers.set('Authorization', `Bearer ${tok}`);
  }

  const resp = await fetch('/api/gallery/zip', {
    method: 'POST',
    headers,
    credentials: 'include',
    body: JSON.stringify({ rel_paths: relPaths }),
  });

  if (!resp.ok) {
    throw new Error('生成 ZIP 压缩包失败');
  }

  const blob = await resp.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  const ts = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  a.download = `ComfyUI_Outputs_${ts}.zip`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function createRealtimeSocket(onMessage: (msg: any) => void): () => void {
  let closedByCaller = false;
  let ws: WebSocket | null = null;
  let retryTimer: number | undefined;

  const connect = () => {
    if (closedByCaller) return;
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const tok = getStoredToken();
    const qs = tok ? `?token=${encodeURIComponent(tok)}` : '';
    ws = new WebSocket(`${proto}//${window.location.host}/api/ws${qs}`);

    ws.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        onMessage(data);
      } catch {
        // ignore malformed frame
      }
    };

    ws.onclose = (ev) => {
      if (ev.code === 4401) {
        if (onUnauthorized) onUnauthorized();
        return;
      }
      if (!closedByCaller) {
        retryTimer = window.setTimeout(connect, 2500);
      }
    };
  };

  connect();

  return () => {
    closedByCaller = true;
    if (retryTimer) window.clearTimeout(retryTimer);
    if (ws && ws.readyState <= WebSocket.OPEN) {
      ws.close();
    }
  };
}
