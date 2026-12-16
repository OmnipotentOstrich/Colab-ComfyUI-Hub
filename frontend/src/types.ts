export type NavTab = 'dashboard' | 'qwen' | 'studio' | 'models' | 'nodes' | 'workspace' | 'gallery';

export interface GpuTelemetry {
  available: boolean;
  name: string;
  vram_total_mb: number;
  vram_used_mb: number;
  vram_free_mb: number;
  vram_total_gb?: number;
  vram_used_gb?: number;
  vram_percent: number;
  utilization_percent: number;
  temperature_c: number | null;
  tier: string;
}

export interface DiskStats {
  path: string;
  total_gb: number;
  used_gb: number;
  free_gb: number;
  percent: number;
  alert_level: 'ok' | 'warning' | 'critical';
}

export interface SystemTelemetry {
  is_colab: boolean;
  os: string;
  python_version: string;
  cpu_percent: number;
  ram: {
    total_gb: number;
    used_gb: number;
    free_gb: number;
    percent: number;
  };
  gpu: GpuTelemetry;
  recommendation: {
    vram_mode: string;
    fp16_vae: boolean;
    summary: string;
    recommended_flags: string[];
  };
  local_disk: DiskStats | null;
  gdrive_disk: DiskStats | null;
  gdrive_mounted: boolean;
  alerts: Array<{ level: 'warning' | 'critical'; message: string }>;
}

export interface TunnelInfo {
  name: string;
  local_port: number;
  provider?: string;
  status: 'stopped' | 'starting' | 'running' | 'error';
  public_url: string | null;
  colab_proxy_url?: string | null;
  error: string | null;
  started_at: number | null;
  pid: number | null;
  recent_logs?: string[];
}

export interface TunnelsState {
  hub: TunnelInfo;
  comfy: TunnelInfo;
  qwen?: TunnelInfo;
  local_hub_url: string;
  local_comfy_url: string;
  local_qwen_api_url?: string;
}

export interface QwenInstalledModel {
  name: string;
  engine: 'ollama' | 'transformers' | 'llamacpp';
  size_gb: number;
  loaded_in_vram: boolean;
  vram_gb: number;
  vision: boolean;
  ctx_size?: number;
  shard_count?: number;
  lora_count?: number;
  has_mmproj?: boolean;
  model_path?: string;
  adapter_path?: string | null;
}

export interface QwenTask {
  id: string;
  title: string;
  status: 'running' | 'completed' | 'error' | 'cancelled';
  progress: number;
  detail: string;
  created_at: number;
}

export interface QwenState {
  ollama_installed: boolean;
  ollama_ready: boolean;
  llama_server_installed?: boolean;
  llama_server_ready?: boolean;
  llama_building?: boolean;
  status: 'stopped' | 'installing' | 'starting' | 'running' | 'error';
  last_error: string | null;
  storage_location: 'local' | 'gdrive';
  storage_dir: string;
  installed_models: QwenInstalledModel[];
  loaded_vram_total_gb: number;
  tasks: QwenTask[];
}

export interface QwenPreset {
  id: string;
  name: string;
  tag: string;
  engine?: 'ollama' | 'llamacpp';
  alias?: string;
  shard_urls?: string[];
  lora_urls?: string[];
  mmproj_url?: string;
  ctx_size?: number;
  kv_cache_type?: string;
  flash_attn?: boolean;
  n_gpu_layers?: number;
  size_gb: number;
  vram_recommend: string;
  vision: boolean;
  thinking: boolean;
  description: string;
}

export interface QwenRolePreset {
  id: string;
  name: string;
  system_prompt: string;
}

export interface QwenChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
  thinking?: string;
  images?: string[];
}

export interface ComfyStatus {
  installed: boolean;
  comfy_dir: string;
  git_commit: string | null;
  status: 'stopped' | 'installing' | 'starting' | 'running' | 'error';
  pid: number | null;
  started_at: number | null;
  last_error: string | null;
  active_args: string[];
  planned_args: string[];
  port: number;
  tunnel: TunnelInfo;
}

export interface HubSettings {
  comfy_extra_args: string;
  vram_mode: string;
  fp16_vae: boolean;
  disable_mmap_on_gdrive?: boolean;
  enable_gdrive_models: boolean;
  enable_gdrive_output: boolean;
  enable_gdrive_nodes?: boolean;
  auto_start_tunnel: boolean;
  auto_start_comfy_tunnel: boolean;
  default_download_target: 'local' | 'gdrive';
  has_hf_token: boolean;
  hf_token_preview: string;
  has_civitai_token: boolean;
  civitai_token_preview: string;
  gdrive_mounted: boolean;
  gdrive_hub_path: string;
}

export interface LogEntry {
  seq: number;
  ts: number;
  source: string;
  level: string;
  text: string;
}

export interface DownloadTask {
  id: string;
  title: string;
  url: string;
  subdir: string;
  filename: string;
  target_location: 'local' | 'gdrive';
  preset_id?: string | null;
  status: 'queued' | 'downloading' | 'completed' | 'error' | 'cancelled';
  progress: number;
  downloaded_text: string;
  total_text: string;
  speed_text: string;
  eta_text: string;
  engine: string;
  error: string | null;
  dest_path: string | null;
  created_at: number;
  finished_at: number | null;
}

export interface ModelPreset {
  id: string;
  name: string;
  category: string;
  subdir: string;
  filename: string;
  url: string;
  size_gb: number;
  vram_recommend: string;
  requires_auth: boolean;
  source: string;
  description: string;
  installed?: boolean;
  installed_location?: 'local' | 'gdrive' | null;
  is_custom?: boolean;
}

export interface InstalledModel {
  subdir: string;
  filename: string;
  location: 'local' | 'gdrive';
  size_mb: number;
  size_gb: number;
  modified_at: number;
  full_path: string;
}

export interface CustomNodePreset {
  id: string;
  name: string;
  repo_url: string;
  folder_name: string;
  recommended: boolean;
  tags: string[];
  description: string;
  installed: boolean;
  enabled: boolean;
  busy_action?: string | null;
}

export interface InstalledCustomNode {
  folder_name: string;
  base_name: string;
  enabled: boolean;
  source_type?: 'git' | 'local';
  backed_up?: boolean;
  remote_url: string | null;
  commit: string | null;
  has_requirements: boolean;
  busy_action?: string | null;
}

export interface GdriveNodesSyncInfo {
  available: boolean;
  enabled: boolean;
  git_count: number;
  local_zip_count: number;
  backup_dir: string | null;
}

export interface WorkflowField {
  key: string;
  node_id: string;
  node_title: string;
  class_type: string;
  input_key: string;
  label: string;
  field_type: 'textarea' | 'text' | 'integer' | 'float' | 'seed' | 'select' | 'model_select' | 'image' | 'boolean';
  default: any;
  group: string;
  order: number;
  exposed: boolean;
  options?: string[];
  model_subdir?: string;
  min?: number;
  max?: number;
  step?: number;
}

export interface QuickApp {
  id: string;
  name: string;
  description: string;
  builtin: boolean;
  fields: WorkflowField[];
  node_count: number;
}

export interface StudioJobOutput {
  filename: string;
  subfolder: string;
  rel_path: string;
  storage_type: string;
  preview_url: string;
}

export interface StudioJob {
  prompt_id: string;
  status: 'queued' | 'running' | 'completed' | 'error';
  progress: number;
  step: number;
  max_steps: number;
  current_node: string | null;
  current_node_title: string;
  used_seeds: Record<string, number>;
  live_preview?: string | null;
  outputs: StudioJobOutput[];
  error: string | null;
  started_at: number;
}

export interface GalleryItem {
  rel_path: string;
  filename: string;
  kind: 'image' | 'video';
  ext: string;
  size_kb: number;
  size_mb: number;
  created_at: number;
  url: string;
}

export interface StorageBreakdownItem {
  key: string;
  label: string;
  size_mb: number;
  size_gb: number;
  location: 'local' | 'gdrive';
  cleanable: boolean;
}
