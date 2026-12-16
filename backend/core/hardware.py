import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

from backend.core.config import IS_COLAB, WORKSPACE_ROOT, settings_manager


def _bytes_to_gb(num_bytes: float) -> float:
    return round(num_bytes / (1024 ** 3), 2)


def probe_gpu() -> Dict[str, Any]:
    """Probe NVIDIA GPU via nvidia-smi without loading PyTorch into the manager process."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return {
            "available": False,
            "name": "未检测到 NVIDIA GPU (CPU 模式)",
            "vram_total_mb": 0,
            "vram_used_mb": 0,
            "vram_free_mb": 0,
            "vram_percent": 0.0,
            "utilization_percent": 0.0,
            "temperature_c": None,
            "tier": "cpu",
        }

    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(proc.stderr.strip() or "nvidia-smi empty output")

        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0]
        total_mb = float(parts[1]) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else 0.0
        used_mb = float(parts[2]) if len(parts) > 2 and parts[2].replace(".", "", 1).isdigit() else 0.0
        free_mb = float(parts[3]) if len(parts) > 3 and parts[3].replace(".", "", 1).isdigit() else max(0.0, total_mb - used_mb)
        util = float(parts[4]) if len(parts) > 4 and parts[4].replace(".", "", 1).isdigit() else 0.0
        temp = float(parts[5]) if len(parts) > 5 and parts[5].replace(".", "", 1).isdigit() else None

        vram_gb = total_mb / 1024.0
        upper_name = name.upper()
        if "A100" in upper_name or "H100" in upper_name or vram_gb >= 36:
            tier = "high_hpc"
        elif "L4" in upper_name or "3090" in upper_name or "4090" in upper_name or vram_gb >= 21:
            tier = "pro_24g"
        elif "T4" in upper_name or vram_gb >= 13:
            tier = "colab_t4"
        else:
            tier = "low_vram"

        return {
            "available": True,
            "name": name,
            "vram_total_mb": round(total_mb),
            "vram_used_mb": round(used_mb),
            "vram_free_mb": round(free_mb),
            "vram_total_gb": round(total_mb / 1024.0, 1),
            "vram_used_gb": round(used_mb / 1024.0, 1),
            "vram_percent": round((used_mb / total_mb * 100.0) if total_mb > 0 else 0.0, 1),
            "utilization_percent": round(util, 1),
            "temperature_c": round(temp) if temp is not None else None,
            "tier": tier,
        }
    except Exception:
        return {
            "available": False,
            "name": "GPU 状态读取失败 / CPU 模式",
            "vram_total_mb": 0,
            "vram_used_mb": 0,
            "vram_free_mb": 0,
            "vram_percent": 0.0,
            "utilization_percent": 0.0,
            "temperature_c": None,
            "tier": "cpu",
        }


def recommend_comfy_flags(gpu_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    gpu = gpu_info or probe_gpu()
    tier = gpu.get("tier", "cpu")
    if tier == "high_hpc":
        return {
            "vram_mode": "highvram",
            "fp16_vae": False,
            "summary": "检测到 A100/大显存级 GPU：推荐开启 --highvram 常驻显存加速推理",
            "recommended_flags": ["--highvram"],
        }
    if tier == "pro_24g":
        return {
            "vram_mode": "normalvram",
            "fp16_vae": True,
            "summary": "检测到 L4 / 24GB 级 GPU：推荐 --normalvram --fp16-vae，通吃 Flux 与视频工作流",
            "recommended_flags": ["--normalvram", "--fp16-vae"],
        }
    if tier == "colab_t4":
        return {
            "vram_mode": "normalvram",
            "fp16_vae": True,
            "summary": "检测到 T4 (15GB 显存)：推荐 --normalvram --fp16-vae（若跑大型 Flux/视频报错 OOM 可切换为 --lowvram）",
            "recommended_flags": ["--normalvram", "--fp16-vae"],
        }
    if tier == "low_vram":
        return {
            "vram_mode": "lowvram",
            "fp16_vae": True,
            "summary": "检测到中小显存 GPU：推荐开启 --lowvram --fp16-vae 防止爆显存",
            "recommended_flags": ["--lowvram", "--fp16-vae"],
        }
    return {
        "vram_mode": "cpu",
        "fp16_vae": False,
        "summary": "当前无可用 GPU，将使用 --cpu 模式运行（Colab 用户请确认运行时已启用 GPU 硬件加速器）",
        "recommended_flags": ["--cpu"],
    }


def _disk_stats(path: Path) -> Optional[Dict[str, Any]]:
    try:
        target = path if path.exists() else path.parent
        if not target.exists():
            return None
        usage = shutil.disk_usage(str(target))
        free_gb = _bytes_to_gb(usage.free)
        total_gb = _bytes_to_gb(usage.total)
        used_gb = _bytes_to_gb(usage.used)
        pct = round((usage.used / usage.total * 100.0) if usage.total > 0 else 0.0, 1)
        level = "ok"
        if free_gb < 3.0:
            level = "critical"
        elif free_gb < 8.0:
            level = "warning"
        return {
            "path": str(path),
            "total_gb": total_gb,
            "used_gb": used_gb,
            "free_gb": free_gb,
            "percent": pct,
            "alert_level": level,
        }
    except Exception:
        return None


_TELEMETRY_LOCK = threading.Lock()
_CACHED_TELEMETRY: Optional[Dict[str, Any]] = None
_CACHED_TS: float = 0.0


def get_cached_telemetry(max_age: float = 2.2) -> Dict[str, Any]:
    global _CACHED_TELEMETRY, _CACHED_TS
    now = time.time()
    with _TELEMETRY_LOCK:
        if _CACHED_TELEMETRY is not None and (now - _CACHED_TS) < max_age:
            return _CACHED_TELEMETRY
    fresh = get_system_telemetry()
    with _TELEMETRY_LOCK:
        _CACHED_TELEMETRY = fresh
        _CACHED_TS = time.time()
    return fresh


def get_system_telemetry() -> Dict[str, Any]:
    WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
    gpu = probe_gpu()
    vm = psutil.virtual_memory()
    cpu_pct = psutil.cpu_percent(interval=None)
    local_disk = _disk_stats(WORKSPACE_ROOT)
    gdrive_disk = _disk_stats(settings_manager.gdrive_hub_dir) if settings_manager.gdrive_available else None

    alerts: List[Dict[str, str]] = []
    if not gpu["available"] and IS_COLAB:
        alerts.append(
            {
                "level": "warning",
                "message": "当前 Colab 实例未挂载 GPU！建议在 Colab 顶部菜单切换至 T4 / L4 / A100 GPU 运行时。",
            }
        )
    if local_disk and local_disk["alert_level"] == "critical":
        alerts.append(
            {
                "level": "critical",
                "message": f"Colab 临时磁盘剩余不足 {local_disk['free_gb']} GB！请前往「图库与空间」清理缓存或移除闲置模型。",
            }
        )
    elif local_disk and local_disk["alert_level"] == "warning":
        alerts.append(
            {
                "level": "warning",
                "message": f"Colab 临时磁盘仅剩 {local_disk['free_gb']} GB，下载大型模型前请注意空间余量。",
            }
        )
    if gdrive_disk and gdrive_disk["free_gb"] < 1.5:
        alerts.append(
            {
                "level": "warning",
                "message": f"Google Drive 云盘剩余空间仅 {gdrive_disk['free_gb']} GB，可能影响高清大图或视频持久化保存。",
            }
        )

    return {
        "is_colab": IS_COLAB,
        "os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "cpu_percent": round(cpu_pct, 1),
        "ram": {
            "total_gb": _bytes_to_gb(vm.total),
            "used_gb": _bytes_to_gb(vm.used),
            "free_gb": _bytes_to_gb(vm.available),
            "percent": round(vm.percent, 1),
        },
        "gpu": gpu,
        "recommendation": recommend_comfy_flags(gpu),
        "local_disk": local_disk,
        "gdrive_disk": gdrive_disk,
        "gdrive_mounted": settings_manager.gdrive_available,
        "alerts": alerts,
    }
