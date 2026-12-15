# 🎨 Colab ComfyUI Hub · 云端集成管理与生图工作台

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmnipotentOstrich/Colab-ComfyUI-Hub/blob/main/Colab_ComfyUI_Hub.ipynb)

专为 **Google Colab** 算力环境打造的独立 Web 化 ComfyUI 集成控制台与简化生图面板。采用 **「FastAPI 后端 + React 预构建静态前端 + 极简 `.ipynb` 启动器」** 架构，在 Colab 中**无需安装 Node.js 或等待前端编译**，数秒内即可拉起完整可视化界面。

---

## ✨ 核心特性

1. **一键部署与硬件自适应控制**
   * 自动检测 T4 (15GB) / L4 (24GB) / A100 (40G/80G) 等显卡型号与剩余空间，智能推荐 `--normalvram` / `--lowvram` / `--highvram` 与 `--fp16-vae` 参数。
   * 顶部常驻监控栏实时展示 GPU 显存、温度、RAM、Colab 临时磁盘与 Google Drive 容量（低空间自动高亮告警）。
   * WebSocket 实时彩色终端日志，支持一键部署/更新 ComfyUI、启停与重启服务。
2. **双 Cloudflare 独立穿透隧道 + PIN 码安全锁**
   * 管理台 (`:8000`) 与原生 ComfyUI (`:8188`) 各自拥有独立的 `trycloudflare.com` HTTPS 隧道，彻底规避子路径反代导致第三方插件（如 Manager、Impact Pack 等）静态资源失效的问题。
   * 支持在管理台内通过全屏 `iframe` 无缝切换原生节点画布，或新标签页独立全屏打开。
   * 内置 **访问口令 (Access PIN)** 锁屏保护，防止公网随机链接意外外泄。
3. **Google Drive 混合零拷贝存储引擎**
   * **不撑爆 15GB 免费云盘**：大模型默认高速下载至 Colab 临时盘 (`/content/ComfyUI/models`)，读写速度最快。
   * **核心资产自动入云**：生成图片/视频 (`output/`)、工作流、自定义快捷应用与鉴权配置自动持久化至 `/content/drive/MyDrive/ComfyUI_Hub/`。
   * **零拷贝共享模型库**：自动生成 `extra_model_paths.yaml`，直接挂载云盘中已有的模型文件夹，免去软链维护与误删风险，同时支持将临时盘模型一键转存至云盘。
4. **`aria2c` 16 线程极速模型中心**
   * 内置 Flux（含适合 T4 的 FP8 与 GGUF Q4 量化版）、SDXL、SD1.5、VAE/CLIP、ControlNet、Upscaler 精选模型市场。
   * 支持配置 HuggingFace Token 与 Civitai API Key（自动修正 HF `/blob/` 网页链接，并预解析 Civitai 307 CDN 重定向提取真实文件名）。
5. **Custom Nodes 插件管家与依赖修复**
   * 预置 10 款高频必备节点包一键批量安装，支持输入任意 GitHub URL 克隆，并自动扫描执行 `requirements.txt` 与 `install.py` 修复依赖。
6. **简化版工作流生图界面 (Quick Studio)**
   * 内置标准文生图、图生图及 Flux FP8 模板；同时支持上传任意从 ComfyUI 导出的 `workflow_api.json`，智能溯源正/负向提示词、模型下拉、参考图上传与采样参数，保存为专属快捷应用。
7. **多媒体输出图库与磁盘急救箱**
   * 支持图片与 MP4/WebM 视频网格预览、解析 PNG 内嵌生成参数（提示词/Seed/模型）、多选一键打包 `.zip` 导出，以及一键清理运行时缓存防止 Colab 爆盘断连。

---

## 🚀 在 Google Colab 中一键使用

1. 直接点击上方 **[Open in Colab](https://colab.research.google.com/github/OmnipotentOstrich/Colab-ComfyUI-Hub/blob/main/Colab_ComfyUI_Hub.ipynb)** 徽章（或将 [`Colab_ComfyUI_Hub.ipynb`](./Colab_ComfyUI_Hub.ipynb) 上传到 Google Colab 打开）。
2. 确认 Colab 顶部菜单「代码执行程序 -> 更改运行时类型」已开启 **GPU 硬件加速器**（T4 / L4 / A100），直接点击单元格左侧 **▶ 运行**（`REPO_URL` 已默认绑定本仓库，免手动填写）。
3. 点击输出面板生成的 **Cloudflare HTTPS 链接**，输入卡片上显示的 **6 位访问口令 (PIN)** 即可开始使用！

---

## 🛠️ 自定义你的专属预设资源库

你可以直接编辑 [`presets/`](./presets) 目录下的 JSON 配置文件来定制私人默认清单：
* [`presets/models.json`](./presets/models.json)：增删默认展示的模型分类与下载源（也可直接在网页端勾选「收藏至我的预设库」）。
* [`presets/custom_nodes.json`](./presets/custom_nodes.json)：增删常用推荐 Custom Nodes 插件列表。
* [`presets/workflows/`](./presets/workflows)：放入内置的标准 ComfyUI API 格式工作流模板。

---

## 💻 本地开发与二次构建说明

若你修改了 `frontend/` 下的前端源码，只需在本地重新编译静态资源并提交即可：

```bash
# 1. 编译前端静态产物至 backend/static/
cd frontend
npm install
npm run build

# 2. 本地启动后端联调测试 (默认监听 http://127.0.0.1:8000)
cd ..
pip install -r requirements.txt
python -m backend.main
```
