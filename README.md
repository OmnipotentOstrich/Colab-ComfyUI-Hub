# 🎨 Colab ComfyUI Hub · 云端集成管理与生图工作台

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OmnipotentOstrich/Colab-ComfyUI-Hub/blob/main/Colab_ComfyUI_Hub.ipynb)

专为 **Google Colab** 算力环境打造的独立 Web 化 ComfyUI 集成控制台与简化生图面板。采用 **「FastAPI 后端 + React 预构建静态前端 + 极简 `.ipynb` 启动器」** 架构，在 Colab 中**无需安装 Node.js 或等待前端编译**，数秒内即可拉起完整可视化界面。

---

## ✨ 核心特性

1. **一键部署与硬件自适应控制**
   * 自动检测 T4 (15GB) / L4 (24GB) / A100 (40G/80G) 等显卡型号与剩余空间，智能推荐 `--normalvram` / `--lowvram` / `--highvram` 与 `--fp16-vae` 参数。
   * 顶部常驻监控栏实时展示 GPU 显存、温度、RAM、Colab 临时磁盘与 Google Drive 容量（低空间自动高亮告警）。
   * WebSocket 实时彩色终端日志，支持一键部署/更新 ComfyUI、启停服务，以及**免中断运行中引擎的 GitHub 一键在线热更新**。
2. **管理台与原生画布的独立访问控制**
   * 默认生成高强度 **8 位字母数字安全口令 (PIN)**，内置基于 IP 的防暴力破解限流锁定机制。
   * 在 Colab 内优先通过官方代理秒开管理台与画布；原生画布公网隧道默认关闭，需要跨设备使用时可在「控制台与隧道」单独开启，通过本机 PIN 鉴权网关转发网页、API 和 WebSocket。
   * 管理台与画布的登录会话严格隔离；更换 PIN 后需重新验证，关闭 PIN 会自动断开画布公网隧道。
3. **Google Drive 混合零拷贝存储与二次开机即用**
   * **不撑爆 15GB 免费云盘**：支持自由选择默认下载至 Colab 高速临时盘或 Google Drive 持久化目录（自动记忆偏好）。
   * **核心资产自动入云**：生成图片/视频 (`output/`)、工作流 (`workflows/`)、自定义快捷应用、对话会话与配置自动持久化至 `/content/drive/MyDrive/ComfyUI_Hub/`。
   * **云盘全目录自动软链接**：开机自动将云盘 `models/*` 下全部 27+ 类模型目录（含 `diffusion_models`、`text_encoders`、`LLM` 等）通过 Linux 软链接与 `extra_model_paths.yaml` 双重映射至 ComfyUI，二次启动免重新下载。
4. **`aria2c` 16 线程极速模型中心**
   * 内置 Flux（含 FP8 与 GGUF 量化版）、SDXL、SD1.5、VAE/CLIP、ControlNet、Upscaler 精选模型市场，并支持完整 HuggingFace 文件夹型仓库下载。
   * Hugging Face 令牌仅随官方 HTTPS 请求发送（跨站跳转自动剥离凭据，防止令牌泄露），未鉴权公共链接走 `aria2c` 16 线程极速并发。
5. **Custom Nodes 插件管家、本地节点上传与云盘自动恢复**
   * 预置 10 款高频必备节点包一键批量安装，支持任意 GitHub URL 克隆，以及**从本地电脑直接上传自定义节点文件夹或 `.zip` 压缩包**。
   * 自动扫描执行 `requirements.txt` 与 `install.py` 修复依赖，并可将已装插件清单与本地私有节点自动备份至 Google Drive，下次重置 Colab 实例时一键恢复。
6. **独立 Qwen 对话与多模态部署工作台（独立于 ComfyUI）**
   * **三引擎支持**：支持独立 **Ollama**、**Transformers 原生微调/PEFT LoRA 直载**，以及针对 60GB+ 超大模型的 **四模块分片 GGUF (`00001..N` + Repair LoRA + 视觉 `mmproj`) CUDA `llama-server` 零拷贝部署**（默认 **128K 长上下文**、Flash Attention 与 Q8_0 KV Cache，编译产物自动缓存云盘）。
   * **多模态对话与生图联动**：支持深度思考折叠展示、Ctrl+V 粘贴识图反推绘画 Prompt、代码块独立复制与**一键填入简化生图台**、重新生成、下载任务中途取消与磁盘空间前置预检，以及一键清空显存让位生图。
   * **独立 `:8001/v1` OpenAI 兼容网关**：内置 SSRF 私网防护与 `sk-colab-...` 独立鉴权，可单独开启公网穿透供 Cursor / NextChat / 外部应用调用而不暴露管理台。
7. **简化版工作流生图界面 (Quick Studio)**
   * 内置标准文生图、图生图及 Flux 模板；支持上传任意 `workflow_api.json`，智能溯源提示词、模型下拉、参考图与采样器，**自动提取自定义节点原始参数供按需勾选暴露**，并支持 **WebSocket 实时潜空间采样预览帧**。
8. **多媒体输出图库与磁盘急救箱**
   * 支持图片与 MP4/WebM 视频网格预览、解析 PNG 内嵌生成参数、**零内存占用的磁盘流式 `.zip` 批量打包下载**，以及包含 ComfyUI 与 Qwen 残留分片在内的全面空间统计与一键清理。

---

## 🚀 在 Google Colab 中一键使用

1. 直接点击上方 **[Open in Colab](https://colab.research.google.com/github/OmnipotentOstrich/Colab-ComfyUI-Hub/blob/main/Colab_ComfyUI_Hub.ipynb)** 徽章（或将 [`Colab_ComfyUI_Hub.ipynb`](./Colab_ComfyUI_Hub.ipynb) 上传到 Google Colab 打开）。
2. 确认 Colab 顶部菜单「代码执行程序 -> 更改运行时类型」已开启 **GPU 硬件加速器**（T4 / L4 / A100），直接点击单元格左侧 **▶ 运行**（`REPO_URL` 已默认绑定本仓库，免手动填写）。
3. 点击输出面板的 **Colab 官方原生秒开链接** 或 **Gradio 国内直通 (`*.gradio.live`) / Cloudflare 公网链接**，输入卡片上显示的 **8 位安全访问口令 (PIN)** 即可开始使用！

### 升级与数据保护

- 更新代码后重新启动 Hub，旧版已运行的隧道需要关闭并重开。Notebook 会自动安装新增的 `aiohttp` 依赖。本地开发请重新安装 `requirements.txt`。旧设置 `auto_start_tunnel` 不会自动开启画布公网访问。如需自动开启，请在控制台勾选画布公网访问并保存。
- 如果浏览器限制嵌入式 Cookie，可以在控制台用新标签页打开画布公网链接。管理台媒体和 WebSocket 依赖同源登录 Cookie，不再接受 URL 中的会话令牌。管理台脚本仍可使用 Bearer 令牌。
- 首次关联 Drive 时，工作流按目录递归合并。内容不同的同名文件会保留为 `名称.local-1.json` 等副本。校验成功后，非空原目录保存在本机 `ComfyUI/user/default/.workflows-backup-*`。Colab 回收后临时盘上的备份会消失，请及时检查云盘。出现错误时，请查看管理台进程日志并核对原目录。
- GGUF 别名支持中文。删除仅处理当前存储位置中独立模型目录内已登记的权重，保留外部引用文件和仅通过扫描发现的模型。遇到旧版 `gguf:` 空别名、共享引用或目录异常时，先备份权重和 `registered_llamacpp_models.json`，再核对模型登记。不要删除 `gguf_bundles` 根目录。
- 如曾在旧版配置 Hugging Face 令牌后使用第三方下载地址，建议撤销旧令牌，重新配置权限受限的只读令牌。

---

## 🛠️ 自定义你的专属预设资源库

你可以直接编辑 [`presets/`](./presets) 目录下的 JSON 配置文件来定制私人默认清单：
* [`presets/models.json`](./presets/models.json)：增删默认展示的模型分类与下载源（也可直接在网页端勾选「收藏至我的预设库」）。
* [`presets/qwen_models.json`](./presets/qwen_models.json)：增删默认展示的 Qwen 官方模型预设与对话角色 System Prompt 模板。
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
python -m unittest discover -s tests -v
python -m backend.main
```
