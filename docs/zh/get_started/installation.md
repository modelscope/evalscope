# 安装

EvalScope 需要 **Python 3.11 或更高版本**（高并发 `evalscope perf` 压测建议使用 **Python 3.12+**）。评测模型或查看报告，推荐用 pip 安装发布包。要修改框架代码，请从源码安装。

## 方式1. 使用 pip 安装（推荐）

如果还没有合适的 Python 环境，可以用 conda 创建一个。

```shell
conda create -n evalscope python=3.12
conda activate evalscope
```

安装后检查版本。看到版本号就可以按[快速上手](basic_usage.md)运行第一次评测。

```shell
pip install evalscope
evalscope --version
```

按需安装以下扩展。发布包已包含前端文件，安装 `service` 后即可[启动仪表盘](visualization.md)。

| 功能 | 安装命令 |
| --- | --- |
| 推理性能压测 | `pip install 'evalscope[perf]'` |
| 网页仪表盘与 REST API | `pip install 'evalscope[service]'` |
| 图像生成与编辑 | `pip install 'evalscope[aigc]'` |
| OpenCompass | `pip install 'evalscope[opencompass]'` |
| VLMEvalKit | `pip install 'evalscope[vlmeval]'` |
| RAG、Embedding 与重排 | `pip install 'evalscope[rag]'` |
| 以上全部功能 | `pip install 'evalscope[all]'` |

## 方式2. 使用源码安装

在仓库根目录以可编辑模式安装。修改 Python 源码后无需重新安装。

```shell
git clone https://github.com/modelscope/evalscope.git
cd evalscope
pip install -e .
evalscope --version
```

在同一目录按需安装扩展。

| 功能 | 安装命令 |
| --- | --- |
| 推理性能压测 | `pip install -e '.[perf]'` |
| 网页仪表盘与 REST API | `pip install -e '.[service]'` |
| 图像生成与编辑 | `pip install -e '.[aigc]'` |
| OpenCompass | `pip install -e '.[opencompass]'` |
| VLMEvalKit | `pip install -e '.[vlmeval]'` |
| RAG、Embedding 与重排 | `pip install -e '.[rag]'` |
| 以上全部功能 | `pip install -e '.[all]'` |

**从源码启动仪表盘**时，安装 `service` 后还要构建前端。建议使用 Node.js 22.x（22.12 或更高版本）。准备好 npm 和 Make 后，在仓库根目录运行以下命令。只使用 REST API 可以跳过构建。

```shell
make web-build
evalscope service --host 127.0.0.1
```

打开终端打印的仪表盘地址。如果服务已启动但页面返回 404，请检查 `evalscope/web/dist/index.html` 是否存在。构建成功后重启服务。

## 镜像

也可以使用预装 EvalScope 的 [ModelScope 官方镜像](https://modelscope.cn/docs/intro/environment-setup#%E6%9C%80%E6%96%B0%E9%95%9C%E5%83%8F)。

```{note}
复现 0.4.3 或更早版本的实验时，请使用旧包名，运行 `pip install 'llmuses<=0.4.3'`，并从 `llmuses` 导入。
```
