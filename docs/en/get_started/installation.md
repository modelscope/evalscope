# Installation

EvalScope requires **Python 3.11 or later** (**Python 3.12+** is recommended for high-concurrency `evalscope perf` stress testing). Install the PyPI package to evaluate models or view reports. Install from source if you plan to modify EvalScope.

## Method 1. Installing via pip

If you need a new Python environment, you can create one with conda.

```shell
conda create -n evalscope python=3.12
conda activate evalscope
```

Install EvalScope and check the version. Once the command prints a version number, follow the [quick start](basic_usage.md) to run your first evaluation.

```shell
pip install evalscope
evalscope --version
```

Install only the extras you need. The PyPI package includes the dashboard files. Install the `service` extra to [start the dashboard](visualization.md).

| Feature | Install command |
| --- | --- |
| Load testing | `pip install 'evalscope[perf]'` |
| Dashboard and REST API | `pip install 'evalscope[service]'` |
| Image generation and editing | `pip install 'evalscope[aigc]'` |
| OpenCompass | `pip install 'evalscope[opencompass]'` |
| VLMEvalKit | `pip install 'evalscope[vlmeval]'` |
| RAG, embeddings and reranking | `pip install 'evalscope[rag]'` |
| All features listed above | `pip install 'evalscope[all]'` |

## Method 2. Installing from source

Use an editable install from the repository root so changes to Python files take effect without reinstalling.

```shell
git clone https://github.com/modelscope/evalscope.git
cd evalscope
pip install -e .
evalscope --version
```

Install any extras from the same directory.

| Feature | Install command |
| --- | --- |
| Load testing | `pip install -e '.[perf]'` |
| Dashboard and REST API | `pip install -e '.[service]'` |
| Image generation and editing | `pip install -e '.[aigc]'` |
| OpenCompass | `pip install -e '.[opencompass]'` |
| VLMEvalKit | `pip install -e '.[vlmeval]'` |
| RAG, embeddings and reranking | `pip install -e '.[rag]'` |
| All features listed above | `pip install -e '.[all]'` |

**To use the dashboard from source**, install the `service` extra and build the frontend. We recommend Node.js 22.x (22.12 or later). With npm and Make installed, run these commands from the repository root. You can skip the build if you only need the REST API.

```shell
make web-build
evalscope service --host 127.0.0.1
```

Open the dashboard URL printed in the terminal. If the service starts but the page returns 404, check for `evalscope/web/dist/index.html`. Restart the service after a successful build.

## Docker Image

You can also use the [ModelScope images with EvalScope preinstalled](https://modelscope.cn/docs/intro/environment-setup#%E6%9C%80%E6%96%B0%E9%95%9C%E5%83%8F).

```{note}
For experiments that require version 0.4.3 or earlier, run `pip install 'llmuses<=0.4.3'` and import from `llmuses`.
```
