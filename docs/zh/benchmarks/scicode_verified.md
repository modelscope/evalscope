# SciCode-Verified

## 概述

SciCode-Verified 评估在专家修正后的 SciCode 问题上的科学代码生成能力。

## 任务描述

- **任务类型**：科学代码生成
- **输入**：以分步形式呈现的科学问题
- **输出**：每个步骤对应的 Python 代码
- **领域**：物理、数学、材料科学、生物学和化学

## 主要特点

- 版本 2.2 包含 64 个问题和 287 个评分步骤。
- 后续步骤基于先前步骤的解决方案构建。

## 评估说明

- 如果某一步骤在任一评分环境中测试通过，则该步骤视为通过。如果所有计分步骤均通过，则该问题视为通过。
- 请分别比较包含和不包含科学背景知识的运行得分。
- 使用 Docker 或预配置的 [E2B 评分模板](https://evalscope.readthedocs.io/zh-cn/latest/user_guides/sandbox.html#e2b)。

## 属性

| 属性 | 值 |
|----------|-------|
| **基准测试名称** | `scicode_verified` |
| **数据集ID** | [evalscope/SciCode-Verified](https://modelscope.cn/datasets/evalscope/SciCode-Verified/summary) |
| **论文** | [Paper](https://arxiv.org/abs/2608.04975) |
| **标签** | `Coding` |
| **指标** | `main_problem_pass_rate`, `subproblem_pass_rate` |
| **默认示例数** | 0-shot |
| **评估划分** | `test` |

## 数据统计

| 指标 | 值 |
|--------|-------|
| 总样本数 | 64 |
| 提示词长度（平均值） | 1055.95 字符 |
| 提示词长度（最小/最大） | 1055 / 1056 字符 |

## 样例示例

**子集**: `default`

```json
{
  "input": [
    {
      "id": "85ba5d1a",
      "content": "\nPROBLEM DESCRIPTION:\nYou will be provided with a description of a scientific problem. You will solve these problems by solving a sequence of *subproblems*. The solution to each subproblem may be implemented using your solutions to earlier su ... [TRUNCATED 570 chars] ... olve it as follows:\n 1. Generate scientific background required for the next step, in a comment\n 2. Implement a function to solve the problem provided, using the provided header and return line\n\nThe response must be formatted as ```python```\n"
    },
    {
      "id": "e84e5098",
      "content": "5"
    }
  ],
  "id": 0,
  "group_id": 0,
  "metadata": {
    "problem_name": "Lanczos",
    "problem_id": "5",
    "problem_description_main": "Create a function performing Lanczos Iteration. It takes a symmetric matrix A a number of iterations m and outputs a new matrix Q with orthonomal columns.",
    "problem_background_main": "Background:\nThe Lanczos iteration is the Arnoldi iteration specialized to the hermitian case. The Lanczos iteration performs a \nreduction procedure of matrix $A$ to Hessenberg form by an orthogonal similarity transformation. This similarity \n ... [TRUNCATED 457 chars] ... & \\beta_{n-1} & \\alpha_n\n\\end{bmatrix}\n\\end{equation*}\nwhere $\\alpha$ and $\\beta$ can be written as:\n$$\n\\alpha_n = h_{n,n} = q_n^TAq_n \n$$\n$$\n\\beta_n = h_{n+1,n} = q_{n+1}^T A q_n\n$$\nwhere $q_n$ are the column vector of the needed $Q$ matrix.",
    "problem_io": "\"\"\"\nInputs:\nA : Matrix, 2d array of arbitrary size M * M\nb : Vector, 1d array of arbitrary size M * 1\nm : integer, m < M\n\nOutputs:\nQ : Matrix, 2d array of size M*(m+1)\n\"\"\"",
    "required_dependencies": "import numpy as np",
    "sub_steps": [
      {
        "step_number": "5.1",
        "step_description_prompt": "Create a function performing Lanczos Iteration. It takes a symmetric matrix A a number of iterations m and outputs a new matrix Q with orthonomal columns.",
        "step_background": "Background:\nThe Lanczos iteration is the Arnoldi iteration specialized to the hermitian case. The Lanczos iteration performs a \nreduction procedure of matrix $A$ to Hessenberg form by an orthogonal similarity transformation. This similarity \n ... [TRUNCATED 457 chars] ... & \\beta_{n-1} & \\alpha_n\n\\end{bmatrix}\n\\end{equation*}\nwhere $\\alpha$ and $\\beta$ can be written as:\n$$\n\\alpha_n = h_{n,n} = q_n^TAq_n \n$$\n$$\n\\beta_n = h_{n+1,n} = q_{n+1}^T A q_n\n$$\nwhere $q_n$ are the column vector of the needed $Q$ matrix.",
        "ground_truth_code": null,
        "function_header": "def lanczos(A, b, m):\n    '''Inputs:\n    A : Matrix, 2d array of arbitrary size M * M\n    b : Vector, 1d array of arbitrary size M * 1\n    m : integer, m < M\n    Outputs:\n    Q : Matrix, 2d array of size M*(m+1)\n    '''",
        "test_cases": [
          "n = 7\nh = 1.0/n\ndiagonal = [2/h for i in range(n)]\ndiagonal_up = [-1/h for i in range(n-1)]\ndiagonal_down = [-1/h for i in range(n-1)]\nA = np.diag(diagonal) + np.diag(diagonal_up, 1) + np.diag(diagonal_down, -1)\nb = np.array([0.1,0.2,0.0,0.1,0.0,0.3,0.1])\nm = 5\nassert np.allclose(lanczos(A,b,m), target)",
          "n = 7\nh = 1.0/n\ndiagonal = [1/h for i in range(n)]\ndiagonal_up = [-0.9/h for i in range(n-1)]\ndiagonal_down = [-0.9/h for i in range(n-1)]\nA = np.diag(diagonal) + np.diag(diagonal_up, 1) + np.diag(diagonal_down, -1)\nb = np.array([0.1,10.1,0.0,0.5,0.2,0.3,0.5])\nm = 5\nassert np.allclose(lanczos(A,b,m), target)",
          "n = 7\nh = 1.0/n\ndiagonal = [1/h for i in range(n)]\ndiagonal_up = [-9/h for i in range(n-1)]\ndiagonal_down = [-9/h for i in range(n-1)]\nA = np.diag(diagonal) + np.diag(diagonal_up, 1) + np.diag(diagonal_down, -1)\nA[:, 0] = 0\nA[0, :] = 0\nA[0, 0] = 1/h\nb = np.array([0.1,0.1,0.0,10,0.0,0.1,0.1])\nm = 4\nassert np.allclose(lanczos(A,b,m), target)"
        ],
        "return_line": "    return Q"
      }
    ],
    "general_solution": null,
    "general_tests": [
      "n = 7\nh = 1.0/n\ndiagonal = [2/h for i in range(n)]\ndiagonal_up = [-1/h for i in range(n-1)]\ndiagonal_down = [-1/h for i in range(n-1)]\nA = np.diag(diagonal) + np.diag(diagonal_up, 1) + np.diag(diagonal_down, -1)\nb = np.array([0.1,0.2,0.0,0.1,0.0,0.3,0.1])\nm = 5\nassert np.allclose(lanczos(A,b,m), target)",
      "n = 7\nh = 1.0/n\ndiagonal = [1/h for i in range(n)]\ndiagonal_up = [-0.9/h for i in range(n-1)]\ndiagonal_down = [-0.9/h for i in range(n-1)]\nA = np.diag(diagonal) + np.diag(diagonal_up, 1) + np.diag(diagonal_down, -1)\nb = np.array([0.1,10.1,0.0,0.5,0.2,0.3,0.5])\nm = 5\nassert np.allclose(lanczos(A,b,m), target)",
      "n = 7\nh = 1.0/n\ndiagonal = [1/h for i in range(n)]\ndiagonal_up = [-9/h for i in range(n-1)]\ndiagonal_down = [-9/h for i in range(n-1)]\nA = np.diag(diagonal) + np.diag(diagonal_up, 1) + np.diag(diagonal_down, -1)\nA[:, 0] = 0\nA[0, :] = 0\nA[0, 0] = 1/h\nb = np.array([0.1,0.1,0.0,10,0.0,0.1,0.1])\nm = 4\nassert np.allclose(lanczos(A,b,m), target)"
    ],
    "dataset_info": {
      "dataset_id": "evalscope/SciCode-Verified",
      "revision": "2412b3af319498b46f1a880b07affb6ca5c52d66",
      "problems_test_jsonl_md5": "e107a70b4de390c25852348c19567d33",
      "test_data_cleaned_h5_md5": "32c5602f2bf08393f917f03ff0b80d40"
    }
  }
}
```

*注意：为便于显示，部分内容已截断。*

## 提示模板

**提示模板：**
```text

PROBLEM DESCRIPTION:
You will be provided with a description of a scientific problem. You will solve these problems by solving a sequence of *subproblems*. The solution to each subproblem may be implemented using your solutions to earlier subproblems. Each subproblem should be solved by providing a Python function that meets the specifications provided.

For each subproblem, you will be provided with the following
 1. a description of the subproblem
 2. a function header, which you must use in your solution implementation
 3. a return line, which you must use in your solution implementation

You must only use the following dependencies to implement your solution:
{required_dependencies}

You MUST NOT import these dependencies anywhere in the code you generate.

For each subproblem provided you must solve it as follows:
 1. Generate scientific background required for the next step, in a comment
 2. Implement a function to solve the problem provided, using the provided header and return line

The response must be formatted as ```python```

```

## 额外参数

| 参数 | 类型 | 默认值 | 描述 |
|-----------|------|---------|-------------|
| `provide_background` | `bool` | `False` | 在模型提示词中包含科学家为问题撰写的科学背景信息。 |
| `prompt_mode` | `str` | `official` | 'official'：使用官方 SciCode 模板的单轮提示词（SciCode-Verified harness）；'multi_turn'：一次对话，每个子问题一轮（evalscope scicode）。 |
| `grading_envs` | `str` | `or` | 'or'：如果步骤在 numpy 1.26.4/scipy 1.13.1 或 numpy 2.4.2/scipy 1.17.1 环境下通过则视为成功（SciCode-Verified）；'2024' 或 '2025'：仅在该特定环境下评估。 |
| `problem_ids` | `list[str]` | `[]` | 仅评估这些问题 ID（例如 ["5", "12"]）；为空时评估所有问题。 |

## 沙箱配置

此基准测试需要一个用于代码执行的沙箱环境。

```json
{
  "image": "scicode-verified-benchmark:latest",
  "tools_config": {
    "shell_executor": {},
    "python_executor": {}
  }
}
```

## 使用方法

### 使用 CLI

```bash
evalscope eval \
    --model YOUR_MODEL \
    --api-url OPENAI_API_COMPAT_URL \
    --api-key EMPTY_TOKEN \
    --datasets scicode_verified \
    --sandbox '{"enabled": true}' \
    --limit 10  # 正式评估时请删除此行
```

### 使用 Python

```python
from evalscope import run_task
from evalscope.config import TaskConfig

task_cfg = TaskConfig(
    model='YOUR_MODEL',
    api_url='OPENAI_API_COMPAT_URL',
    api_key='EMPTY_TOKEN',
    datasets=['scicode_verified'],
    sandbox={'enabled': True},
    dataset_args={
        'scicode_verified': {
            # extra_params: {}  # 使用默认额外参数
        }
    },
    limit=10,  # 正式评估时请删除此行
)

run_task(task_cfg=task_cfg)
```
