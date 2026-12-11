import type { Locale, PageSlug } from '../types';

export const productLinks: { slug: PageSlug; en: string; zh: string }[] = [
  { slug: 'get-started', en: 'Model Evaluation', zh: '模型评测' },
  { slug: 'agent', en: 'Agent & Harness', zh: 'Agent 与 Harness' },
  { slug: 'performance', en: 'Load Testing', zh: '性能压测' },
  { slug: 'visualization', en: 'Visualization', zh: '可视化' },
];

export const copy = {
  en: {
    product: 'Product',
    benchmarks: 'Benchmarks',
    research: 'Research',
    docs: 'Docs',
    github: 'GitHub',
    ai: 'Start with AI',
    home: 'Home',
    getStarted: 'Get started',
    footer: 'An open-source evaluation framework from ModelScope.',
  },
  zh: {
    product: '产品',
    benchmarks: '评测集',
    research: '研究',
    docs: '文档',
    github: 'GitHub',
    ai: '用 AI 开始评测',
    home: '首页',
    getStarted: '开始使用',
    footer: '来自魔搭社区的开源评测框架。',
  },
} satisfies Record<Locale, Record<string, string>>;

export const evaluationPrompt = {
  en: 'Use the EvalScope skill to evaluate a model through an OpenAI-compatible API on five GSM8K samples. Ask me for the model name and API base URL, and tell me which environment variable to set for the API key. Report the score and the path to the saved results.',
  zh: '请用 EvalScope Skill 通过 OpenAI 兼容 API，在 5 条 GSM8K 样本上评测一个模型。请向我确认模型名和 API 基础地址，并告诉我应在哪个环境变量中配置 API 密钥。评测完成后，给出得分和结果的保存路径。',
} satisfies Record<Locale, string>;

export const pageDescriptions = {
  en: {
    agent:
      'Evaluate AI agents with AgentLoop or supported external CLIs. Inspect tool calls, token usage, and task outcomes.',
    performance:
      'Load-test inference APIs and compare concurrency, throughput, time to first token, latency, and success rates.',
    benchmarks:
      'Browse EvalScope benchmarks by capability and category. Check task descriptions, metrics, and evaluation versions.',
    visualization:
      'Open saved EvalScope results in the local WebUI. Compare runs, inspect samples and agent traces, and read load-test charts.',
    research:
      'Explore how to validate changes in evaluation methods, check judge consistency, and study evaluator drift.',
    'get-started':
      'Run your first EvalScope evaluation with a coding agent or the command line, then review the results in the local WebUI.',
  },
  zh: {
    agent: '使用内置 AgentLoop 或接入第三方 Agent CLI 进行评测，查看工具调用、Token 用量和任务结果。',
    performance: '对推理 API 做性能压测，比较不同负载下的吞吐、首 Token 延迟、响应延迟与成功率。',
    benchmarks: '按能力和类别查找 EvalScope 评测集，查看任务说明、评分指标与评测版本。',
    visualization: '在本地 WebUI 对比 EvalScope 评测结果，查看样本、Agent 执行轨迹和压测图表。',
    research: '了解如何验证评测方法的改动、检查裁判一致性，以及研究评测漂移。',
    'get-started': '用 AI 编程助手或命令行运行第一次 EvalScope 评测，再用本地 WebUI 查看结果。',
  },
} satisfies Record<Locale, Record<PageSlug, string>>;

export function localizePath(path: '/' | `/${PageSlug}`, locale: Locale): string {
  const localized = locale === 'en' ? path : path === '/' ? '/zh/' : `/zh${path}`;
  const base = import.meta.env.BASE_URL.replace(/\/$/, '');
  return localized === '/' ? `${base}/` : `${base}${localized}`;
}

export function otherLocalePath(path: '/' | `/${PageSlug}`, locale: Locale): string {
  return localizePath(path, locale === 'en' ? 'zh' : 'en');
}

export function getStartedCliUrl(locale: Locale): string {
  return localizePath('/get-started', locale) + '#cli-quickstart';
}

export function docsUrl(locale: Locale): string {
  return locale === 'zh'
    ? 'https://evalscope.readthedocs.io/zh-cn/latest/'
    : 'https://evalscope.readthedocs.io/en/latest/';
}
