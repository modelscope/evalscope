import fs from 'node:fs';
import path from 'node:path';

import benchmarkVersions from '../data/benchmark-versions.json';
import type { BenchmarkRecord, Locale } from '../types';

const evaluationVersions: Record<string, string> = benchmarkVersions;

function text(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

function fieldFromDescription(description: string, field: string): string {
  const match = description.match(new RegExp(`^-\\s*(?:\\*\\*)?${field}(?:\\*\\*)?[:：]\\s*(.+)$`, 'im'));
  return match ? plainMarkdown(match[1]) : '';
}

function plainMarkdown(markdown: string): string {
  return markdown
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/\*\*([^*]+)\*\*|`([^`]+)`/g, '$1$2')
    .replace(/\s+/g, ' ')
    .trim();
}

function overviewFromDescription(description: string): string {
  const overview = description.match(/(?:^|\n)## (?:Overview|概述)[^\S\n]*\n([\s\S]*?)(?=\n## |$)/i)?.[1] ?? '';
  const plain = plainMarkdown(overview);
  if (plain.length <= 260) return plain;
  return `${plain.slice(0, 257).trimEnd()}…`;
}

function metricNames(value: unknown): string[] {
  if (typeof value === 'string') return [value];
  if (Array.isArray(value)) return value.flatMap(metricNames);
  if (value && typeof value === 'object') return Object.keys(value as Record<string, unknown>);
  return [];
}

const metricLabels: Record<string, Record<Locale, string>> = {
  accuracy: { en: 'Accuracy', zh: '准确率' },
  exact_match: { en: 'Exact match', zh: '完全匹配' },
  pass_rate: { en: 'Pass rate', zh: '通过率' },
  success_rate: { en: 'Success rate', zh: '成功率' },
  f1: { en: 'F1 score', zh: 'F1 分数' },
  bleu: { en: 'BLEU score', zh: 'BLEU 分数' },
  rouge_l: { en: 'ROUGE-L score', zh: 'ROUGE-L 分数' },
  process_acc: { en: 'Process accuracy', zh: '过程准确率' },
};

function describeMetrics(metrics: string[], locale: Locale): string {
  return metrics
    .slice(0, 2)
    .map((metric) => metricLabels[metric.toLowerCase()]?.[locale] ?? metric)
    .join(' · ');
}

function getCategory(name: string, meta: Record<string, unknown>): string {
  const declared = text(meta.category).toLowerCase();
  if (declared === 'llm') return 'LLM';
  if (declared === 'vlm') return 'VLM';
  if (declared === 'agent') return 'Agent';
  if (declared === 'aigc') return 'AIGC';
  const haystack = `${name} ${text(meta.task_type)} ${text(meta.modalities)} ${text(meta.description)}`.toLowerCase();
  if (haystack.includes('agent') || haystack.includes('tool') || haystack.includes('function')) return 'Agent';
  if (
    haystack.includes('image') ||
    haystack.includes('vision') ||
    haystack.includes('video') ||
    haystack.includes('multimodal')
  )
    return 'VLM';
  if (haystack.includes('generation') || haystack.includes('aigc') || haystack.includes('edit')) return 'AIGC';
  return 'LLM';
}

export function getBenchmarkCatalog(locale: Locale = 'en'): BenchmarkRecord[] {
  const sourceRoot = process.env.EVALSCOPE_SOURCE_ROOT ?? path.resolve(process.cwd(), '..');
  const metaDir = path.join(sourceRoot, 'evalscope', 'benchmarks', '_meta');
  const names = fs
    .readdirSync(metaDir)
    .filter((file) => file.endsWith('.json'))
    .sort();
  return names.map((file) => {
    const raw = JSON.parse(fs.readFileSync(path.join(metaDir, file), 'utf8')) as {
      meta?: Record<string, unknown>;
      readme?: Partial<Record<Locale, string>>;
    };
    const meta = raw.meta ?? {};
    const slug = file.replace(/\.json$/, '');
    const name = text(meta.pretty_name) || text(meta.name) || slug;
    const metrics = metricNames(meta.metrics);
    const description = text(meta.description);
    const chineseDescription = text(raw.readme?.zh);
    const tags = Array.isArray(meta.tags) ? meta.tags.map(text).filter(Boolean) : [];
    const category = getCategory(name, meta);
    const taskEn = text(meta.task_type) || fieldFromDescription(description, 'Task Type');
    const taskZh = fieldFromDescription(chineseDescription, '任务类型');
    const summaryEn = overviewFromDescription(description);
    const summaryZh = overviewFromDescription(chineseDescription);
    const metricsEn = describeMetrics(metrics, 'en');
    const metricsZh = describeMetrics(metrics, 'zh');
    return {
      name,
      slug,
      evaluationVersion: evaluationVersions[slug] ?? '',
      category,
      metricSummary: locale === 'zh' ? metricsZh : metricsEn,
      taskType: locale === 'zh' ? taskZh : taskEn,
      summary: locale === 'zh' ? summaryZh || summaryEn : summaryEn,
      summaryLang: locale === 'zh' && !summaryZh ? 'en' : locale,
      tags,
      searchText: [
        name,
        slug,
        category,
        ...metrics,
        metricsEn,
        metricsZh,
        taskEn,
        taskZh,
        summaryEn,
        summaryZh,
        ...tags,
      ]
        .join(' ')
        .toLowerCase(),
    };
  });
}
