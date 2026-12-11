export type Locale = 'en' | 'zh';

export const pageSlugs = ['agent', 'performance', 'benchmarks', 'visualization', 'research', 'get-started'] as const;
export type PageSlug = (typeof pageSlugs)[number];
export type ClaimStatus = 'today' | 'exploring' | 'external';

export interface BenchmarkRecord {
  name: string;
  slug: string;
  evaluationVersion: string;
  category: string;
  metricSummary: string;
  taskType: string;
  summary: string;
  summaryLang: Locale;
  tags: string[];
  searchText: string;
}
