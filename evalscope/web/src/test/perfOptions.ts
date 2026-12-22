const dataset = {
  fields: ['parallel', 'number', 'rate', 'min_tokens', 'max_tokens', 'min_prompt_length', 'max_prompt_length', 'tokenizer_path'],
  arguments: [], defaults: {}, required: [], choices: {}, requires: {}, excluded_by: {},
  trace: false, vision: false, multi_turn: false, tokenizer_without_file: false,
}

export const perfOptionsFixture = {
  default_dataset: 'openqa',
  datasets: { openqa: dataset, random: { ...dataset, required: ['tokenizer_path'] } },
}
