import asyncio
from pathlib import Path
from typing import Dict, List, Optional

from evalscope.agent.environments.local import LocalAgentEnvironment
from evalscope.agent.skills import (
    DEFAULT_SKILLS_INSTALL_DIR,
    DEFAULT_SKILLS_SANDBOX_DIR,
    ResolvedSkills,
    SkillMetadata,
    discover_skills,
    install_agent_skills,
    parse_frontmatter,
    resolve_agent_skills,
)
from evalscope.api.agent.types import ExecResult


class FakeEnvironment:

    def __init__(self) -> None:
        self.put_dirs: List[tuple[str, str]] = []
        self.commands: List[List[str]] = []

    async def put_dir(self, source_dir: str | Path, target_dir: str) -> None:
        self.put_dirs.append((str(source_dir), target_dir))

    async def exec(
        self,
        cmd: List[str],
        *,
        cwd: Optional[str] = None,
        input: Optional[str] = None,
        timeout: Optional[float] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> ExecResult:
        self.commands.append(cmd)
        return ExecResult()


def test_resolve_config_skills_discovers_and_uses_sandbox_stage_dir(tmp_path: Path) -> None:
    skill_dir = tmp_path / 'skills' / 'demo'
    skill_dir.mkdir(parents=True)
    (skill_dir / 'SKILL.md').write_text(
        """---
name: demo
description: Demo skill.
---
""",
        encoding='utf-8',
    )

    skills = resolve_agent_skills(sample_metadata={}, config_skills_dir=str(tmp_path / 'skills'))

    assert skills.enabled
    assert skills.source == 'config'
    assert skills.host_dir == str(tmp_path / 'skills')
    assert skills.sandbox_dir == DEFAULT_SKILLS_SANDBOX_DIR
    assert skills.install_paths == [DEFAULT_SKILLS_INSTALL_DIR]
    assert skills.skills[0].path == '$HOME/.agents/skills/demo/SKILL.md'


def test_install_config_skills_uploads_then_installs(tmp_path: Path) -> None:
    skill_root = tmp_path / 'skills'
    skill_root.mkdir()
    env = FakeEnvironment()
    skills = ResolvedSkills(
        enabled=True,
        source='config',
        host_dir=str(skill_root),
        sandbox_dir=DEFAULT_SKILLS_SANDBOX_DIR,
        install_paths=[DEFAULT_SKILLS_INSTALL_DIR],
        skills=[SkillMetadata(name='demo', description='Demo', path='$HOME/.agents/skills/demo/SKILL.md')],
    )

    asyncio.run(install_agent_skills(env, skills, runner_name='NativeAgentRunner'))

    assert env.put_dirs == [(str(skill_root), DEFAULT_SKILLS_SANDBOX_DIR)]
    assert len(env.commands) == 1
    command = env.commands[0][2]
    assert f'cp -R {DEFAULT_SKILLS_SANDBOX_DIR}/.' in command
    assert '"$HOME"/.agents/skills' in command


def test_install_task_bundled_skills_does_not_upload() -> None:
    env = FakeEnvironment()
    skills = ResolvedSkills(
        enabled=True,
        source='task_bundled',
        sandbox_dir='/skills',
        install_paths=[DEFAULT_SKILLS_INSTALL_DIR],
        skills=[SkillMetadata(name='demo', description='Demo', path='$HOME/.agents/skills/demo/SKILL.md')],
    )

    asyncio.run(install_agent_skills(env, skills, runner_name='CodexRunner'))

    assert env.put_dirs == []
    assert len(env.commands) == 1
    assert 'cp -R /skills/. "$HOME"/.agents/skills/' in env.commands[0][2]


def test_local_environment_put_dir_copies_directory(tmp_path: Path) -> None:
    source = tmp_path / 'source'
    target = tmp_path / 'target'
    source.mkdir()
    (source / 'SKILL.md').write_text('skill', encoding='utf-8')

    asyncio.run(LocalAgentEnvironment().put_dir(source, str(target)))

    assert (target / 'SKILL.md').read_text(encoding='utf-8') == 'skill'


def test_discover_skills_records_invalid_yaml_frontmatter_and_continues(tmp_path: Path) -> None:
    broken_dir = tmp_path / 'a_broken'
    good_dir = tmp_path / 'b_good'
    broken_dir.mkdir()
    good_dir.mkdir()
    (broken_dir / 'SKILL.md').write_text(
        '---\nname: broken\ndescription: Use when: debugging\n---\n# Broken\n',
        encoding='utf-8',
    )
    (good_dir / 'SKILL.md').write_text(
        '---\nname: good\ndescription: Good skill.\n---\n# Good\n',
        encoding='utf-8',
    )

    skills, errors = discover_skills(tmp_path, path_prefix=DEFAULT_SKILLS_INSTALL_DIR)

    assert [skill.name for skill in skills] == ['a_broken', 'good']
    assert skills[0].description == ''
    assert skills[1].description == 'Good skill.'
    assert len(errors) == 1
    assert 'a_broken' in errors[0]
    assert 'invalid YAML frontmatter' in errors[0]


def test_discover_skills_records_invalid_utf8_and_continues(tmp_path: Path) -> None:
    bad_dir = tmp_path / 'a_binary'
    good_dir = tmp_path / 'b_good'
    bad_dir.mkdir()
    good_dir.mkdir()
    (bad_dir / 'SKILL.md').write_bytes(b'\xff\xfe---\nname: bad\n---\n')
    (good_dir / 'SKILL.md').write_text(
        '---\nname: good\ndescription: Good skill.\n---\n# Good\n',
        encoding='utf-8',
    )

    skills, errors = discover_skills(tmp_path, path_prefix=DEFAULT_SKILLS_INSTALL_DIR)

    assert [skill.name for skill in skills] == ['good']
    assert len(errors) == 1
    assert 'a_binary' in errors[0]


def test_parse_frontmatter_handles_bom_crlf_and_standalone_delimiters() -> None:
    bom_content = '\ufeff---\nname: bom-skill\ndescription: Saved with BOM.\n---\n# Body\n'
    assert parse_frontmatter(bom_content) == {'name': 'bom-skill', 'description': 'Saved with BOM.'}

    crlf_content = '---\r\nname: crlf-skill\r\ndescription: Windows lines.\r\n---\r\n# Body\r\n'
    assert parse_frontmatter(crlf_content) == {'name': 'crlf-skill', 'description': 'Windows lines.'}

    eof_content = '---\nname: eof-skill\ndescription: Closes at EOF.\n---'
    assert parse_frontmatter(eof_content) == {'name': 'eof-skill', 'description': 'Closes at EOF.'}

    non_delimiter_line = '---\ndescription: "line1\n----\n---flag\nline2"\nname: cli-helper\n---\n# Body\n'
    parsed = parse_frontmatter(non_delimiter_line)
    assert parsed['name'] == 'cli-helper'
    assert '----' in parsed['description']
    assert '---flag' in parsed['description']

    assert parse_frontmatter('----\nname: not-frontmatter\n---\n') == {}
    assert parse_frontmatter('---\nname: unclosed\ndescription: missing fence\n') == {}


def test_parse_frontmatter_empty_block_does_not_swallow_markdown_body() -> None:
    content = '---\n---\nname: from-body\ndescription: should not be parsed\n---\n'
    assert parse_frontmatter(content) == {}


def test_parse_frontmatter_invalid_yaml_and_non_mapping_return_empty_dict() -> None:
    assert parse_frontmatter('---\nname: broken\ndescription: Use when: debugging\n---\n') == {}
    assert parse_frontmatter('---\n- item1\n- item2\n---\n') == {}
