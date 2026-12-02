import ast
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.sync_dataset_cards_to_hub import (  # noqa: E402
    DATASET_CARD_REPOS,
    merge_remote_frontmatter,
)

EXPECTED_CARD_LINKS = {
    "Camera": "https://huggingface.co/datasets/creative-graphic-design/CAMERA",
    "CGLDataset": "https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset",
    "CGLDatasetV2": "https://huggingface.co/datasets/creative-graphic-design/CGL-Dataset-v2",
    "PKUPosterLayout": "https://huggingface.co/datasets/creative-graphic-design/PKU-PosterLayout",
}

EXPECTED_PAPER_LINKS = {
    "CreativePSD": [
        "https://arxiv.org/abs/2603.25738",
        "https://openaccess.thecvf.com/content/CVPR2026/html/Shuai_PSDesigner_Automated_Graphic_Design_with_a_Human-Like_Creative_Workflow_CVPR_2026_paper.html",
    ],
    "GraphicDesignEvaluation": [
        "https://arxiv.org/abs/2410.08885",
        "https://doi.org/10.1145/3681758.3698010",
    ],
    "DesignBench": [
        "https://arxiv.org/abs/2506.06251",
    ],
}

EXPECTED_CITATION_TEXT = {
    "BannerRequest400": [
        "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing",
        "10.18653/v1/2025.emnlp-main.214",
    ],
    "CreativePSD": [
        "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
        "pages={10165-10175}",
    ],
    "Desigen": [
        "Weng, Haohan and Huang, Danqing",
        "10.1109/CVPR52733.2024.01209",
        "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
    ],
    "DesignBench": [
        "DesignBench: A Comprehensive Benchmark for MLLM-based Front-end Code Generation",
        "Michael R. Lyu",
    ],
    "POSTAPosterArt": [
        "Chen, Haoyu and Xu, Xiaojie and Li, Wenbo",
        "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
    ],
}

FORBIDDEN_PLACEHOLDERS = (
    "<!--",
    "-->",
    "TODO: YAML",
    "Dataset Paper Title",
    "TODO: Add BibTeX citation here",
    "Please input license information",
    "Please input description",
    "https://arxiv.org/abs/2005.00614",
    "https://www.aclweb.org/anthology/W17-1601.pdf",
    "https://www.aclweb.org/anthology/2020.acl-main.485/",
    "Dinan et al 2020",
    "Blodgett et al 2020",
    "Larson 2017",
    "author={Chen, Haoyu and others}",
    "author={Xiao, Shishi and Wang, Yufei",
)

INTERNAL_POINT_OF_CONTACT = (
    "https://github.com/creative-graphic-design/huggingface-datasets/issues"
)

HF_README_GUIDE_MAJOR_SECTIONS = {
    "Dataset Description",
    "Dataset Structure",
    "Dataset Creation",
    "Considerations for Using the Data",
    "Additional Information",
}

LEGACY_DATASET_CARDS_MISSING_HF_README_GUIDE_MAJOR_SECTIONS = {
    "BannerRequest400": {"Considerations for Using the Data"},
    "CreativePSD": {"Dataset Creation"},
    "Desigen": {
        "Dataset Creation",
        "Considerations for Using the Data",
        "Additional Information",
    },
    "ObjectRemovalAlpha": {
        "Considerations for Using the Data",
        "Additional Information",
    },
}

OFFICIAL_TASK_CATEGORIES = {
    "audio-classification",
    "automatic-speech-recognition",
    "conversational",
    "depth-estimation",
    "document-question-answering",
    "feature-extraction",
    "fill-mask",
    "image-classification",
    "image-feature-extraction",
    "image-segmentation",
    "image-to-3d",
    "image-to-image",
    "image-to-text",
    "image-to-video",
    "image-text-to-text",
    "mask-generation",
    "object-detection",
    "question-answering",
    "reinforcement-learning",
    "robotics",
    "sentence-similarity",
    "summarization",
    "table-question-answering",
    "tabular-classification",
    "tabular-regression",
    "text-classification",
    "text-generation",
    "text-to-3d",
    "text-to-audio",
    "text-to-image",
    "text-to-speech",
    "text-to-video",
    "text2text-generation",
    "time-series-forecasting",
    "token-classification",
    "translation",
    "unconditional-image-generation",
    "video-classification",
    "visual-question-answering",
    "voice-activity-detection",
    "zero-shot-classification",
    "zero-shot-image-classification",
}


def dataset_card_path(dataset_name: str) -> Path:
    return ROOT / "datasets" / dataset_name / "README.md"


def tracked_dataset_card_paths() -> list[Path]:
    return sorted((ROOT / "datasets").glob("*/README.md"))


def dataset_card_and_template_paths() -> list[Path]:
    return [
        *tracked_dataset_card_paths(),
        ROOT
        / ".agents"
        / "skills"
        / "create-dataset"
        / "templates"
        / "MyHFDataset"
        / "README.md",
    ]


def tracked_dataset_dirs() -> list[Path]:
    return sorted(path for path in (ROOT / "datasets").iterdir() if path.is_dir())


def loader_and_template_python_paths() -> list[Path]:
    return [
        *sorted((ROOT / "datasets").glob("*/*.py")),
        ROOT
        / ".agents"
        / "skills"
        / "create-dataset"
        / "templates"
        / "MyHFDataset"
        / "MyHFDataset.py",
    ]


def _parse_python(path: Path) -> ast.Module:
    return ast.parse(path.read_text(), filename=str(path.relative_to(ROOT)))


def _name_or_attr_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_self_config_name(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "name"
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "config"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "self"
    )


def _is_wildcard_case(pattern: ast.pattern) -> bool:
    return isinstance(pattern, ast.MatchAs) and pattern.pattern is None


def _body_contains_assert_never(body: list[ast.stmt]) -> bool:
    for node in body:
        for child in ast.walk(node):
            if not isinstance(child, ast.Call):
                continue
            if _name_or_attr_name(child.func) == "assert_never":
                return True
    return False


def _frontmatter(readme: str) -> list[str]:
    lines = readme.splitlines()
    if not lines or lines[0] != "---":
        return []
    try:
        end = lines.index("---", 1)
    except ValueError:
        return []
    return lines[1:end]


def _markdown_headings(readme: str, level: int) -> list[str]:
    lines = readme.splitlines()
    start = 0
    if lines[:1] == ["---"]:
        try:
            start = lines.index("---", 1) + 1
        except ValueError:
            start = 0

    headings = []
    in_code_block = False
    marker = "#" * level + " "
    for line in lines[start:]:
        if line.startswith("```"):
            in_code_block = not in_code_block
            continue
        if not in_code_block and line.startswith(marker):
            headings.append(line.removeprefix(marker).strip())
    return headings


def _task_categories(frontmatter: list[str]) -> list[str]:
    categories = []
    in_task_categories = False
    for line in frontmatter:
        if line == "task_categories: []":
            return []
        if line == "task_categories:":
            in_task_categories = True
            continue
        if in_task_categories and line.startswith("  - "):
            categories.append(line.removeprefix("  - ").strip())
            continue
        if in_task_categories and line and not line.startswith(" "):
            break
    return categories


def _root_readme_dataset_entries() -> dict[str, tuple[str, str]]:
    readme = (ROOT / "README.md").read_text()
    entries = {}
    pattern = (
        r"^- \*\*\[(?P<name>[^\]]+)\]\((?P<path>[^)]+)\)\*\*\n"
        r"(?P<body>(?:(?:  -|    -) .+\n)+)"
    )
    for match in re.finditer(pattern, readme, flags=re.MULTILINE):
        name = match.group("name").replace(" 🔐", "")
        entries[name] = (match.group("path"), match.group("body"))
    return entries


def _root_readme_public_hub_repos() -> dict[str, str]:
    repos = {}
    for _, (dataset_path, body) in _root_readme_dataset_entries().items():
        urls = re.findall(
            r"\[!\[HF Hub\]\([^)]*\)\]\(https://huggingface\.co/datasets/([^)\s]+)\)",
            body,
        )
        if urls:
            dataset_name = Path(dataset_path).name
            repos[dataset_name] = urls[0]
    return repos


def _root_readme_dataset_paths() -> list[str]:
    return [
        dataset_path.rstrip("/")
        for dataset_path, _ in _root_readme_dataset_entries().values()
    ]


def test_tracked_dataset_cards_are_not_empty():
    for path in tracked_dataset_card_paths():
        if not (ROOT / ".git").exists() and not path.exists():
            continue
        assert path.read_text().strip(), f"{path.relative_to(ROOT)} is empty"


def test_tracked_dataset_cards_have_frontmatter():
    for path in tracked_dataset_card_paths():
        assert _frontmatter(path.read_text()), (
            f"{path.relative_to(ROOT)} should start with YAML frontmatter"
        )


def test_dataset_directories_have_required_loader_files():
    for dataset_dir in tracked_dataset_dirs():
        expected_files = [
            dataset_dir / f"{dataset_dir.name}.py",
            dataset_dir / "README.md",
            dataset_dir / "pyproject.toml",
            dataset_dir / "tests" / "__init__.py",
            dataset_dir / "tests" / f"{dataset_dir.name}_test.py",
        ]
        for path in expected_files:
            assert path.exists(), f"{path.relative_to(ROOT)} is missing"


def test_root_readme_covers_all_dataset_directories():
    expected_paths = [str(path.relative_to(ROOT)) for path in tracked_dataset_dirs()]
    listed_paths = _root_readme_dataset_paths()
    assert len(listed_paths) == len(set(listed_paths))
    assert set(listed_paths) == set(expected_paths)


def test_image_loaders_depend_on_datasets_vision_extra():
    for dataset_dir in tracked_dataset_dirs():
        loader_text = (dataset_dir / f"{dataset_dir.name}.py").read_text()
        pyproject_text = (dataset_dir / "pyproject.toml").read_text()
        uses_image_feature = (
            "ds.Image(" in loader_text or "datasets.Image(" in loader_text
        )

        assert ("datasets[vision]" in pyproject_text) == uses_image_feature, (
            f"{dataset_dir.relative_to(ROOT)} should use datasets[vision] exactly "
            "when the loader defines image features"
        )


def test_loader_and_template_enums_use_str_enum():
    for path in loader_and_template_python_paths():
        tree = _parse_python(path)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue

            base_names = {_name_or_attr_name(base) for base in node.bases}
            assert not {"str", "Enum"}.issubset(base_names), (
                f"{path.relative_to(ROOT)}:{node.lineno} should use StrEnum instead "
                f"of class {node.name}(str, Enum)"
            )


def test_config_name_match_fallbacks_use_assert_never():
    for path in loader_and_template_python_paths():
        tree = _parse_python(path)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Match) or not _is_self_config_name(
                node.subject
            ):
                continue

            for case in node.cases:
                if _is_wildcard_case(case.pattern):
                    assert _body_contains_assert_never(case.body), (
                        f"{path.relative_to(ROOT)}:{case.pattern.lineno} should use "
                        "assert_never(...) in match self.config.name case _ fallback"
                    )


def test_loader_and_template_exhaustiveness_uses_typing_assert_never():
    for path in loader_and_template_python_paths():
        tree = _parse_python(path)
        for node in ast.walk(tree):
            assert not (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "_assert_never"
            ), (
                f"{path.relative_to(ROOT)}:{node.lineno} should use "
                "typing.assert_never instead of a custom _assert_never"
            )

            if isinstance(node, ast.ImportFrom) and node.module == "typing":
                imported_names = {alias.name for alias in node.names}
                assert "NoReturn" not in imported_names, (
                    f"{path.relative_to(ROOT)}:{node.lineno} should use "
                    "typing.assert_never instead of NoReturn-based fallbacks"
                )
            if isinstance(node, ast.Import):
                imported_names = {alias.name for alias in node.names}
                assert "NoReturn" not in imported_names, (
                    f"{path.relative_to(ROOT)}:{node.lineno} should use "
                    "typing.assert_never instead of NoReturn-based fallbacks"
                )


def test_create_dataset_skill_documents_str_enum_assert_never_policy():
    skill_text = (
        ROOT / ".agents" / "skills" / "create-dataset" / "SKILL.md"
    ).read_text()

    assert "StrEnum" in skill_text
    assert "assert_never" in skill_text
    assert "class MyHFDatasetType(str, Enum)" not in skill_text
    assert "Python 3.10 compatibility" not in skill_text
    assert "3.10-compatible" not in skill_text


def test_dataset_card_task_categories_are_official():
    readme_paths = [
        *tracked_dataset_card_paths(),
        ROOT
        / ".agents"
        / "skills"
        / "create-dataset"
        / "templates"
        / "MyHFDataset"
        / "README.md",
    ]

    for path in readme_paths:
        categories = _task_categories(_frontmatter(path.read_text()))
        for category in categories:
            assert category in OFFICIAL_TASK_CATEGORIES, (
                f"{path.relative_to(ROOT)} uses unsupported task category {category!r}"
            )


def test_dataset_card_frontmatter_omits_empty_or_invalid_fields():
    for path in tracked_dataset_card_paths():
        frontmatter = "\n".join(_frontmatter(path.read_text()))
        assert "task_ids: []" not in frontmatter, (
            f"{path.relative_to(ROOT)} should omit empty task_ids"
        )
        assert "task_categories: [other]" not in frontmatter
        assert "task_categories:\n  - other" not in frontmatter
        assert not re.search(r"^license:\s*\[", frontmatter, flags=re.MULTILINE), (
            f"{path.relative_to(ROOT)} should use a scalar license value"
        )


def test_dataset_card_point_of_contact_values_are_render_safe():
    for path in tracked_dataset_card_paths():
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.startswith("- **Point of Contact:**"):
                continue

            value = line.removeprefix("- **Point of Contact:**").strip()
            assert value, f"{path.relative_to(ROOT)}:{line_number} has an empty contact"
            assert "TODO" not in value
            assert "[More Information Needed]" not in value
            assert not re.search(r"\]\(\s*\)", value), (
                f"{path.relative_to(ROOT)}:{line_number} has an empty contact link"
            )
            assert not re.search(r"\[[^\]]+\]\([^)]+\)", value), (
                f"{path.relative_to(ROOT)}:{line_number} uses a markdown contact link"
            )
            assert not re.fullmatch(r'["\'().\s]+', value), (
                f"{path.relative_to(ROOT)}:{line_number} is punctuation only"
            )


def test_dataset_card_point_of_contact_does_not_use_upstream_github_issues():
    for path in dataset_card_and_template_paths():
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.startswith("- **Point of Contact:**"):
                continue

            value = line.removeprefix("- **Point of Contact:**").strip()
            if re.fullmatch(r"https://github\.com/[^/\s]+/[^/\s]+/issues", value):
                assert value == INTERNAL_POINT_OF_CONTACT, (
                    f"{path.relative_to(ROOT)}:{line_number} should use "
                    f"{INTERNAL_POINT_OF_CONTACT} as Point of Contact"
                )


def test_dataset_cards_follow_hf_readme_guide_major_sections():
    for path in dataset_card_and_template_paths():
        sections = set(_markdown_headings(path.read_text(), level=2))
        missing_sections = HF_README_GUIDE_MAJOR_SECTIONS - sections
        dataset_name = path.parent.name
        legacy_missing_sections = (
            LEGACY_DATASET_CARDS_MISSING_HF_README_GUIDE_MAJOR_SECTIONS.get(
                dataset_name,
                set(),
            )
        )

        assert missing_sections == legacy_missing_sections, (
            f"{path.relative_to(ROOT)} should include the Hugging Face README guide "
            f"major sections; missing {sorted(missing_sections)!r}"
        )


def test_root_readme_uses_public_hub_repo_ids():
    readme = (ROOT / "README.md").read_text()

    for dataset_name, repo_id in DATASET_CARD_REPOS.items():
        expected_url = f"https://huggingface.co/datasets/{repo_id}"
        assert expected_url in readme, f"{dataset_name} should link to {expected_url}"

    stale_urls = [
        "https://huggingface.co/datasets/creative-graphic-design/Camera",
        "https://huggingface.co/datasets/creative-graphic-design/CGLDataset",
        "https://huggingface.co/datasets/creative-graphic-design/CGLDatasetV2",
        "https://huggingface.co/datasets/creative-graphic-design/PKUPosterLayout",
    ]
    for stale_url in stale_urls:
        assert stale_url not in readme


def test_root_readme_dataset_links_point_to_existing_dataset_dirs():
    for dataset_name, (dataset_path, _) in _root_readme_dataset_entries().items():
        assert (ROOT / dataset_path).is_dir(), (
            f"{dataset_name} should link to an existing dataset directory"
        )


def test_root_readme_original_badges_use_source_medium_labels():
    readme = (ROOT / "README.md").read_text()
    expected_label_by_logo = {
        "github": "GitHub",
        "githubpages": "Project%20Page",
        "homepage": "Project%20Page",
        "huggingface": "HF%20Hub",
    }
    badges = re.findall(
        r"Original-([^-]+(?:%20[^-]+)?)-0F766E\?logo=([^&]+)&logoColor=white",
        readme,
    )

    assert badges
    assert len(badges) == readme.count("Original-")
    for label, logo in badges:
        assert label == expected_label_by_logo[logo]


def test_root_readme_dataset_entries_include_input_output_notes():
    for dataset_name, (_, body) in _root_readme_dataset_entries().items():
        lines = body.splitlines()
        assert "img.shields.io" in lines[0], (
            f"{dataset_name} should place badges directly below the dataset name"
        )
        assert lines[2].startswith("    - ➡️ Input: "), (
            f"{dataset_name} should describe input after the description"
        )
        assert lines[3].startswith("    - ⬅️ Output: "), (
            f"{dataset_name} should describe output after input"
        )


def test_dataset_cards_include_known_public_hub_links():
    for dataset_name, expected_url in EXPECTED_CARD_LINKS.items():
        card = dataset_card_path(dataset_name).read_text()
        assert expected_url in card, f"{dataset_name} should link to {expected_url}"


def test_known_paper_links_are_current():
    root_readme = (ROOT / "README.md").read_text()

    for dataset_name, expected_links in EXPECTED_PAPER_LINKS.items():
        card = dataset_card_path(dataset_name).read_text()
        for expected_link in expected_links:
            assert expected_link in root_readme
            assert expected_link in card

    stale_graphic_design_eval_links = [
        "https://arxiv.org/abs/2410.10022",
        "https://doi.org/10.1145/3680528.3687588",
    ]
    for stale_link in stale_graphic_design_eval_links:
        assert stale_link not in root_readme
        assert (
            stale_link not in dataset_card_path("GraphicDesignEvaluation").read_text()
        )


def test_known_citation_text_is_specific():
    for dataset_name, expected_fragments in EXPECTED_CITATION_TEXT.items():
        card = dataset_card_path(dataset_name).read_text()
        loader = (ROOT / "datasets" / dataset_name / f"{dataset_name}.py").read_text()
        for expected_fragment in expected_fragments:
            assert expected_fragment in card
            assert expected_fragment in loader


def test_dataset_cards_do_not_contain_blocking_placeholders():
    for path in sorted((ROOT / "datasets").glob("*/README.md")):
        text = path.read_text()
        for placeholder in FORBIDDEN_PLACEHOLDERS:
            assert placeholder not in text, (
                f"{path.relative_to(ROOT)} contains {placeholder!r}"
            )


def test_loader_citations_do_not_contain_blocking_placeholders():
    for path in sorted((ROOT / "datasets").glob("*/*.py")):
        text = path.read_text()
        if "_CITATION" not in text:
            continue
        for placeholder in FORBIDDEN_PLACEHOLDERS:
            assert placeholder not in text, (
                f"{path.relative_to(ROOT)} contains {placeholder!r}"
            )


def test_dataset_card_paper_lines_are_not_concatenated():
    for path in sorted((ROOT / "datasets").glob("*/README.md")):
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if "**Paper" not in line:
                continue
            assert line.count("**Paper") == 1, (
                f"{path.relative_to(ROOT)}:{line_number} has a malformed paper line"
            )


def test_sync_script_covers_all_expected_hub_repos():
    assert DATASET_CARD_REPOS == _root_readme_public_hub_repos()


def test_merge_remote_frontmatter_preserves_hub_dataset_info():
    local = """---
license: unknown
pretty_name: Example
---

# Dataset Card for Example

Local body.
"""
    remote = """---
dataset_info:
  features:
  - name: image
    dtype: image
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---

Remote body.
"""

    merged = merge_remote_frontmatter(local, remote)

    assert "# Dataset Card for Example" in merged
    assert "Local body." in merged
    assert "dataset_info:" in merged
    assert "configs:" in merged
    assert "Remote body." not in merged
