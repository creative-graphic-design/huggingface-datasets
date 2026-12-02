import importlib.util
import io
import os
import pickle
from collections import Counter
from pathlib import Path
from types import ModuleType

import datasets as ds
import pytest
from huggingface_hub import HfApi

# The paper reports 3,531 ads; one row is emitted for every released image.
_PAPER_EXPECTED_ROWS = 3531
# The paper reports 1,601 left, 1,481 right, and 449 full-page advertisements.
_PAPER_EXPECTED_LOCATIONS = {"left": 1601, "right": 1481, "full": 449}
# CVPR 2026 Workshops, Table 1, gaze-time means in seconds by ad location.
_PAPER_TABLE_1_MEANS = {
    "left": {
        "ad_gaze": 1.98,
        "brand_gaze": 0.44,
        "text_gaze": 1.05,
        "pictorial_gaze": 0.95,
    },
    "right": {
        "ad_gaze": 2.32,
        "brand_gaze": 0.45,
        "text_gaze": 1.14,
        "pictorial_gaze": 1.12,
    },
    "full": {
        "ad_gaze": 3.86,
        "brand_gaze": 0.55,
        "text_gaze": 1.81,
        "pictorial_gaze": 1.95,
    },
}
_HUB_ID = "creative-graphic-design/AdGaze-3500"
_COLUMNS = [
    "id",
    "image",
    "ad_location",
    "ad_size",
    "brand",
    "product_category",
    "brand_size",
    "text_size",
    "pictorial_size",
    "male_percent",
    "female_percent",
    "num_respondents",
    "ad_gaze",
    "brand_gaze",
    "text_gaze",
    "pictorial_gaze",
]
_GAZE_COLUMNS = ("ad_gaze", "brand_gaze", "text_gaze", "pictorial_gaze")


@pytest.fixture
def script_dir() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def dataset_path(script_dir: Path) -> Path:
    return script_dir / "AdGaze3500.py"


@pytest.fixture
def dataset_module(dataset_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("AdGaze3500", dataset_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def hf_api() -> HfApi:
    return HfApi()


def test_load_dataset(dataset_path: Path):
    dataset = ds.load_dataset(path=str(dataset_path), trust_remote_code=True)

    assert isinstance(dataset, ds.DatasetDict)
    assert list(dataset) == ["train"]
    train = dataset["train"]
    assert train.num_rows == _PAPER_EXPECTED_ROWS
    assert train.column_names == _COLUMNS
    assert train.features["id"] == ds.Value("int32")
    assert isinstance(train.features["image"], ds.Image)
    assert train.features["ad_location"].names == ["left", "right", "full"]
    for name in (
        "ad_size",
        "brand_size",
        "text_size",
        "pictorial_size",
        *_GAZE_COLUMNS,
    ):
        assert train.features[name] == ds.Value("float64")
    for name in ("brand", "product_category"):
        assert train.features[name] == ds.Value("string")
    for name in ("male_percent", "female_percent", "num_respondents"):
        assert train.features[name] == ds.Value("int32")

    ids = train["id"]
    assert ids == list(range(1, _PAPER_EXPECTED_ROWS + 1))
    assert len(set(ids)) == _PAPER_EXPECTED_ROWS
    locations = [
        train.features["ad_location"].int2str(value) for value in train["ad_location"]
    ]
    assert Counter(locations) == _PAPER_EXPECTED_LOCATIONS
    expected_nulls = {
        "male_percent": 249,
        "female_percent": 249,
        "text_gaze": 12,
        "pictorial_gaze": 78,
    }
    assert train.data.column("image").null_count == 0
    for column in (name for name in _COLUMNS if name != "image"):
        assert sum(value is None for value in train[column]) == expected_nulls.get(
            column, 0
        )

    for row in train:
        assert row["image"].size == (1280, 1024)
        assert row["image"].mode == "RGB"
        if row["male_percent"] is not None:
            assert row["male_percent"] + row["female_percent"] == 100

    for location, expected_means in _PAPER_TABLE_1_MEANS.items():
        indexes = [index for index, value in enumerate(locations) if value == location]
        for column, expected in expected_means.items():
            column_values = train[column]
            values = [column_values[index] or 0 for index in indexes]
            mean = sum(values) / len(values)
            assert round(mean, 2) == expected


def test_restricted_unpickler_rejects_unapproved_globals(dataset_module: ModuleType):
    payload = io.BytesIO(pickle.dumps(os.system))
    with pytest.raises(pickle.UnpicklingError, match="Disallowed global"):
        dataset_module._RestrictedNumpyUnpickler(payload).load()


def test_value_parsers_validate_source_values(dataset_module: ModuleType):
    assert dataset_module._parse_location([1, 0]) == 0
    assert dataset_module._parse_location([0, 1]) == 1
    assert dataset_module._parse_location([1, 1]) == 2
    with pytest.raises(ValueError):
        dataset_module._parse_location([0, 0])

    assert dataset_module._parse_gender("42 males, 58 females") == (42, 58)
    assert dataset_module._parse_gender(None) == (None, None)
    with pytest.raises(ValueError):
        dataset_module._parse_gender("42 men, 58 women")

    assert dataset_module._parse_gaze("2.20") == 2.2
    assert dataset_module._parse_gaze(2.2) == 2.2
    assert dataset_module._parse_gaze("-") is None
    with pytest.raises(ValueError):
        dataset_module._parse_gaze("unknown")


@pytest.mark.skipif(
    os.environ.get("HF_WRITE_TESTS") != "1",
    reason="Set HF_WRITE_TESTS=1 to publish AdGaze-3500.",
)
def test_push_dataset_to_hub(dataset_path: Path):
    dataset = ds.load_dataset(path=str(dataset_path), trust_remote_code=True)
    dataset.push_to_hub(repo_id=_HUB_ID, max_shard_size="50MB")


@pytest.mark.skipif(
    os.environ.get("HF_WRITE_TESTS") != "1",
    reason="Set HF_WRITE_TESTS=1 to publish the AdGaze-3500 card.",
)
def test_push_readme_to_hub(hf_api: HfApi, script_dir: Path):
    hf_api.upload_file(
        path_or_fileobj=script_dir / "README.md",
        path_in_repo="README.md",
        repo_id=_HUB_ID,
        repo_type="dataset",
    )
