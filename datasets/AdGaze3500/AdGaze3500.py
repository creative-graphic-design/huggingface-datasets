# Copyright 2026 Shunsuke Kitada and the current dataset script contributor.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import hashlib
import pickle
import re
from pathlib import Path
from typing import Any

import datasets as ds
import numpy as np

_HOMEPAGE = "https://huggingface.co/datasets/jpye00/AdGaze-3500"
_LICENSE = "apache-2.0"
_REVISION = "2b502d7cca8e8c0a747526b8727f53bf812e8735"
_BASE_URL = f"hf://datasets/jpye00/AdGaze-3500@{_REVISION}"
_ROWS = 3531
_FILES = {
    "Features/Ad_Locations.npy": "fa9a34759853aa5977d4df1dc3ce1ec593f7e9aff99318dfe481150faed42f15",
    "Features/adv_size.npy": "c98dd9aedfe1a57d647cad93d28af5d56fa90a7099090704aebf1fcabd267c3d",
    "Features/brand_info.npy": "2078b31b74fa3ad22713cd5ddacab8379be86dcd7758a0a45b083ef1283e19c8",
    "Features/brand_size.npy": "a95bc4b68ab2e55e8a1bc14d6402f7becb87fbce89c119d5696e4fd32c7f42ac",
    "Features/gender_and_num_respondents.npy": "6c80834a8eecb58b8cc466701182e9359be410aabf0f323bfa1924dd5bfda8af",
    "Features/pictorial_size.npy": "016610a733dfa5c6156f4b9d2986f79d4feea81838604b636472d16578ebc745",
    "Features/product_cat_info.npy": "8ac90b11c36b98296b1ebab7d00d11a7614229187ba39ce53a11ebacbeb8923b",
    "Features/text_size.npy": "1131e28aff280fca32538d011fc0762fd152f9ce2a746b75f5b663b02cf036c1",
    "Gaze_Data/Ad_Gaze.npy": "a015dc69a81830fb960cdc4ad32856d0427b78f44abb80b5a7e0712324670690",
    "Gaze_Data/Brand_Gaze.npy": "34d843ba1077163af3df81d960e561e03ce0b76a788c64488b6e6fc94c1cfc62",
    "Gaze_Data/Pictorial_Gaze.npy": "f0cf590c84b1b629cb27d9a46883604079d0ec236145d59fac97d946e064d998",
    "Gaze_Data/Text_Gaze.npy": "abdc532b54f4821c10ddb87e36557b8063d56217da4d387d2ab935f76455fec9",
}
_CITATION = """\
@InProceedings{Ye_2026_CVPR,
    author    = {Ye, Jianping and Wedel, Michel},
    title     = {AdGaze-3500: Evaluating Large Multimodal Models' Ability to Predict Human Attention to Ads},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    month     = {June},
    year      = {2026},
    pages     = {4417-4427}
}
"""
_DESCRIPTION = """\
AdGaze-3500 contains 3,531 magazine advertisements with ad-region, size, brand, product, respondent, and gaze-time annotations. It supports regression of human visual attention to advertising images.
"""


class _RestrictedNumpyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (
            module in {"numpy.core.multiarray", "numpy._core.multiarray"}
            and name == "_reconstruct"
        ):
            core = getattr(np, "_core", None) or np.core
            return core.multiarray._reconstruct
        if module == "numpy" and name == "ndarray":
            return np.ndarray
        if module == "numpy" and name == "dtype":
            return np.dtype
        raise pickle.UnpicklingError(f"Disallowed global: {module}.{name}")


def _load_object_npy(path: str | Path) -> np.ndarray:
    with Path(path).open("rb") as file:
        version = np.lib.format.read_magic(file)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(file)
        elif version in {(2, 0), (3, 0)}:
            shape, _, dtype = np.lib.format.read_array_header_2_0(file)
        else:
            raise ValueError(f"Unsupported NumPy file version: {version}")
        if not dtype.hasobject:
            raise ValueError(f"Expected an object array: {path}")
        array = _RestrictedNumpyUnpickler(file).load()
    if not isinstance(array, np.ndarray) or array.shape != shape:
        raise ValueError(f"Invalid object array payload: {path}")
    return array


def _load_array(path: str | Path, expected_sha256: str) -> np.ndarray:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}")
    if str(path).endswith(
        (
            "brand_info.npy",
            "gender_and_num_respondents.npy",
            "Pictorial_Gaze.npy",
            "Text_Gaze.npy",
        )
    ):
        array = _load_object_npy(path)
    else:
        array = np.load(path, allow_pickle=False)
    if len(array) != _ROWS:
        raise ValueError(f"Expected {_ROWS} rows in {path}; got {len(array)}")
    return array


def _parse_location(value: Any) -> int:
    pair = tuple(np.asarray(value).tolist())
    locations = {(1, 0): 0, (0, 1): 1, (1, 1): 2}
    if pair not in locations:
        raise ValueError(f"Unexpected ad location: {value!r}")
    return locations[pair]


def _parse_gender(value: Any) -> tuple[int | None, int | None]:
    if value is None:
        return None, None
    if not isinstance(value, str):
        raise ValueError(f"Unexpected gender summary: {value!r}")
    match = re.fullmatch(r"(\d+) males, (\d+) females", value)
    if match is None:
        raise ValueError(f"Unexpected gender summary: {value!r}")
    return int(match.group(1)), int(match.group(2))


def _parse_gaze(value: Any) -> float | None:
    if value == "-":
        return None
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError as error:
            raise ValueError(f"Unexpected gaze value: {value!r}") from error
    if isinstance(value, (int, float, np.number)):
        return float(value)
    raise ValueError(f"Unexpected gaze value: {value!r}")


class AdGaze3500(ds.GeneratorBasedBuilder):
    VERSION = ds.Version("1.0.0")

    def _info(self) -> ds.DatasetInfo:
        return ds.DatasetInfo(
            description=_DESCRIPTION,
            features=ds.Features(
                {
                    "id": ds.Value("int32"),
                    "image": ds.Image(),
                    "ad_location": ds.ClassLabel(names=["left", "right", "full"]),
                    "ad_size": ds.Value("float64"),
                    "brand": ds.Value("string"),
                    "product_category": ds.Value("string"),
                    "brand_size": ds.Value("float64"),
                    "text_size": ds.Value("float64"),
                    "pictorial_size": ds.Value("float64"),
                    "male_percent": ds.Value("int32"),
                    "female_percent": ds.Value("int32"),
                    "num_respondents": ds.Value("int32"),
                    "ad_gaze": ds.Value("float64"),
                    "brand_gaze": ds.Value("float64"),
                    "text_gaze": ds.Value("float64"),
                    "pictorial_gaze": ds.Value("float64"),
                }
            ),
            homepage=_HOMEPAGE,
            license=_LICENSE,
            citation=_CITATION,
        )

    def _split_generators(
        self, dl_manager: ds.DownloadManager
    ) -> list[ds.SplitGenerator]:
        arrays = {path: f"{_BASE_URL}/{path}" for path in _FILES}
        images = [
            f"{_BASE_URL}/images/image{index}.png" for index in range(1, _ROWS + 1)
        ]
        downloaded = dl_manager.download({"arrays": arrays, "images": images})
        return [
            ds.SplitGenerator(
                name=ds.Split.TRAIN,
                gen_kwargs={
                    "array_paths": downloaded["arrays"],
                    "image_paths": downloaded["images"],
                },
            )
        ]

    def _generate_examples(self, array_paths: dict[str, str], image_paths: list[str]):
        arrays = {
            path: _load_array(array_paths[path], digest)
            for path, digest in _FILES.items()
        }
        gender = arrays["Features/gender_and_num_respondents.npy"]
        gaze_names = {
            "ad_gaze": "Gaze_Data/Ad_Gaze.npy",
            "brand_gaze": "Gaze_Data/Brand_Gaze.npy",
            "text_gaze": "Gaze_Data/Text_Gaze.npy",
            "pictorial_gaze": "Gaze_Data/Pictorial_Gaze.npy",
        }
        for index, image_path in enumerate(image_paths):
            males, females = _parse_gender(gender[index, 0])
            respondents = gender[index, 1]
            if int(respondents) != respondents:
                raise ValueError(f"Non-integral respondent count at image {index + 1}")
            row = {
                "id": index + 1,
                "image": image_path,
                "ad_location": _parse_location(
                    arrays["Features/Ad_Locations.npy"][index]
                ),
                "ad_size": float(arrays["Features/adv_size.npy"][index]),
                "brand": str(arrays["Features/brand_info.npy"][index, 0]),
                "product_category": str(arrays["Features/product_cat_info.npy"][index]),
                "brand_size": float(arrays["Features/brand_size.npy"][index]),
                "text_size": float(arrays["Features/text_size.npy"][index]),
                "pictorial_size": float(arrays["Features/pictorial_size.npy"][index]),
                "male_percent": males,
                "female_percent": females,
                "num_respondents": int(respondents),
            }
            row.update(
                {
                    name: _parse_gaze(arrays[path][index])
                    for name, path in gaze_names.items()
                }
            )
            yield index + 1, row
