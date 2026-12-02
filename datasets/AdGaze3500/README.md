---
license: apache-2.0
pretty_name: AdGaze-3500
tags:
  - advertising
  - gaze-prediction
  - visual-attention
  - gaze-time-regression
size_categories:
  - 1K<n<10K
source_datasets:
  - jpye00/AdGaze-3500
task_categories:
  - image-feature-extraction
dataset_info:
  features:
  - name: id
    dtype: int32
  - name: image
    dtype: image
  - name: ad_location
    dtype:
      class_label:
        names:
          '0': left
          '1': right
          '2': full
  - name: ad_size
    dtype: float64
  - name: brand
    dtype: string
  - name: product_category
    dtype: string
  - name: brand_size
    dtype: float64
  - name: text_size
    dtype: float64
  - name: pictorial_size
    dtype: float64
  - name: male_percent
    dtype: int32
  - name: female_percent
    dtype: int32
  - name: num_respondents
    dtype: int32
  - name: ad_gaze
    dtype: float64
  - name: brand_gaze
    dtype: float64
  - name: text_gaze
    dtype: float64
  - name: pictorial_gaze
    dtype: float64
  splits:
  - name: train
    num_bytes: 5106695717.646
    num_examples: 3531
  download_size: 4958792384
  dataset_size: 5106695717.646
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---

# Dataset Card for AdGaze-3500

## Dataset Description

- **Homepage:** https://huggingface.co/datasets/jpye00/AdGaze-3500
- **Paper:** https://openaccess.thecvf.com/content/CVPR2026W/DataMFM/html/Ye_AdGaze-3500_Evaluating_Large_Multimodal_Models_Ability_to_Predict_Human_Attention_CVPRW_2026_paper.html
- **Repository:** https://github.com/creative-graphic-design/huggingface-datasets/tree/main/datasets/AdGaze3500

AdGaze-3500 contains 3,531 magazine advertisement images with ad placement, size, brand, product category, respondent demographics, and gaze-time annotations. Each row represents one ad image and its measured attention data.

### Data Instances

Load the published dataset from the Hub:

```python
import datasets as ds

dataset = ds.load_dataset("creative-graphic-design/AdGaze-3500")
```

The single `train` split contains all 3,531 rows. Each row represents one advertisement image with placement, size, brand, product category, respondent demographics, and gaze-time annotations.

### Rebuild from the original source

Rebuild from the pinned upstream files with this repository loader:

```python
import datasets as ds

dataset = ds.load_dataset(
    "datasets/AdGaze3500/AdGaze3500.py",
    trust_remote_code=True,
)
```

The loader produces one `train` split with 3,531 rows.

A first build downloads the 3,531 images one by one through the Hub API. The Hub API quota is 1,000 requests per 5 minutes, so a build can stop with HTTP 429; rerunning resumes from files already in the datasets cache. Pre-downloading the upstream repo with `hf download jpye00/AdGaze-3500 --repo-type dataset --revision 2b502d7cca8e8c0a747526b8727f53bf812e8735` fills the cache in one step before loading.

## Dataset Structure

Each row has these columns, in order:

| Column             | Meaning and source                                                                                | Type, unit, and missing values                                                                          |
| ------------------ | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `id`               | Image number parsed from `images/imageN.png`.                                                     | `int32`; 1–3,531.                                                                                       |
| `image`            | Advertisement image from `images/imageN.png`.                                                     | Image; 1280 × 1024 RGB PNG. The paper describes JPEGs, but the released files are PNGs.                 |
| `ad_location`      | Ad placement from `Features/Ad_Locations.npy`: `[1, 0]` left, `[0, 1]` right, `[1, 1]` full page. | Class label: `left`, `right`, or `full`; other values raise an error. Counts are 1,601, 1,481, and 449. |
| `ad_size`          | Ad size from `Features/adv_size.npy`.                                                             | `float64`; units are not stated in the paper or upstream card.                                          |
| `brand`            | Brand from the single value in `Features/brand_info.npy`.                                         | String. 841 distinct brands occur here; the paper reports 812.                                          |
| `product_category` | Category from `Features/product_cat_info.npy`.                                                    | String. 66 distinct categories occur here; the paper reports 71.                                        |
| `brand_size`       | Brand area from `Features/brand_size.npy`.                                                        | `float64`, percent of screen area.                                                                      |
| `text_size`        | Text area from `Features/text_size.npy`.                                                          | `float64`, percent of screen area.                                                                      |
| `pictorial_size`   | Pictorial area from `Features/pictorial_size.npy`.                                                | `float64`, percent of screen area. Three values exceed 100; the maximum is 100.1.                       |
| `male_percent`     | Male share parsed from the first value in `Features/gender_and_num_respondents.npy`.              | `int32`, percent. Null for 249 rows (IDs 2,944–3,192).                                                  |
| `female_percent`   | Female share parsed from the first value in the same array.                                       | `int32`, percent. Null for the same 249 rows.                                                           |
| `num_respondents`  | Respondent count from the second value in the same array.                                         | `int32`; the source stores it as an integer or an integral float.                                       |
| `ad_gaze`          | Whole-ad gaze time from `Gaze_Data/Ad_Gaze.npy`.                                                  | `float64`, seconds.                                                                                     |
| `brand_gaze`       | Brand gaze time from `Gaze_Data/Brand_Gaze.npy`.                                                  | `float64`, seconds; six values are zero.                                                                |
| `text_gaze`        | Text gaze time from `Gaze_Data/Text_Gaze.npy`.                                                    | `float64`, seconds; source `-` values become null (12 rows).                                            |
| `pictorial_gaze`   | Pictorial gaze time from `Gaze_Data/Pictorial_Gaze.npy`.                                          | `float64`, seconds; source `-` values become null (78 rows).                                            |

The 12 feature arrays each contain 3,531 entries in image-ID order. The loader verifies their SHA-256 hashes before reading. Object arrays are read with a restricted unpickler that allows only the NumPy globals needed by these files.

The released data provides one `train` split with all 3,531 rows. The paper's random 80/20 split (2,824 train and 707 test) was not released, so it cannot be reproduced here. The upstream revision is pinned to `2b502d7cca8e8c0a747526b8727f53bf812e8735`, last modified June 3, 2026.

## Dataset Creation

The source is the upstream [jpye00/AdGaze-3500 dataset](https://huggingface.co/datasets/jpye00/AdGaze-3500). This loader joins each image to its feature and gaze arrays by image number. The values `-` in text and pictorial gaze data become null. The paper's Table 1 gaze-time means are reproduced when those nulls are treated as 0.

## Considerations for Using the Data

This data describes measured attention to magazine advertisements and is intended for gaze-time regression and related attention-prediction research. The released file statistics differ from the paper for the counts of distinct brands and product categories. `pictorial_size` includes three values above 100 percent, and `brand_gaze` contains six true zero values; these source values are preserved.

The paper uses a random train/test split, but the upstream release does not identify its members. The loader therefore exposes all rows together and cannot reproduce the paper's split or evaluation protocol.

The images show real magazine advertisements and may contain third-party brands, trademarks, and copyrighted ad creative. The Apache-2.0 license is the upstream distributor's declaration; the paper states no license. Users should assess rights and permissions for their intended use.

## Additional Information

### Licensing Information

The upstream Hub card declares Apache-2.0. This declaration comes from the upstream distributor; the paper itself states no license. The images contain third-party advertising material, including brands, trademarks, and copyrighted creative.

### Citation Information

The upstream Hub card cites the main CVPR 2026 proceedings, while CVF Open Access lists this paper under the CVPR 2026 Workshops (DataMFM), so this card uses the CVF BibTeX.

```bibtex
@InProceedings{Ye_2026_CVPR,
    author    = {Ye, Jianping and Wedel, Michel},
    title     = {AdGaze-3500: Evaluating Large Multimodal Models' Ability to Predict Human Attention to Ads},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    month     = {June},
    year      = {2026},
    pages     = {4417-4427}
}
```

- **Point of Contact:** https://github.com/creative-graphic-design/huggingface-datasets/issues

### Contributions

Thanks to Jianping Ye and Michel Wedel for creating and releasing AdGaze-3500. This repository provides the Hugging Face dataset loader.
