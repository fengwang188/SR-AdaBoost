"""14 个数据集的原始读取、标签映射、分组划分及 SampleRouted OOF 预处理。

仅提供预处理，不包含分类器训练，不修改任何原始文件。

依赖：numpy、pandas、scikit-learn、joblib。

scikit-learn 版本为 1.5.2。

直接运行（默认读取脚本同级 raw_data 文件夹中的 14 个独立 ZIP）：
    python preprocess.py

指定输入、输出：
    python preprocess.py
        --output "preprocessed.joblib"

只准备某个数据集、某个种子：
    python preprocess.py --datasets sonar --seeds 44

默认在脚本同级目录输出一个 preprocessed_14.joblib，包含：
    package['datasets'][数据集键]['X_raw']：规范格式后的原始特征，尚未填补/缩放。
    package['datasets'][数据集键]['y']：固定方向的 0/1 标签。
    package['datasets'][数据集键]['groups']：完整原始特征行的重复组。
    package['datasets'][数据集键]['outer'][44]：种子 44 的外层划分和预处理结果。
    外层结果含 X_train/X_test、y_train/y_test、preprocessor、inner_plan及对应索引。

模型接入示例：
    import joblib
    from preprocess import iter_inner_preprocessed
    package = joblib.load('preprocessed_14.joblib')
    dataset = package['datasets']['sonar']
    # 外层训练集和测试集
    outer = dataset['outer'][44]
    # 内层5折×3次，逐折重新拟合预处理器
    for fold in iter_inner_preprocessed(dataset, 44):
        pass

协议说明：
1. 当前使用14个数据集，默认随机种子为44、45、46、48、49、50、54、58、60、61。外层目标划分比例为7:3，并进行重复样本组隔离。
2. 数值特征采用训练分区中位数填补，再使用MinMaxScaler进行归一化，clip=False。
3. 类别特征采用训练分区众数填补，再使用OneHotEncoder(handle_unknown='ignore')编码。
4. 所有数据集仅删除当前训练分区全缺失的特征；
   仅Gisette额外删除当前训练分区中方差为0的数值特征，
   并对验证集和测试集应用相同的特征保留结果;其他13个数据集继续保留常量特征。
   所有数据集均保留重复记录、标签冲突和原始类别比例。
5. 本文件不构造关系增强特征，仅负责原始特征预处理和OOF索引生成。SampleRouted模型的关系特征由独立模型代码构造。
6. 内层采用5折×3次交叉验证，用于原始AdaBoost的OOF置信度估计。
7. 所有保存的train_index、test_index和valid_index均为X_raw中的原始行位置。
8. Gisette仅使用带标签的训练集和验证集，不使用无标签测试集。

"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import re
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# ============================================================
# 1. 基本配置
# ============================================================


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = SCRIPT_DIR / "raw_data"
DEFAULT_OUTPUT = SCRIPT_DIR / "preprocessed_14.joblib"
DEFAULT_SEEDS = (
44, 45, 46, 48, 49,
50, 54, 58, 60, 61
)
PROTOCOL_VERSION = "SR14_v1"

# 数据集键、ZIP名称、样本数、特征数、正类数量、正类标签、负类标签
DATASETS = [
    ("sonar", "Sonar", 208, 60, 111, "M", "R"),
    ("ionosphere", "Ionosphere", 351, 34, 225, "g", "b"),
    ("cardiovascular_disease", "Cardiovascular Disease", 70000, 11, 34979, "1", "0"),
    ("gisette", "Gisette", 7000, 5000, 3500, "1", "-1"),
    ("phishing_websites", "Phishing Websites", 11055, 30, 4898, "-1", "1"),
    ("banknote", "Banknote Authentication", 1372, 4, 610, "1", "0"),
    ("htru2", "HTRU2", 17898, 8, 1639, "1", "0"),
    ("mushroom", "Mushroom", 8124, 22, 3916, "p", "e"),
    ("fgtable_dry_bean", "Dry Bean", 13611, 16, 6796,
     "BARBUNYA DERMASON HOROZ", "BOMBAY CALI SEKER SIRA"),
    ("magic", "MAGIC", 19020, 10, 6688, "h", "g"),
    ("letter_img", "Letter", 20000, 16, 9940,
     "A B C D E F G H I J K L M", "N O P Q R S T U V W X Y Z"),
    ("fgtable_image_segmentation", "Image Segmentation", 2310, 19, 990,
     "BRICKFACE FOLIAGE SKY", "CEMENT GRASS PATH WINDOW"),
    ("fgtable_vehicle", "Vehicle", 846, 18, 417, "bus van", "opel saab"),
    ("optical_digits", "Optical Digits", 5620, 64, 2798, "5 6 7 8 9", "0 1 2 3 4"),
]


# ============================================================
# 2. 类别字段定义
# ============================================================


CATEGORICAL_COLUMNS = {
    "cardiovascular_disease": [
        "gender", "cholesterol", "gluc", "smoke", "alco", "active",
    ],
}

MUSHROOM_COLUMNS = [
    "cap-shape", "cap-surface", "cap-color", "bruises",
    "odor", "gill-attachment", "gill-spacing", "gill-size",
    "gill-color", "stalk-shape", "stalk-root",
    "stalk-surface-above-ring", "stalk-surface-below-ring",
    "stalk-color-above-ring", "stalk-color-below-ring",
    "veil-type", "veil-color", "ring-number", "ring-type",
    "spore-print-color", "population", "habitat",
]


# ============================================================
# 3. 基础读取函数
# ============================================================


# 计算原始字节内容的 SHA-256，用于记录输入文件指纹，便于复现实验时核对数据来源。
def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


# 统一按 UTF-8（兼容 BOM）解码文本，避免不同数据文件的编码标记影响字段读取。
def decode_text(data):
    return data.decode("utf-8-sig")


# 统一原始标签的字符串表示，例如将数值型的“1.0”规范为“1”，以便后续严格匹配标签映射。
def normalize_label(value):
    value = str(value).strip()
    if value.upper() in {"TRUE", "FALSE"}:
        return value.upper()
    if re.fullmatch(r"[+-]?\d+(?:\.0+)?", value):
        return str(int(value.split(".")[0]))
    return value


# 在 ZIP 内部按完整路径或路径后缀定位目标文件，并要求匹配结果唯一，避免误读同名文件。
def find_member(z, requested):
    suffix = requested.replace("\\", "/").casefold()
    matches = [n for n in z.namelist() if not n.endswith("/") and
               (n.replace("\\", "/").casefold() == suffix or
                n.replace("\\", "/").casefold().endswith("/" + suffix))]
    if len(matches) != 1:
        raise ValueError(f"需要唯一文件 {requested!r}，实际候选为 {matches}")
    return matches[0]


# 检查解析后的数据是否为空、字段名是否重复，以及每条记录的字段数是否一致。
def check_rows(names, rows, context):
    if not rows or not names or len(names) != len(set(names)):
        raise ValueError(f"{context}: 数据为空或字段名重复")
    for i, row in enumerate(rows, 1):
        if len(row) != len(names):
            raise ValueError(f"{context}: 第 {i} 条记录有 {len(row)} 列，应有 {len(names)} 列")
    return names, rows


# 读取 CSV/逗号分隔/空白分隔文本；根据数据文件是否含表头决定字段名的生成方式。
def read_delimited(data, *, delimiter=",", header=False, whitespace=False):
    text = decode_text(data)
    if whitespace:
        rows = [line.split() for line in text.splitlines() if line.strip()]
    else:
        rows = [[v.strip() for v in row]
                for row in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
                if row and any(v.strip() for v in row)]
    if not rows:
        raise ValueError("源文件没有记录")
    names = rows.pop(0) if header else [f"A{i + 1}" for i in range(len(rows[0]))]
    return check_rows(names, rows, "分隔文本")


# 去除 ARFF 字段定义或数据值外围的引号，保留字段和值本身。
def unquote(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return value.strip()


# 解析当前数据集使用的稠密 ARFF 文件，同时检查属性声明、数据列数及类别取值是否合法。
def read_arff(data):
    names, types, data_lines = [], [], []
    in_data = False
    pattern = r"@attribute\s+(?:'([^']+)'|\"([^\"]+)\"|(\S+))\s+(.+)"
    for line in decode_text(data).splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if in_data:
            if line.startswith("{"):
                raise ValueError("不支持稀疏 ARFF")
            data_lines.append(line)
        elif line.lower().startswith("@attribute"):
            match = re.fullmatch(pattern, line, re.IGNORECASE)
            if match is None:
                raise ValueError(f"无法解析 ARFF 属性：{line}")
            names.append(next(v for v in match.groups()[:3] if v is not None))
            types.append(match.group(4).strip())
        elif line.lower() == "@data":
            in_data = True
    if not in_data:
        raise ValueError("ARFF 缺少 @data")
    rows = [[unquote(v) for v in row] for row in csv.reader(data_lines)]
    check_rows(names, rows, "ARFF")
    for i, declared in enumerate(types):
        actual = {row[i] for row in rows} - {"", "?"}
        if declared.startswith("{") and declared.endswith("}"):
            allowed = {unquote(v) for v in declared[1:-1].split(",")}
            if actual - allowed:
                raise ValueError(f"{names[i]} 存在 ARFF 未声明类别：{actual - allowed}")
        elif declared.lower() not in {"numeric", "real", "integer"}:
            raise ValueError(f"未支持的 ARFF 属性类型：{declared}")
    return names, rows


def read_member(z, requested, used_files):

    member = find_member(z, requested)
    content = z.read(member)
    used_files[member] = sha256_bytes(content)
    return content


# ============================================================
# 4. 原始数据压缩包读取
# ============================================================


# 统一封装原始数据目录/外层ZIP的访问方式，供后续数据集解析函数调用。
class RawArchiveSource:

    # 初始化数据源路径；判断输入是文件夹还是外层 ZIP，并记录外层文件指纹。
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.outer = None
        if self.path.is_file():
            self.outer = zipfile.ZipFile(self.path)
            self.source_sha256 = sha256_bytes(self.path.read_bytes())
        elif self.path.is_dir():
            self.source_sha256 = None
        else:
            raise FileNotFoundError(f"找不到原始数据：{self.path}")

    # 根据数据集名称读取对应 ZIP 的字节内容，同时返回其来源位置，供元数据记录使用。
    def read_dataset_archive(self, name):
        filename = name + ".zip"
        if self.outer is not None:
            member = find_member(self.outer, filename)
            return self.outer.read(member), str(self.path) + "::" + member
        matches = [p for p in self.path.rglob("*.zip") if p.name.casefold() == filename.casefold()]
        if len(matches) != 1:
            raise ValueError(f"目录中需要唯一的 {filename}，实际找到 {len(matches)} 个")
        return matches[0].read_bytes(), str(matches[0])

    # 关闭外层 ZIP 文件句柄，释放文件资源。
    def close(self):
        if self.outer is not None:
            self.outer.close()

    # 支持 with 语句管理数据源对象。
    def __enter__(self):
        return self

    # 离开 with 代码块时自动关闭数据源。
    def __exit__(self, exc_type, exc, traceback):
        self.close()


# ============================================================
# 5. 各数据集原始文件解析
# ============================================================


# 按数据集 ZIP 中的实际文件名读取普通表格数据；对多文件数据集按指定顺序合并，并核验分文件样本数。
def parse_raw_table(key, payload):
    used_files, part_counts = {}, {}

    with zipfile.ZipFile(io.BytesIO(payload)) as z:

        def read(filename):
            member = find_member(z, filename)
            content = z.read(member)
            used_files[member] = sha256_bytes(content)
            return content

        def combine(filenames, *, whitespace=False, expected_counts=None):
            combined, first_names = [], None
            local_counts = []

            for filename in filenames:
                current_names, current_rows = read_delimited(
                    read(filename), whitespace=whitespace
                )

                if first_names is not None and current_names != first_names:
                    raise ValueError(
                        f"{key}: 合并文件的字段数或字段名不一致"
                    )

                first_names = current_names
                local_counts.append(len(current_rows))
                part_counts[filename] = len(current_rows)
                combined.extend(current_rows)

            if expected_counts is not None and local_counts != list(expected_counts):
                raise ValueError(
                    f"{key}: 分文件样本数为{local_counts}，"
                    f"预期为{list(expected_counts)}"
                )

            return first_names, combined

        # Sonar 与 Ionosphere 均为无表头文本：最后一列是类别标签。
        if key == "sonar":
            names, rows = read_delimited(
                read("sonar.all-data")
            )

        elif key == "ionosphere":
            names, rows = read_delimited(
                read("ionosphere.data")
            )

        # Cardiovascular Disease 使用分号分隔且带表头；id只作记录标识，不作为预测特征。
        elif key == "cardiovascular_disease":
            names, rows = read_delimited(
                read("cardio_train.csv"),
                delimiter=";",
                header=True
            )
            if names[0] != "id" or names[-1] != "cardio":
                raise ValueError(
                    "Cardiovascular Disease字段结构不符合预期"
                )

        # Optical Digits 将训练文件和测试文件按原文件顺序纵向合并。
        elif key == "optical_digits":
            names, rows = combine(
                ["optdigits.tra", "optdigits.tes"],
                expected_counts=[3823, 1797]
            )

        # Vehicle 由 xa 到 xi 九个文件组成，按字母顺序合并，每个文件应有94条记录。
        elif key == "fgtable_vehicle":
            names, rows = combine(
                [f"xa{letter}.dat" for letter in "abcdefghi"],
                whitespace=True,
                expected_counts=[94] * 9
            )

        # Image Segmentation 的两个文件均含说明文字，先定位 REGION-CENTROID 表头再解析记录。
        elif key == "fgtable_image_segmentation":
            names, rows = None, []

            for filename, expected_n in [
                ("segmentation.data", 210),
                ("segmentation.test", 2100),
            ]:
                lines = decode_text(read(filename)).splitlines()

                header_positions = [
                    i for i, line in enumerate(lines)
                    if line.strip().startswith("REGION-CENTROID")
                ]

                if len(header_positions) != 1:
                    raise ValueError(
                        f"{filename}: 无法唯一确定特征表头"
                    )

                start = header_positions[0]
                current_names = [
                    "class"
                ] + [
                    value.strip()
                    for value in lines[start].split(",")
                ]

                body = [
                    line for line in lines[start + 1:]
                    if line.strip()
                    and not line.lstrip().startswith((";", "%"))
                ]

                current_rows = [
                    [value.strip() for value in row]
                    for row in csv.reader(body)
                ]

                check_rows(current_names, current_rows, filename)

                if len(current_rows) != expected_n:
                    raise ValueError(
                        f"{filename}: 实际{len(current_rows)}行，"
                        f"预期{expected_n}行"
                    )

                if names is not None and names != current_names:
                    raise ValueError(
                        f"{filename}: 与另一分文件字段不一致"
                    )

                names = current_names
                rows.extend(current_rows)
                part_counts[filename] = len(current_rows)

        # Dry Bean 从 ARFF 的属性声明和数据区读取，目标类别列由文件字段顺序确定。
        elif key == "fgtable_dry_bean":
            names, rows = read_arff(
                read("DryBeanDataset/Dry_Bean_Dataset.arff")
            )
            part_counts["DryBeanDataset/Dry_Bean_Dataset.arff"] = len(rows)

        # Phishing Websites 从 ARFF 文件读取；目标列按该文件最后一个属性处理。
        elif key == "phishing_websites":
            names, rows = read_arff(
                read("Training Dataset.arff")
            )
            part_counts["Training Dataset.arff"] = len(rows)

        else:
            filename = {
                "banknote": "data_banknote_authentication.txt",
                "htru2": "HTRU_2.csv",
                "letter_img": "letter-recognition.data",
                "magic": "magic04.data",
                "mushroom": "agaricus-lepiota.data",
            }.get(key)

            if filename is None:
                raise KeyError(
                    f"未定义的数据集读取方式：{key}"
                )

            names, rows = read_delimited(
                read(filename)
            )
            part_counts[filename] = len(rows)

    check_rows(names, rows, key)

    # 目标列位置：Letter、Mushroom、Image Segmentation为首列，
    # 其余表格数据集为末列。
    target = (
        0
        if key in {
            "letter_img",
            "mushroom",
            "fgtable_image_segmentation",
        }
        else len(names) - 1
    )

    # Cardiovascular Disease中的id仅作为记录标识，不作为预测特征。
    id_col = 0 if key == "cardiovascular_disease" else None

    return names, rows, target, id_col, used_files, part_counts

# 读取 Gisette 中带标签的训练集和验证集特征及标签，按原文件顺序合并；不读取没有标签的测试特征。
def parse_gisette(payload):
    """读取Gisette中具有标签的train与valid数据；不使用无标签test.data。"""
    used_files, part_counts = {}, {}

    with zipfile.ZipFile(io.BytesIO(payload)) as z:

        def read(filename):
            member = find_member(z, filename)
            content = z.read(member)
            used_files[member] = sha256_bytes(content)
            return content

        X_train = np.loadtxt(
            io.BytesIO(read("GISETTE/gisette_train.data")),
            dtype=np.float32
        )
        y_train = np.loadtxt(
            io.BytesIO(read("GISETTE/gisette_train.labels")),
            dtype=np.int8
        ).reshape(-1)

        X_valid = np.loadtxt(
            io.BytesIO(read("gisette_valid.data")),
            dtype=np.float32
        )
        y_valid = np.loadtxt(
            io.BytesIO(read("gisette_valid.labels")),
            dtype=np.int8
        ).reshape(-1)

    if X_train.shape != (6000, 5000):
        raise ValueError(
            f"Gisette训练特征形状异常：{X_train.shape}"
        )
    if X_valid.shape != (1000, 5000):
        raise ValueError(
            f"Gisette验证特征形状异常：{X_valid.shape}"
        )
    if y_train.shape != (6000,) or y_valid.shape != (1000,):
        raise ValueError("Gisette特征与标签数量不匹配")
    if set(np.unique(y_train)) != {-1, 1}:
        raise ValueError("Gisette训练标签必须为-1/+1")
    if set(np.unique(y_valid)) != {-1, 1}:
        raise ValueError("Gisette验证标签必须为-1/+1")
    if not np.isfinite(X_train).all() or not np.isfinite(X_valid).all():
        raise ValueError("Gisette特征中存在NaN或Inf")

    X = np.vstack([X_train, X_valid])
    labels = np.concatenate([y_train, y_valid])

    part_counts.update({
        "GISETTE/gisette_train.data": len(X_train),
        "GISETTE/gisette_train.labels": len(y_train),
        "gisette_valid.data": len(X_valid),
        "gisette_valid.labels": len(y_valid),
    })

    return X, labels, used_files, part_counts
# 根据完整原始特征行生成重复样本组标识；标签和行索引不参与分组，供外层及内层划分隔离重复样本。


# ============================================================
# 6. 重复样本分组与统一数据集构建
# ============================================================

def row_group_ids(X):
    """基于完整原始特征行建立重复组；不包含索引、标签或 ID。"""
    return pd.util.hash_pandas_object(X, index=False).to_numpy(dtype=np.uint64)



# 完成单个数据集从 ZIP 到统一数据结构的转换，包括目标列剥离、正负类映射、字段类型规范化、重复组识别及数据审计元数据生成。
def load_dataset(source, spec):
    key, name, expected_n, expected_d, expected_pos, positive_text, negative_text = spec
    payload, archive_location = source.read_dataset_archive(name)

    # Gisette 的带标签 train/valid 文件采用专门读取函数；其余数据集统一走表格读取函数。
    if key == "gisette":
        matrix, raw_labels, used_files, part_counts = parse_gisette(payload)

        X = pd.DataFrame(
            matrix,
            columns=[f"A{i + 1}" for i in range(expected_d)]
        )
        labels = [normalize_label(value) for value in raw_labels]
        target_name = "label"
        excluded_id = False

    else:
        names, rows, target, id_col, used_files, part_counts = parse_raw_table(
            key, payload
        )

        keep = [
            i for i in range(len(names))
            if i != target and i != id_col
        ]

        if (len(rows), len(keep)) != (expected_n, expected_d):
            raise ValueError(
                f"{name}: 实际样本数/特征数为{(len(rows), len(keep))}，"
                f"预期为{(expected_n, expected_d)}"
            )

        labels = [
            normalize_label(row[target])
            for row in rows
        ]

        feature_names = [names[i] for i in keep]

        headerless = {
            "sonar",
            "ionosphere",
            "banknote",
            "htru2",
            "letter_img",
            "magic",
            "fgtable_vehicle",
            "optical_digits",
        }

        if key in headerless:
            feature_names = [
                f"A{i + 1}" for i in range(expected_d)
            ]
        elif key == "mushroom":
            feature_names = MUSHROOM_COLUMNS.copy()

        X = pd.DataFrame(
            [
                [row[i].strip() for i in keep]
                for row in rows
            ],
            columns=feature_names
        )

        target_name = names[target]
        excluded_id = key == "cardiovascular_disease"

    # 按数据集定义的正负类原始标签进行二值化，统一得到 y∈{0,1}。
    positive = set(positive_text.split())
    negative = set(negative_text.split())
    observed = set(labels)

    if positive & negative or observed != positive | negative:
        raise ValueError(
            f"{name}: 原始类别与预设映射不一致；"
            f"实际类别={sorted(observed)}，"
            f"正类={sorted(positive)}，负类={sorted(negative)}"
        )

    y = np.asarray(
        [int(label in positive) for label in labels],
        dtype=np.int8
    )

    if (len(X), X.shape[1]) != (expected_n, expected_d):
        raise ValueError(
            f"{name}: 最终特征形状为{(len(X), X.shape[1])}，"
            f"预期为{(expected_n, expected_d)}"
        )

    if int(y.sum()) != expected_pos:
        raise ValueError(
            f"{name}: 正类数量为{int(y.sum())}，"
            f"预期为{expected_pos}"
        )

    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{name}: 映射后不是完整二分类标签")

    # 类别字段定义：Mushroom 与 Phishing 的全部预测字段按类别处理；其余按配置表确定。
    categorical = (
        list(X.columns)
        if key in {"mushroom", "phishing_websites"}
        else CATEGORICAL_COLUMNS.get(key, []).copy()
    )

    if set(categorical) - set(X.columns):
        raise ValueError(
            f"{name}: 缺少预设类别字段{set(categorical) - set(X.columns)}"
        )

    for column in X.columns:
        values = X[column].map(
            lambda value: np.nan
            if value is None or str(value).strip() in {"", "?"}
            else value
        )

        if column in categorical:
            X[column] = values.astype(object)
        else:
            X[column] = pd.to_numeric(
                values,
                errors="raise"
            )
            if np.isinf(X[column].to_numpy(dtype=float)).any():
                raise ValueError(
                    f"{name}.{column}: 存在无穷值"
                )

    # 基于未填补、未缩放的完整原始特征行识别重复样本；相同特征行归入同一组。
    groups = row_group_ids(X)
    _, counts = np.unique(groups, return_counts=True)

    # 统计相同特征对应不同标签的重复样本组。
    conflicts = (
        pd.DataFrame({"group": groups, "y": y})
        .groupby("group")["y"]
        .nunique()
    )

    # 筛选存在标签冲突的重复组。
    conflict_groups = conflicts[conflicts > 1].index

    # 统计冲突组涉及的全部样本数量。
    group_series = pd.Series(groups)
    conflict_group_sizes = group_series.value_counts().reindex(
        conflict_groups
    )

    conflict_group_count = len(conflict_groups)
    conflict_sample_count = int(conflict_group_sizes.sum())

    # 超出每组保留一条记录后的冲突重复记录数量。
    conflict_extra_count = int(
        (conflict_group_sizes - 1).sum()
    )

    metadata = {
        "dataset": key,
        "name": name,
        "n_samples": len(X),
        "raw_n_features": len(X.columns),
        "archive": archive_location,
        "archive_sha256": sha256_bytes(payload),
        "selected_file_sha256": used_files,
        "part_counts": part_counts,
        "target_column": target_name,
        "original_label_counts": dict(sorted(Counter(labels).items())),
        "label_mapping": {
            **{value: 1 for value in sorted(positive)},
            **{value: 0 for value in sorted(negative)},
        },
        "positive_count": int(y.sum()),
        "negative_count": int(len(y) - y.sum()),
        "numeric_columns": [
            column for column in X.columns
            if column not in categorical
        ],
        "categorical_columns": categorical,
        "missing_cells_by_column": {
            column: int(X[column].isna().sum())
            for column in X.columns
            if X[column].isna().any()
        },
        "constant_columns": [
            column for column in X.columns
            if X[column].nunique(dropna=False) == 1
        ],
        "duplicate_groups": int((counts > 1).sum()),
        "duplicate_extra_rows": int((counts - 1).sum()),
        # 标签冲突诊断信息，不删除、不修改任何原始样本。
        "conflicting_binary_label_groups": conflict_group_count,
        "conflicting_binary_label_rows": conflict_sample_count,
        "conflicting_binary_label_extra_rows": conflict_extra_count,
        "excluded_id": excluded_id,
        "excluded_id_columns": ["id"] if excluded_id else [],
        "notes": (
            ["Gisette仅合并具有标签的train与valid文件；未使用无标签test.data。"]
            if key == "gisette" else []
        ),
    }

    return {
        "X_raw": X,
        "y": y,
        "groups": groups,
        "metadata": metadata,
        "outer": {},
    }

# 所有数据集仅删除当前训练分区全缺失列；
# Gisette额外删除当前训练分区零方差数值列；
# 数值列采用中位数填补和MinMax缩放，
# 类别列采用众数填补和One-Hot编码。


# ============================================================
# 7. 训练分区拟合预处理器与数据转换
# ============================================================


def fit_preprocessor(X_train_raw,
                     *,
                     drop_zero_variance_numeric=False
                     ):
    """仅使用当前训练分区拟合预处理器。所有数据集：1. 删除训练分区全缺失特征。2. 数值特征中位数填补。
    3. MinMaxScaler归一化。4. 类别特征众数填补和One-Hot编码。
仅Gisette：额外删除训练分区中方差为0的数值特征。验证集和测试集同步使用训练阶段确定的特征列。"""

    # 检查输入格式和字段名
    if not isinstance(X_train_raw, pd.DataFrame) or X_train_raw.columns.duplicated().any():
        raise ValueError("预处理输入必须是具有唯一字段名的 DataFrame")

    # 1. 删除训练分区全缺失的特征
    dropped_all_missing = [c for c in X_train_raw.columns if X_train_raw[c].isna().all()]
    keep = [c for c in X_train_raw.columns if c not in dropped_all_missing]
    if not keep:
        raise ValueError("当前训练分区全部字段均缺失")

    # 2. 区分数值特征和类别特征

    numeric = list(X_train_raw[keep].select_dtypes(include=[np.number]).columns)
    categorical = [c for c in keep if c not in numeric]

    # 3. 仅对Gisette删除训练分区零方差数值特征
    dropped_zero_variance_numeric = []
    if drop_zero_variance_numeric:
       # nunique只检查当前训练分区的非缺失取值。
       # 因为全缺失列已经在前面删除，
       # 所以取值数量不超过1意味着该特征在训练分区为常量。
       dropped_zero_variance_numeric = [ c for c in numeric if X_train_raw[c].nunique(dropna=True) <= 1]
       # 从训练、验证和测试共同使用的特征清单中删除
       dropped_set = set(dropped_zero_variance_numeric)
       keep = [c for c in keep if c not in dropped_set]
       numeric = [c for c in numeric if c not in dropped_set]
    if not keep:
        raise ValueError("删除无效特征后没有可用特征")

    # 4. 创建One-Hot编码器
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", drop=None, sparse_output=False)
    except TypeError:  # 兼容较早 sklearn；不改变编码规则。
        encoder = OneHotEncoder(handle_unknown="ignore", drop=None, sparse=False)

    # 5. 建立数值特征和类别特征预处理流水线
    transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", MinMaxScaler(feature_range=(0, 1), clip=False)),
            ]), numeric),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", encoder),
            ]), categorical),
        ],
        remainder="drop", sparse_threshold=0.0,
    )
    # 6.所有填补统计量、缩放范围和类别编码词表均只在训练分区拟合。
    transformer.fit(X_train_raw.loc[:, keep])

    # 7. 保存预处理状态及特征删除记录
    return {
        # 最终保留的原始特征列
        "keep_columns": keep,
        # 仅记录训练分区全缺失的特征
        "dropped_all_missing_columns": dropped_all_missing,
        # 单独记录Gisette删除的零方差数值特征
        "dropped_zero_variance_numeric_columns":dropped_zero_variance_numeric,
        # 记录是否启用了零方差筛选
        "zero_variance_filter_enabled":bool(drop_zero_variance_numeric),
        # 最终参与预处理的数值特征和类别特征
        "numeric_columns": numeric, "categorical_columns": categorical,
        # 保存转换后的特征名称
        "output_feature_names": list(transformer.get_feature_names_out()),
        # 保存已经拟合的预处理器
        "transformer": transformer,
    }


# 使用已经在训练分区拟合的预处理器转换指定数据，不在验证/测试数据上重新拟合任何参数。
def transform_preprocessor(state, X_raw):
    missing = set(state["keep_columns"]) - set(X_raw.columns)
    if missing:
        raise ValueError(f"待变换数据缺少训练字段：{missing}")
    transformed = state["transformer"].transform(X_raw.loc[:, state["keep_columns"]])
    array = np.asarray(transformed, dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("预处理后存在 NaN/Inf 或维度错误")
    return array

# 检查训练与验证/测试索引的合法性、类别完整性、索引互斥，以及重复特征组是否跨分区。

# ============================================================
# 8. 外层与内层数据划分及隔离检查
# ============================================================

def validate_partition(y, groups, train_index, valid_index):
    left, right = np.asarray(train_index), np.asarray(valid_index)
    for indices in [left, right]:
        if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or
                len(indices) == 0 or indices.min() < 0 or indices.max() >= len(y) or
                len(np.unique(indices)) != len(indices)):
            raise ValueError("划分索引为空、重复、越界或类型不正确")
        if len(np.unique(y[indices])) != 2:
            raise ValueError("训练分区和验证/测试分区都必须包含两个类别")
    if np.intersect1d(left, right).size:
        raise ValueError("训练与验证/测试索引重叠")
    if np.intersect1d(groups[left], groups[right]).size:
        raise ValueError("重复组跨越了训练和验证/测试分区")


# 生成外层训练/测试划分；没有重复组时采用分层随机划分，有重复组时在候选分组划分中选择样本比例和类别比例较接近目标的方案。
def split_indices(y, groups, *, test_size=0.30, seed=42):
    y, groups = np.asarray(y), np.asarray(groups)
    if y.ndim != 1 or groups.ndim != 1 or len(y) != len(groups) or set(np.unique(y)) != {0, 1}:
        raise ValueError("划分要求长度相同的 groups 和二分类 0/1 标签")
    if not 0 < test_size < 1:
        raise ValueError("test_size 必须在 (0, 1) 内")
    if len(np.unique(groups)) == len(groups):
        train, test = train_test_split(np.arange(len(y)), test_size=test_size,
                                      random_state=int(seed), stratify=y)
        splitter_name = "StratifiedShuffleSplit"
    else:
        splitter = GroupShuffleSplit(n_splits=256, test_size=test_size, random_state=int(seed))
        best, best_key = None, None
        overall_positive = float(np.mean(y == 1))
        for train_candidate, test_candidate in splitter.split(np.zeros(len(y)), y, groups):
            if len(np.unique(y[train_candidate])) < 2 or len(np.unique(y[test_candidate])) < 2:
                continue
            size_error = abs(len(test_candidate) / len(y) - test_size)
            balance_error = (abs(np.mean(y[train_candidate] == 1) - overall_positive) +
                             abs(np.mean(y[test_candidate] == 1) - overall_positive))
            candidate_key = (size_error + 2.0 * balance_error,
                             abs(len(test_candidate) - int(round(len(y) * test_size))),
                             int(test_candidate[0]))
            if best_key is None or candidate_key < best_key:
                best_key, best = candidate_key, (train_candidate, test_candidate)
        if best is None:
            raise RuntimeError("无法生成双类且组隔离的划分；不会退回普通行级划分")
        train, test = best
        splitter_name = "GroupShuffleSplit_256_candidates"
    train, test = np.asarray(train, dtype=np.int64), np.asarray(test, dtype=np.int64)
    validate_partition(y, groups, train, test)
    if len(train) + len(test) != len(y):
        raise RuntimeError("划分未覆盖全部样本")
    return train, test, splitter_name


# 仅在外层训练样本中建立严格的5折×3次OOF索引；存在重复样本时使用分层分组折分配，确保同一重复组不跨折。
def make_inner_plan(dataset, outer_train_index, *, seed, requested_folds=5, repeats=3):
    """在外层训练样本上生成严格 5 折 x 3 次 OOF 计划；重复组始终隔离。"""
    if int(requested_folds) != 5 or int(repeats) != 3:
        raise ValueError("SampleRouted 固定使用 5 折 x 3 次，不允许更改折数或重复次数")
    outer_train_index = np.asarray(outer_train_index, dtype=np.int64)
    y = dataset["y"][outer_train_index]
    groups = dataset["groups"][outer_train_index]
    classes, counts = np.unique(y, return_counts=True)
    if set(classes) != {0, 1}:
        raise ValueError("内层训练数据必须包含两个类别")
    if int(counts.min()) < 5:
        raise RuntimeError("外层训练集中少数类样本不足，无法执行严格 5 折 OOF")
    has_duplicates = len(np.unique(groups)) < len(groups)
    if has_duplicates:
        class_group_counts = [len(np.unique(groups[y == c])) for c in classes]
        if min(class_group_counts) < 5:
            raise RuntimeError("重复组隔离后某类别独立组不足 5 个，无法执行严格 5 折 OOF")
    # 每次重复使用不同但可复现的随机种子，避免三次OOF采用相同折分配。
    seeds = [int(seed) + repeat * 10000 for repeat in range(repeats)]
    plans = []
    splitter_name = "StratifiedGroupKFold" if has_duplicates else "StratifiedKFold"
    for repeat_id, split_seed in enumerate(seeds, 1):
        cv = (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=split_seed)
              if has_duplicates else
              StratifiedKFold(n_splits=5, shuffle=True, random_state=split_seed))
        try:
            iterator = (cv.split(np.zeros(len(y)), y, groups) if has_duplicates
                        else cv.split(np.zeros(len(y)), y))
            folds = list(iterator)
        except ValueError as exc:
            raise RuntimeError(f"无法构造严格 5 折 OOF："
                               f"{dataset.get('metadata', {}).get('dataset')} "
                               f"split_seed={split_seed}") from exc
        if len(folds) != 5:
            raise RuntimeError("内层 OOF 折数不是 5")
        validation_seen = np.zeros(len(y), dtype=np.int8)
        for fold_id, (train, validation) in enumerate(folds, 1):
            validate_partition(y, groups, train, validation)
            validation_seen[validation] += 1
            # 记录当前折训练集和验证集的类别比例。
            train_positive_rate = float(np.mean(y[train] == 1))
            valid_positive_rate = float(np.mean(y[validation] == 1))

            # 保存折分配信息及类别比例。
            plans.append({
                "repeat": repeat_id,
                "fold": fold_id,
                "split_seed": split_seed,
                "train_index": outer_train_index[train],
                "valid_index": outer_train_index[validation],
                "train_positive_rate": train_positive_rate,
                "valid_positive_rate": valid_positive_rate,
            })

        if not np.all(validation_seen == 1):
            raise RuntimeError("每次重复的 5 个验证折未恰好覆盖外层训练样本一次")
    # 检查最终保存的OOF计划是否恰好为5折×3次。
    expected_pairs = {
        (repeat_id, fold_id)
        for repeat_id in range(1, repeats + 1)
        for fold_id in range(1, 6)
        }

    actual_pairs = {
        (item["repeat"], item["fold"])
        for item in plans
        }

    if len(plans) != 15 or actual_pairs != expected_pairs:
        raise RuntimeError(
            f"OOF计划数量或折编号异常："
            f"实际记录数={len(plans)}，"
            f"预期记录数=15"
            )
    return {
        "requested_folds": 5, "effective_folds": 5,
        "repeats": 3, "index_space": "X_raw_row_positions",
        "splitter": splitter_name, "folds": plans,
    }


# 对给定训练/验证索引执行一次完整预处理：只在训练部分拟合预处理器，再分别转换训练和验证部分。

# ============================================================
# 9. 生成外层/内层预处理结果
# ============================================================

def prepare_pair(dataset, train_index, valid_index):
    """任何层级都通过这里重新拟合训练分区；验证集只执行 transform。"""
    train_index = np.asarray(train_index, dtype=np.int64)
    valid_index = np.asarray(valid_index, dtype=np.int64)
    validate_partition(dataset["y"], dataset["groups"], train_index, valid_index)
    raw = dataset["X_raw"]
    train_raw, valid_raw = raw.iloc[train_index], raw.iloc[valid_index]
    # 关键防泄露步骤：每个训练/验证配对都重新拟合自己的预处理器。
    dataset_key = dataset.get("metadata", {}).get("dataset")
    # 仅对Gisette启用训练分区零方差数值特征删除。
    # 其余13个数据集完全沿用原有特征保留规则。
    state = fit_preprocessor(
        train_raw,
        drop_zero_variance_numeric=(dataset_key == "gisette")
    )

    return {
        "train_index": train_index, "valid_index": valid_index,
        "X_train": transform_preprocessor(state, train_raw),
        "X_valid": transform_preprocessor(state, valid_raw),
        "y_train": dataset["y"][train_index].copy(),
        "y_valid": dataset["y"][valid_index].copy(),
        "preprocessor": state,
        "group_overlap": 0,
    }


# 生成一个随机种子的外层7:3划分，完成外层训练/测试预处理，并附加内层5折×3次OOF计划。
def prepare_outer(dataset, seed):
    train, test, splitter_name = split_indices(dataset["y"], dataset["groups"], seed=seed)
    prepared = prepare_pair(dataset, train, test)
    prepared["test_index"] = prepared.pop("valid_index")
    prepared["X_test"] = prepared.pop("X_valid")
    prepared["y_test"] = prepared.pop("y_valid")
    # 保存外层划分信息和类别分布，便于后续检查。
    prepared.update({
        "seed": int(seed), "splitter": splitter_name,
        # 实际训练集、测试集比例
        "actual_train_fraction": len(train) / len(dataset["y"]),
        "actual_test_fraction": len(test) / len(dataset["y"]),
        # 训练集、测试集的类别分布
        "train_positive_rate": float(np.mean(dataset["y"][train] == 1)),
        "test_positive_rate": float(np.mean(dataset["y"][test] == 1)),
        "inner_plan": make_inner_plan(dataset, train, seed=seed),
    })
    return prepared


# 按需逐折生成内层预处理结果；每一折重新拟合预处理器，避免使用外层整体预处理结果造成折间信息泄露。
def iter_inner_preprocessed(dataset, seed):
    """按需逐折拟合，避免使用在完整外层训练集上已经拟合的预处理状态。"""
    plan = dataset["outer"][int(seed)]["inner_plan"]
    for fold in plan["folds"]:
        prepared = prepare_pair(dataset, fold["train_index"], fold["valid_index"])
        prepared.update({k: fold[k] for k in ["repeat", "fold", "split_seed"]})
        yield prepared


# 提供可选的外层训练集内部验证划分接口，供需要内部验证集选择训练轮数的深度模型使用；本函数本身不训练模型。
def prepare_dl_validation(dataset, seed, validation_fraction=0.20):
    """可选接口：仅在外层训练集内部划分、拟合。四个深度模型可共享此结果。

    用内部验证选择轮数后，重新初始化模型，用 prepare_outer 的完整训练结果重训。
    此函数不训练网络，不决定轮数、批量大小或其他网络参数。
    """
    outer_train = dataset["outer"][int(seed)]["train_index"]
    local_train, local_valid, splitter_name = split_indices(
        dataset["y"][outer_train], dataset["groups"][outer_train],
        test_size=validation_fraction, seed=int(seed),
    )
    prepared = prepare_pair(dataset, outer_train[local_train], outer_train[local_valid])
    prepared["splitter"] = splitter_name
    prepared["actual_validation_fraction"] = len(local_valid) / len(outer_train)
    return prepared


# 将完整预处理数据包写入 joblib 临时文件，写入成功后再替换目标文件，降低中断时产生损坏文件的风险。

# ============================================================
# 10. 结果保存与命令行入口
# ============================================================


def save_package(package, output, *, overwrite=False):
    """只产生一个压缩 joblib；写完后才替换目标，避免留下半成品。"""
    output = Path(output).expanduser().resolve()
    if output.suffix.lower() != ".joblib":
        raise ValueError("输出文件后缀应为 .joblib")
    if output.exists() and not overwrite:
        raise FileExistsError(f"输出已存在：{output}；需更换路径或显式传入 --overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=output.stem + "_", suffix=".tmp",
                                     dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        joblib.dump(package, temporary, compress=3)
        if output.exists() and not overwrite:
            raise FileExistsError(f"输出已存在：{output}")
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


# 解析命令行参数，按指定数据集和随机种子执行读取、外层划分、内层OOF索引生成，最后保存统一数据包。
def main():
    parser = argparse.ArgumentParser(description="14 数据集预处理；不训练模型；SampleRouted 使用严格 5 折 x 3 次 OOF。")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="datasets.zip，或包含 14 个独立数据集 ZIP 的目录")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--datasets", nargs="+", choices=[item[0] for item in DATASETS],
                        help="默认处理全部 14 个；传入数据集键可选择子集")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--overwrite", action="store_true", help="显式允许覆盖同名输出")
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or any(seed < 0 or seed > 2**32 - 1 - 20000 for seed in args.seeds):
        parser.error("种子不能重复，且应为可用于 NumPy RandomState 的非负整数（预留内层偏移）")
    if args.datasets and len(args.datasets) != len(set(args.datasets)):
        parser.error("数据集键不能重复")
    if args.source.resolve() == args.output.resolve():
        parser.error("输出不能覆盖原始输入")
    if args.output.suffix.lower() != ".joblib":
        parser.error("输出文件必须使用 .joblib 后缀")
    if args.output.exists() and not args.overwrite:
        parser.error(f"输出已存在：{args.output}；请更换路径或使用 --overwrite")
    # 未指定 --datasets 时默认处理清单中的全部14个数据集。
    selected = set(args.datasets) if args.datasets else {spec[0] for spec in DATASETS}
    # package 同时保存全局协议、环境版本和每个数据集的原始数据/划分/预处理结果。
    package = {
        "protocol": {
            "version": PROTOCOL_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source": str(args.source.resolve()), "seeds": list(args.seeds),
            "outer_test_fraction": 0.30, "group_split_candidates": 256,
            "inner_folds": 5, "inner_repeats": 3,
            "index_space": "X_raw_row_positions",
            "numeric": ("train-partition median + MinMaxScaler(clip=False); "    
                "Gisette additionally drops zero-variance numeric columns "    
                "identified from the current training partition"),
            "categorical": "train-partition most_frequent + OneHotEncoder(handle_unknown=ignore, drop=None)",
            "drop_columns": ("all-missing columns in current training partition; "
                 "Gisette additionally drops zero-variance numeric columns"),
            "inner_cv_usage": "5-fold x 3-repeat OOF confidence for raw AdaBoost; each fold refits preprocessing",
            "dl_validation_usage": "optional prepare_dl_validation; no network training included",
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                         "joblib": joblib.__version__},
        },
        "datasets": {},
    }
    # 使用上下文管理器读取数据，确保外层 ZIP 文件句柄在结束时关闭。
    with RawArchiveSource(args.source) as source:
        package["protocol"]["source_sha256"] = source.source_sha256
        # 按 DATASETS 清单顺序逐个读取数据集并生成各随机种子的外层结果。
        for spec in DATASETS:
            key = spec[0]
            if key not in selected:
                continue
            dataset = load_dataset(source, spec)
            meta = dataset["metadata"]
            # 输出当前数据集的基础信息和数据质量诊断结果。
            print(json.dumps({"dataset": key, "samples": meta["n_samples"],
                              "raw_features": meta["raw_n_features"],
                              "positive": meta["positive_count"],"negative": meta["negative_count"],
                              "duplicate_groups": meta["duplicate_groups"],
                              "duplicate_extra_rows": meta["duplicate_extra_rows"],
                              "conflict_groups": meta["conflicting_binary_label_groups"],
                              "conflict_rows": meta["conflicting_binary_label_rows"],
                              "missing_columns": len(meta["missing_cells_by_column"]),
                              "constant_columns": len(meta["constant_columns"]),
                              },
                             ensure_ascii=False), flush=True)
            for seed in args.seeds:
                # 每个种子分别生成一套外层划分和对应的内层OOF索引计划。
                dataset["outer"][int(seed)] = prepare_outer(dataset, int(seed))
                out = dataset["outer"][int(seed)]
                # 记录当前种子实际删除的零方差数值特征数量。
                dropped_zero_var = len(
                    out["preprocessor"].get(
                        "dropped_zero_variance_numeric_columns", []
                    )
                )
                print(
                    f"  seed={seed}: "
                    f"train={out['X_train'].shape}, "
                    f"test={out['X_test'].shape}, "
                    f"inner={out['inner_plan']['effective_folds']}x"
                    f"{out['inner_plan']['repeats']}, "
                    f"dropped_zero_variance={dropped_zero_var}, "
                    f"group_overlap=0",
                    flush=True
                )
            package["datasets"][key] = dataset
    save_package(package, args.output, overwrite=args.overwrite)
    print(f"预处理完成：{args.output.resolve()}；本脚本没有训练任何分类模型。", flush=True)


if __name__ == "__main__":
    main()