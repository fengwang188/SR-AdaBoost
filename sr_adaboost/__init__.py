"""SR-AdaBoost: Sample-Routed AdaBoost Based on Class-Contrast Fuzzy Granulation."""
from __future__ import annotations

import sys
from pathlib import Path

# Support both package-style (`from sr_adaboost import ...`) and flat intra-module imports.
_PKG_DIR = str(Path(__file__).resolve().parent)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from fg_adaboost_core import (  # noqa: E402
    ClassContrastFGAdaBoostClassifier,
    LiHangAdaBoostClassifier,
    create_adaboost_classifier,
)
from fuzzy_granulation_features import (  # noqa: E402
    ClassContrastFuzzyGranularTransformer,
    TrainColumnDropper,
    build_preprocessor,
    preprocess_train_test,
)
from self_relation_only import (  # noqa: E402
    SelfRelationExcludedFGAdaBoostClassifier,
    SelfRelationExcludedTransformer,
)
from sample_routed_adaboost import (  # noqa: E402
    FIXED_ADABOOST_PARAMS,
    FIXED_FG_PARAMS,
    HARD_SAMPLE_QUANTILE,
    OOF_FOLDS,
    OOF_REPEATS,
    SampleRoutedAdaBoost,
    make_fg_adaboost,
    make_raw_adaboost,
    normalized_absolute_margin,
)

__all__ = [
    "LiHangAdaBoostClassifier",
    "ClassContrastFGAdaBoostClassifier",
    "ClassContrastFuzzyGranularTransformer",
    "SelfRelationExcludedTransformer",
    "SelfRelationExcludedFGAdaBoostClassifier",
    "SampleRoutedAdaBoost",
    "TrainColumnDropper",
    "build_preprocessor",
    "preprocess_train_test",
    "create_adaboost_classifier",
    "make_raw_adaboost",
    "make_fg_adaboost",
    "normalized_absolute_margin",
    "FIXED_ADABOOST_PARAMS",
    "FIXED_FG_PARAMS",
    "HARD_SAMPLE_QUANTILE",
    "OOF_FOLDS",
    "OOF_REPEATS",
]
