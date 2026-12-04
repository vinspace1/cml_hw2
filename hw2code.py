import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    feature_vector = np.asarray(feature_vector)
    target_vector = np.asarray(target_vector)

    n = len(feature_vector)
    order = np.argsort(feature_vector, kind='mergesort')
    x_sorted = feature_vector[order]
    y_sorted = target_vector[order]

    distinct = np.where(x_sorted[:-1] != x_sorted[1:])[0]
    if len(distinct) == 0:
        return np.array([]), np.array([]), None, None

    thresholds = (x_sorted[distinct] + x_sorted[distinct + 1]) / 2.0

    y_one = (y_sorted == 1).astype(np.float64)
    cum_one = np.cumsum(y_one)
    total_one = cum_one[-1]

    n_l = (distinct + 1).astype(np.float64)
    n_r = n - n_l
    one_l = cum_one[distinct]
    one_r = total_one - one_l

    p1_l = one_l / n_l
    p1_r = one_r / n_r
    H_l = 2 * p1_l * (1 - p1_l)
    H_r = 2 * p1_r * (1 - p1_r)

    ginis = -(n_l / n) * H_l - (n_r / n) * H_r

    best_idx = int(np.argmax(ginis))
    return thresholds, ginis, thresholds[best_idx], ginis[best_idx]


class DecisionTree(BaseEstimator, ClassifierMixin):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if len(sub_y) == 0:
            node["type"] = "terminal"
            node["class"] = 0
            return

        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if self.max_depth is not None and depth >= self.max_depth:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        if self.min_samples_split is not None and len(sub_y) < self.min_samples_split:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None

        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {k: clicks.get(k, 0) / cnt for k, cnt in counts.items()}
                sorted_categories = [k for k, _ in sorted(ratio.items(), key=lambda kv: kv[1])]
                categories_map = {cat: i for i, cat in enumerate(sorted_categories)}
                feature_vector = np.array([categories_map[x] for x in sub_X[:, feature]])
            else:
                raise ValueError

            if np.unique(feature_vector).size < 2:
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y)
            if threshold is None or gini is None:
                continue

            candidate_split = feature_vector < threshold

            if self.min_samples_leaf is not None:
                if candidate_split.sum() < self.min_samples_leaf or \
                   (~candidate_split).sum() < self.min_samples_leaf:
                    continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = candidate_split

                if feature_type == "real":
                    threshold_best = threshold
                else:
                    threshold_best = [k for k, v in categories_map.items() if v < threshold]

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = threshold_best

        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self.feature_types[feature] == "real":
            if x[feature] < node["threshold"]:
                return self._predict_node(x, node["left_child"])
            return self._predict_node(x, node["right_child"])
        else:
            if x[feature] in node["categories_split"]:
                return self._predict_node(x, node["left_child"])
            return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        if any(t not in ('real', 'categorical') for t in self.feature_types):
            raise ValueError("Unknown feature type")
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        return np.array([self._predict_node(x, self._tree) for x in X])