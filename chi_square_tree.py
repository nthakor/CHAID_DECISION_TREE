import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist


class Node:
    """Binary tree node storing split information and statistics."""

    __slots__ = [
        "feature_idx", "feature_name", "threshold", "categories_left",
        "is_numerical", "left", "right", "is_leaf", "predicted_class",
        "depth", "n_samples", "n_bads", "bad_rate",
        "pct_of_total_samples", "pct_of_total_bads",
    ]

    def __init__(self):
        self.feature_idx = None
        self.feature_name = None
        self.threshold = None
        self.categories_left = None
        self.is_numerical = True
        self.left = None
        self.right = None
        self.is_leaf = False
        self.predicted_class = None
        self.depth = 0
        self.n_samples = 0
        self.n_bads = 0
        self.bad_rate = 0.0
        self.pct_of_total_samples = 0.0
        self.pct_of_total_bads = 0.0

    @property
    def feature(self):
        return self.feature_name


class ChiSquareDecisionTree:
    """Binary decision tree classifier using chi-square statistic for splitting.

    Optimized for high-dimensional data (thousands of features) using
    vectorized numpy operations and an inline chi-square formula.

    Parameters
    ----------
    max_depth : int
        Maximum depth of the tree. Controls tree complexity.
    min_samples_split : int
        Minimum samples required to attempt a split at a node.
    min_samples_leaf : int
        Minimum samples required in each child after a split.
    alpha : float
        Significance level for chi-square test. A split is only made
        if its p-value is below alpha.
    categorical_features : list of str or None
        Column names to treat as categorical. All others are numerical.
    """

    def __init__(self, max_depth=5, min_samples_split=20,
                 min_samples_leaf=10, alpha=0.05,
                 categorical_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.alpha = alpha
        self._categorical_features_list = list(categorical_features or [])
        self.root = None
        self.feature_names = None
        self._cat_col_indices = None
        self._num_col_indices = None
        # Chi-square critical value for df=1 at the given alpha
        self._chi2_critical = chi2_dist.ppf(1 - alpha, df=1)

    def fit(self, X, y):
        """Fit the decision tree on training data.

        Parameters
        ----------
        X : pd.DataFrame
        y : pd.Series with binary values (0/1)
        """
        self.feature_names = list(X.columns)
        cat_set = set(self._categorical_features_list)
        self._cat_col_indices = [i for i, c in enumerate(self.feature_names) if c in cat_set]
        self._num_col_indices = [i for i, c in enumerate(self.feature_names) if c not in cat_set]

        # Convert to numpy for speed. Numerical columns as float64,
        # categorical columns stored separately as object arrays.
        X_num = X.iloc[:, self._num_col_indices].values.astype(np.float64) if self._num_col_indices else np.empty((len(X), 0))
        X_cat = X.iloc[:, self._cat_col_indices].values if self._cat_col_indices else np.empty((len(X), 0), dtype=object)
        y_arr = y.values.astype(np.int8)

        total_samples = len(y_arr)
        total_bads = int(y_arr.sum())

        self.root = self._build_tree(
            X_num, X_cat, y_arr,
            depth=0,
            total_samples=total_samples,
            total_bads=total_bads,
        )
        return self

    def predict(self, X):
        X_vals = X[self.feature_names].values
        num_idx = self._num_col_indices
        cat_idx = self._cat_col_indices
        results = np.empty(len(X_vals), dtype=np.int8)
        for i in range(len(X_vals)):
            results[i] = self._predict_single(self.root, X_vals[i], num_idx, cat_idx)
        return results

    def predict_proba(self, X):
        """Return probability of class 1 (bad) for each row."""
        X_vals = X[self.feature_names].values
        num_idx = self._num_col_indices
        cat_idx = self._cat_col_indices
        results = np.empty(len(X_vals), dtype=np.float64)
        for i in range(len(X_vals)):
            results[i] = self._predict_proba_single(self.root, X_vals[i], num_idx, cat_idx)
        return results

    # -------------------------------------------------------- vectorized chi2
    @staticmethod
    def _chi2_from_counts(left_goods, left_bads, right_goods, right_bads):
        """Inline chi-square for a 2x2 table. Returns the statistic (scalar or array).

        Formula: chi2 = n * (a*d - b*c)^2 / (r0 * r1 * c0 * c1)
        where a=left_goods, b=right_goods, c=left_bads, d=right_bads.
        """
        n = left_goods + left_bads + right_goods + right_bads
        r0 = left_goods + right_goods   # row 0 (goods)
        r1 = left_bads + right_bads     # row 1 (bads)
        c0 = left_goods + left_bads     # col 0 (left)
        c1 = right_goods + right_bads   # col 1 (right)
        denom = r0 * r1 * c0 * c1
        numer = n * (left_goods * right_bads - right_goods * left_bads) ** 2
        # Handle zero denominators
        if np.isscalar(denom):
            return numer / denom if denom > 0 else 0.0
        result = np.zeros_like(numer, dtype=np.float64)
        valid = denom > 0
        result[valid] = numer[valid] / denom[valid]
        return result

    # ----------------------------------------- vectorized numerical split
    def _find_best_numerical_split_vec(self, x_col, y_arr):
        """Find the best threshold for a single numerical feature column.

        Fully vectorized — no Python loop over thresholds.
        Returns (threshold, chi2_stat) or (None, 0.0) if no valid split.
        """
        n = len(y_arr)
        sorted_idx = np.argsort(x_col, kind="quicksort")
        sx = x_col[sorted_idx]
        sy = y_arr[sorted_idx]

        # Cumulative counts from the left
        cum_bads = np.cumsum(sy)     # shape (n,)
        cum_n = np.arange(1, n + 1)
        cum_goods = cum_n - cum_bads

        total_bads = cum_bads[-1]
        total_goods = cum_goods[-1]

        # We only consider splits between positions [min_leaf-1 .. n-min_leaf-1]
        # (0-indexed), and only at boundaries where sx[i] != sx[i+1].
        lo = self.min_samples_leaf - 1  # inclusive
        hi = n - self.min_samples_leaf  # exclusive (last valid i)
        if lo >= hi:
            return None, 0.0

        # Boundary mask: sx[i] != sx[i+1], within the valid range
        candidates = np.arange(lo, hi)
        boundary = sx[candidates] != sx[candidates + 1]
        candidates = candidates[boundary]

        if len(candidates) == 0:
            return None, 0.0

        left_b = cum_bads[candidates].astype(np.float64)
        left_g = cum_goods[candidates].astype(np.float64)
        right_b = float(total_bads) - left_b
        right_g = float(total_goods) - left_g

        chi2_vals = self._chi2_from_counts(left_g, left_b, right_g, right_b)

        best_local = np.argmax(chi2_vals)
        best_chi2 = chi2_vals[best_local]
        if best_chi2 <= 0:
            return None, 0.0

        best_i = candidates[best_local]
        threshold = (sx[best_i] + sx[best_i + 1]) / 2.0
        return threshold, float(best_chi2)

    # ----------------------------------------- categorical split
    def _find_best_categorical_split(self, x_col, y_arr):
        """Find the best one-vs-rest split for a categorical column (object array).

        Returns (categories_left_set, chi2_stat) or (None, 0.0).
        """
        categories = np.unique(x_col)
        n = len(y_arr)
        total_bads = int(y_arr.sum())
        total_goods = n - total_bads

        best_chi2 = 0.0
        best_cat = None

        for cat in categories:
            mask = x_col == cat
            left_n = mask.sum()
            right_n = n - left_n
            if left_n < self.min_samples_leaf or right_n < self.min_samples_leaf:
                continue

            left_bads = int(y_arr[mask].sum())
            left_goods = left_n - left_bads
            right_bads = total_bads - left_bads
            right_goods = total_goods - left_goods

            chi2 = self._chi2_from_counts(
                float(left_goods), float(left_bads),
                float(right_goods), float(right_bads),
            )
            if chi2 > best_chi2:
                best_chi2 = chi2
                best_cat = cat

        if best_cat is None:
            return None, 0.0
        return {best_cat}, float(best_chi2)

    # ---------------------------------------------------------- build tree
    def _build_tree(self, X_num, X_cat, y_arr, depth, total_samples, total_bads):
        node = Node()
        node.depth = depth
        n = len(y_arr)
        n_bads = int(y_arr.sum())
        node.n_samples = n
        node.n_bads = n_bads
        node.bad_rate = n_bads / n * 100 if n > 0 else 0.0
        node.pct_of_total_samples = n / total_samples * 100
        node.pct_of_total_bads = n_bads / total_bads * 100 if total_bads > 0 else 0.0

        # Stopping conditions
        if (depth >= self.max_depth
                or n < self.min_samples_split
                or n_bads == 0
                or n_bads == n):
            node.is_leaf = True
            node.predicted_class = 1 if n_bads > (n - n_bads) else 0
            return node

        best_chi2 = 0.0
        best_split = None  # dict with split info

        # Evaluate all numerical features (vectorized per feature)
        for j, col_idx in enumerate(self._num_col_indices):
            thr, chi2 = self._find_best_numerical_split_vec(X_num[:, j], y_arr)
            if chi2 > best_chi2:
                best_chi2 = chi2
                best_split = {
                    "type": "num",
                    "col_idx": col_idx,
                    "num_j": j,
                    "threshold": thr,
                }

        # Evaluate all categorical features
        for j, col_idx in enumerate(self._cat_col_indices):
            cats, chi2 = self._find_best_categorical_split(X_cat[:, j], y_arr)
            if chi2 > best_chi2:
                best_chi2 = chi2
                best_split = {
                    "type": "cat",
                    "col_idx": col_idx,
                    "cat_j": j,
                    "categories_left": cats,
                }

        # Chi-square stopping rule: compare statistic to critical value
        if best_split is None or best_chi2 < self._chi2_critical:
            node.is_leaf = True
            node.predicted_class = 1 if n_bads > (n - n_bads) else 0
            return node

        # Perform the split
        if best_split["type"] == "num":
            j = best_split["num_j"]
            thr = best_split["threshold"]
            left_mask = X_num[:, j] <= thr
            node.feature_idx = best_split["col_idx"]
            node.feature_name = self.feature_names[best_split["col_idx"]]
            node.is_numerical = True
            node.threshold = thr
        else:
            j = best_split["cat_j"]
            cats_left = best_split["categories_left"]
            left_mask = np.isin(X_cat[:, j], list(cats_left))
            node.feature_idx = best_split["col_idx"]
            node.feature_name = self.feature_names[best_split["col_idx"]]
            node.is_numerical = False
            node.categories_left = cats_left

        right_mask = ~left_mask

        node.left = self._build_tree(
            X_num[left_mask], X_cat[left_mask], y_arr[left_mask],
            depth + 1, total_samples, total_bads,
        )
        node.right = self._build_tree(
            X_num[right_mask], X_cat[right_mask], y_arr[right_mask],
            depth + 1, total_samples, total_bads,
        )
        return node

    # ---------------------------------------------------- predict helpers
    def _predict_single(self, node, row, num_idx, cat_idx):
        if node.is_leaf:
            return node.predicted_class
        if node.is_numerical:
            val = float(row[node.feature_idx])
            if val <= node.threshold:
                return self._predict_single(node.left, row, num_idx, cat_idx)
            else:
                return self._predict_single(node.right, row, num_idx, cat_idx)
        else:
            val = row[node.feature_idx]
            if val in node.categories_left:
                return self._predict_single(node.left, row, num_idx, cat_idx)
            else:
                return self._predict_single(node.right, row, num_idx, cat_idx)

    def _predict_proba_single(self, node, row, num_idx, cat_idx):
        if node.is_leaf:
            return node.n_bads / node.n_samples if node.n_samples > 0 else 0.0
        if node.is_numerical:
            val = float(row[node.feature_idx])
            if val <= node.threshold:
                return self._predict_proba_single(node.left, row, num_idx, cat_idx)
            else:
                return self._predict_proba_single(node.right, row, num_idx, cat_idx)
        else:
            val = row[node.feature_idx]
            if val in node.categories_left:
                return self._predict_proba_single(node.left, row, num_idx, cat_idx)
            else:
                return self._predict_proba_single(node.right, row, num_idx, cat_idx)
