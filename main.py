import numpy as np
import pandas as pd
from chi_square_tree import ChiSquareDecisionTree
from visualize import plot_tree, print_tree
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving figures
import matplotlib.pyplot as plt


def create_dummy_dataset(n_samples=2000, random_state=42):
    """Create a synthetic binary classification dataset with mixed feature types.

    Simulates a credit-risk scenario where the target 'is_bad' indicates
    whether a borrower defaulted.
    """
    rng = np.random.RandomState(random_state)

    income = rng.normal(50000, 15000, n_samples).clip(10000, 120000)
    age = rng.uniform(18, 70, n_samples)
    credit_score = rng.normal(650, 80, n_samples).clip(300, 850)
    loan_amount = rng.lognormal(mean=10.3, sigma=0.5, size=n_samples).clip(5000, 200000)

    emp_choices = ["salaried", "self_employed", "unemployed", "retired"]
    emp_probs = [0.50, 0.25, 0.15, 0.10]
    employment_type = rng.choice(emp_choices, size=n_samples, p=emp_probs)

    region_choices = ["north", "south", "east", "west"]
    region = rng.choice(region_choices, size=n_samples)

    # Generate target via logistic model
    log_odds = (
        -1.5
        - 0.00003 * (income - 50000)
        + 0.6 * (employment_type == "unemployed").astype(float)
        + 0.25 * (employment_type == "self_employed").astype(float)
        - 0.008 * (credit_score - 600)
        + 0.4 * ((age < 25) | (age > 65)).astype(float)
        + 0.000008 * (loan_amount - 30000)
        + 0.2 * (region == "south").astype(float)
    )
    prob_bad = 1.0 / (1.0 + np.exp(-log_odds))
    is_bad = rng.binomial(1, prob_bad)

    X = pd.DataFrame({
        "income": income,
        "age": age,
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "employment_type": employment_type,
        "region": region,
    })
    y = pd.Series(is_bad, name="is_bad")
    return X, y


def train_test_split_simple(X, y, test_size=0.3, random_state=42):
    """Simple train/test split without sklearn."""
    rng = np.random.RandomState(random_state)
    indices = rng.permutation(len(X))
    split_idx = int(len(X) * (1 - test_size))
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]
    return (X.iloc[train_idx], X.iloc[test_idx],
            y.iloc[train_idx], y.iloc[test_idx])


def main():
    print("=" * 60)
    print("Chi-Square Decision Tree — Demo")
    print("=" * 60)

    # 1. Create dataset
    X, y = create_dummy_dataset(n_samples=2000, random_state=42)
    print(f"\nDataset: {len(X)} samples, {y.sum()} bads "
          f"({y.mean()*100:.1f}% bad rate)")
    print(f"Features: {list(X.columns)}")
    print(f"Numerical: income, age, credit_score, loan_amount")
    print(f"Categorical: employment_type, region")

    # 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split_simple(
        X, y, test_size=0.3, random_state=42
    )
    print(f"\nTrain: {len(X_train)} samples | Test: {len(X_test)} samples")

    # 3. Fit tree — user can change max_depth here
    max_depth = 4
    print(f"\nFitting tree with max_depth={max_depth}...")

    tree = ChiSquareDecisionTree(
        max_depth=max_depth,
        min_samples_split=30,
        min_samples_leaf=15,
        alpha=0.05,
        categorical_features=["employment_type", "region"],
    )
    tree.fit(X_train, y_train)

    # 4. Print tree structure
    print("\n" + "-" * 60)
    print("Tree Structure:")
    print("-" * 60)
    print_tree(tree)

    # 5. Evaluate
    y_pred = tree.predict(X_test)
    y_proba = tree.predict_proba(X_test)

    accuracy = (y_pred == y_test.values).mean()
    tp = int(((y_pred == 1) & (y_test.values == 1)).sum())
    fp = int(((y_pred == 1) & (y_test.values == 0)).sum())
    fn = int(((y_pred == 0) & (y_test.values == 1)).sum())
    tn = int(((y_pred == 0) & (y_test.values == 0)).sum())

    print("\n" + "-" * 60)
    print("Evaluation on Test Set:")
    print("-" * 60)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Confusion Matrix:")
    print(f"               Predicted 0  Predicted 1")
    print(f"  Actual 0        {tn:>5}        {fp:>5}")
    print(f"  Actual 1        {fn:>5}        {tp:>5}")
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")

    # 6. Visualize
    save_path = "tree_visualization.png"
    fig = plot_tree(tree, fontsize=7, save_path=save_path)
    print(f"\nTree visualization saved to: {save_path}")
    plt.close(fig)

    # 7. Demonstrate depth control
    print("\n" + "=" * 60)
    print("Depth Control Demo:")
    print("=" * 60)
    for depth in [2, 3, 5]:
        t = ChiSquareDecisionTree(
            max_depth=depth,
            min_samples_split=30,
            min_samples_leaf=15,
            alpha=0.05,
            categorical_features=["employment_type", "region"],
        )
        t.fit(X_train, y_train)
        acc = (t.predict(X_test) == y_test.values).mean()
        leaves = _count_leaves(t.root)
        print(f"  max_depth={depth}: accuracy={acc:.4f}, leaves={leaves}")


def _count_leaves(node):
    if node.is_leaf:
        return 1
    return _count_leaves(node.left) + _count_leaves(node.right)


if __name__ == "__main__":
    main()
