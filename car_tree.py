import os                     # Standard library: for file path handling
import math                   # Standard library: for math functions like log2
import random                 # Standard library: for shuffling and reproducibility
import pandas as pd           # Pandas: for loading and manipulating CSV data
import numpy as np            # NumPy: for numerical arrays
import matplotlib.pyplot as plt  # Matplotlib: for plotting graphs

from collections import defaultdict  # For creating nested dicts with default values

# Base directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Full path to car.csv file
CSV_PATH = os.path.join(BASE_DIR, "car.csv")

# Loads car.csv file into a pandas DataFrame with correct column names
def load_car_csv(path="car.csv"):
    cols = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]

    try:
        # Try reading CSV with no header and assign our own column names
        df = pd.read_csv(path, header = None, names = cols)
    except:
        # If file already has headers, just read and rename
        df = pd.read_csv(path)
        df.columns = cols
    return df.astype(str)  # Ensure all values are treated as strings

# Splits data indices into train and test sets
def train_test_split(n, test_ratio=0.2, seed=42):
    random.seed(seed)                # Fix random seed for reproducibility
    idx = list(range(n))             # Create list of indices [0..n-1]
    random.shuffle(idx)              # Shuffle indices randomly
    cut = int(round(n * test_ratio)) # Compute cutoff for test size
    return idx[cut:], idx[:cut]      # Return train indices, test indices

class Tree:
    # Constructor: define splitting criterion and max depth
    def __init__(self, criterion="gini", max_depth=None):
        self.criterion = criterion  
        self.max_depth = max_depth
        self.root = None   # Will hold the root node once tree is built

    # Calculates Gini impurity for a list of class labels
    def gini(self, y):
        n = len(y)
        counts = {}
        for v in y:                        # Count frequency of each class
            counts[v] = counts.get(v, 0) + 1
        return 1.0 - sum((c / n) ** 2 for c in counts.values())
    
        # Calculates Shannon entropy for a list of class labels
    def entropy(self, y):
        n = len(y)
        counts = {}
        for v in y:                        # Count frequency of each class
            counts[v] = counts.get(v, 0) + 1
        ent = 0.0
        for c in counts.values():
            p = c / n
            ent -= p * math.log2(p)        # Entropy formula
        return ent
    
        # Chooses impurity function based on criterion
    def impurity(self, y):
        return self.gini(y) if self.criterion == "gini" else self.entropy(y)

    # Finds the feature split that gives max impurity reduction
    def best_split(self, X, y):
        base = self.impurity(y)                  # Current impurity
        best_feat, best_gain, best_parts = None, 0, None
        m = X.shape[1]                           # Number of features

        for j in range(m):                       # Loop over each feature column
            parts = {}
            for i, val in enumerate(X[:, j]):    # Group samples by feature value
                parts.setdefault(val, []).append(i)

            weighted = 0
            for idxs in parts.values():          # For each group, compute impurity
                subset = [y[i] for i in idxs]
                weighted += (len(idxs) / len(y)) * self.impurity(subset)

            gain = base - weighted               # Information gain
            if gain > best_gain:                 # Update best split if better
                best_feat, best_gain, best_parts = j, gain, parts
        return best_feat, best_parts             # Return best feature and partition
    
        # Recursively builds the decision tree
    def build(self, X, y, depth):
        counts = {}
        for v in y:                              # Count class occurrences
            counts[v] = counts.get(v, 0) + 1
        majority = max(counts, key=counts.get)   # Majority class

        # Stopping conditions: pure class, depth limit, or no gain
        if len(counts) == 1 or \
           (self.max_depth is not None and depth >= self.max_depth):
            return ("leaf", majority)

        feat, parts = self.best_split(X, y)      # Choose best feature to split
        if feat is None or len(parts) <= 1:      # No valid split
            return ("leaf", majority)

        children = {}
        for val, idxs in parts.items():          # Build subtrees for each branch
            subX = X[idxs, :]
            suby = [y[i] for i in idxs]
            children[val] = self.build(subX, suby, depth + 1)

        return ("node", feat, children, majority)  # Node: feature index, children, majority

    # Train the tree on dataset
    def fit(self, X, y):
        self.root = self.build(X, y, 0)

    # Predict one sample by traversing tree from root
    def predict_single(self, row):
        node = self.root
        while node[0] == "node":                  # While not leaf
            _, feat, children, majority = node
            val = row[feat]                       # Check sample's value for feature
            if val in children:                   # If branch exists
                node = children[val]              # Go down that branch
            else:
                return majority                   # Default to majority if unseen value
        return node[1]                            # Return class label

    # Predict a list of samples
    def predict(self, X):
        return [self.predict_single(X[i]) for i in range(len(X))]

# Accuracy = correct predictions / total predictions
def accuracy(y_true, y_pred):
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)

# Plots learning curve by training on increasing fractions of data
def learning_curve(tree_params, Xtr, ytr, Xte, yte):
    fracs = np.linspace(0.1, 1.0, 10)          # Fractions from 10% to 100%
    accs, sizes = [], []
    for f in fracs:
        n = max(1, int(f * len(Xtr)))          # Training set size for this step
        t = Tree(**tree_params)                # New tree with given params
        t.fit(Xtr[:n], ytr[:n])                # Train on subset
        pred = t.predict(Xte)                  # Predict test set
        accs.append(accuracy(yte, pred))       # Record accuracy
        sizes.append(n)
    plt.plot([s/len(Xtr)*100 for s in sizes], accs, marker="o")
    plt.xlabel("Training size (%)")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve")
    plt.grid(True)
    plt.show()

# Creates classification report with precision, recall, F1, etc.
def classification_report(y_true, y_pred):
    labels = sorted(set(y_true) | set(y_pred))   # All unique class labels
    cm = defaultdict(lambda: defaultdict(int))   # Confusion matrix as nested dict
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    rows = []
    supports = []
    for lab in labels:
        tp = cm[lab][lab]                        # True positives
        fp = sum(cm[x][lab] for x in labels) - tp # False positives
        fn = sum(cm[lab][x] for x in labels) - tp # False negatives
        support = sum(cm[lab][x] for x in labels) # Total actual instances
        supports.append(support)

        prec = tp / (tp + fp) if (tp + fp) else 0
        rec  = tp / (tp + fn) if (tp + fn) else 0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        rows.append((lab, prec, rec, f1, support))

    macro_prec = sum(r[1] for r in rows) / len(rows)   # Unweighted average
    macro_rec  = sum(r[2] for r in rows) / len(rows)
    macro_f1   = sum(r[3] for r in rows) / len(rows)

    total = sum(supports)
    weighted_prec = sum(r[1]*r[4] for r in rows) / total  # Weighted avg
    weighted_rec  = sum(r[2]*r[4] for r in rows) / total
    weighted_f1   = sum(r[3]*r[4] for r in rows) / total

    # Print results in table format
    print("\nPer-class metrics")
    print("{:<12} {:>9} {:>9} {:>9} {:>9}".format("Class","Precision","Recall","F1","Support"))
    for lab, p, r, f, s in rows:
        print("{:<12} {:>9.4f} {:>9.4f} {:>9.4f} {:>9}".format(lab,p,r,f,s))

    print("\nMacro Avg   P:{:.4f} R:{:.4f} F1:{:.4f}".format(macro_prec, macro_rec, macro_f1))
    print("Weighted Avg P:{:.4f} R:{:.4f} F1:{:.4f}".format(weighted_prec, weighted_rec, weighted_f1))

# Main driver function
def main():
    df = load_car_csv(CSV_PATH)                                      # Load dataset
    X = df[["buying", "maint", "doors", "persons", "lug_boot", "safety"]].values  # Feature matrix
    y = df["class"].tolist()                                         # Target labels

    tr_idx, te_idx = train_test_split(len(df))                       # Train/test split indices
    Xtr, ytr = X[tr_idx], [y[i] for i in tr_idx]                     # Training set
    Xte, yte = X[te_idx], [y[i] for i in te_idx]                     # Test set

    tree = Tree(criterion="gini", max_depth=None)                    # Create decision tree
    tree.fit(Xtr, ytr)                                               # Train tree
    pred = tree.predict(Xte)                                         # Predict test set

    print("Accuracy:", round(accuracy(yte, pred), 4))                # Print accuracy
    learning_curve({"criterion": "gini"}, Xtr, ytr, Xte, yte)        # Plot learning curve

    print(f"Training size: {len(Xtr)}  |  Test size: {len(Xte)}")    # Print dataset sizes
    print("Accuracy:", round(accuracy(yte, pred), 4))                # Print accuracy again
    classification_report(yte, pred)                                 # Print metrics

# Only run main() if script is executed directly
if __name__ == "__main__":
    main()
