import math
from collections import Counter
def entropy(labels):
    counts = Counter(labels); n = len(labels)
    return -sum(c/n * math.log2(c/n) for c in counts.values() if c > 0)
def info_gain(data, labels, feature):
    parent_e = entropy(labels); n = len(labels)
    values = set(row[feature] for row in data)
    child_e = 0
    for v in values:
        subset = [labels[i] for i in range(n) if data[i][feature] == v]
        child_e += len(subset)/n * entropy(subset)
    return parent_e - child_e
class DTNode:
    def __init__(s): s.feature=None; s.value=None; s.children={}; s.label=None
class DecisionTree:
    def fit(s, data, labels, features=None):
        if features is None: features = list(range(len(data[0])))
        s.root = s._build(data, labels, features)
    def _build(s, data, labels, features):
        node = DTNode()
        if len(set(labels)) == 1: node.label = labels[0]; return node
        if not features: node.label = Counter(labels).most_common(1)[0][0]; return node
        gains = [(info_gain(data, labels, f), f) for f in features]
        _, best = max(gains)
        node.feature = best; remaining = [f for f in features if f != best]
        values = set(row[best] for row in data)
        for v in values:
            subset_data = [data[i] for i in range(len(data)) if data[i][best] == v]
            subset_labels = [labels[i] for i in range(len(data)) if data[i][best] == v]
            node.children[v] = s._build(subset_data, subset_labels, remaining)
        return node
    def predict(s, row):
        node = s.root
        while node.label is None:
            val = row[node.feature]
            if val in node.children: node = node.children[val]
            else: return None
        return node.label
def demo():
    # Weather dataset
    data = [["sunny","hot"],["sunny","mild"],["overcast","hot"],["rain","mild"],
            ["rain","cool"],["overcast","cool"],["sunny","cool"],["rain","hot"]]
    labels = ["no","no","yes","yes","yes","yes","no","no"]
    dt = DecisionTree(); dt.fit(data, labels)
    tests = [["sunny","hot"],["overcast","mild"],["rain","cool"]]
    for t in tests: print(f"  {t} -> {dt.predict(t)}")
if __name__ == "__main__": demo()
