import matplotlib.pyplot as plt
import matplotlib
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
matplotlib.use("Agg")

def optimize_depth(X_train,X_test,y_train,y_test):
    train_accuracy = []
    test_accuracy = []
    depths = range(1, 21)

    for depth in depths:
        print(depth)
        model = DecisionTreeClassifier(criterion="gini",max_depth=depth,random_state=42,class_weight="balanced")
        model.fit(X_train, y_train)

        # Training accuracy
        train_pred = model.predict(X_train)
        train_accuracy.append(accuracy_score(y_train, train_pred))

        # Testing accuracy
        test_pred = model.predict(X_test)
        test_accuracy.append(accuracy_score(y_test, test_pred))

    # Plot
    plt.figure(figsize=(10, 6))

    plt.plot(depths, train_accuracy, marker='o', label='Training Accuracy')
    plt.plot(depths, test_accuracy, marker='o', label='Testing Accuracy')

    plt.xlabel('Maximum Tree Depth')
    plt.ylabel('Accuracy')
    plt.title('Decision Tree Accuracy vs Max Depth')

    plt.xticks(depths)
    plt.legend()
    plt.grid()
    plt.savefig("results/decision_depth_graph.png", dpi=200, bbox_inches="tight")
    plt.close()
def optimize_split(X_train,X_test,y_train,y_test):
    train_accuracy = []
    test_accuracy = []
    splits = range(2, 51,2)

    for split in splits:
        print(split)
        model = DecisionTreeClassifier(criterion="gini",min_samples_split=split, random_state=42,class_weight="balanced")
        model.fit(X_train, y_train)

        # Training accuracy
        train_pred = model.predict(X_train)
        train_accuracy.append(accuracy_score(y_train, train_pred))

        # Testing accuracy
        test_pred = model.predict(X_test)
        test_accuracy.append(accuracy_score(y_test, test_pred))

    # Plot
    plt.figure(figsize=(10, 6))

    plt.plot(splits, train_accuracy, marker='o', label='Training Accuracy')
    plt.plot(splits, test_accuracy, marker='o', label='Testing Accuracy')

    plt.xlabel('Minimum Sample Split')
    plt.ylabel('Accuracy')
    plt.title('Decision Tree Accuracy vs Min Split')

    plt.xticks(splits)
    plt.legend()
    plt.grid()
    plt.savefig("results/decision_split_graph.png", dpi=200, bbox_inches="tight")
    plt.close()
def optimize_leaf(X_train,X_test,y_train,y_test):
    train_accuracy = []
    test_accuracy = []
    leaves = range(1, 21)

    for leaf in leaves:
        print(leaf)
        model = DecisionTreeClassifier(criterion="gini",min_samples_leaf=leaf, random_state=42,class_weight="balanced")
        model.fit(X_train, y_train)

        # Training accuracy
        train_pred = model.predict(X_train)
        train_accuracy.append(accuracy_score(y_train, train_pred))

        # Testing accuracy
        test_pred = model.predict(X_test)
        test_accuracy.append(accuracy_score(y_test, test_pred))

    # Plot
    plt.figure(figsize=(10, 6))

    plt.plot(leaves, train_accuracy, marker='o', label='Training Accuracy')
    plt.plot(leaves, test_accuracy, marker='o', label='Testing Accuracy')

    plt.xlabel('Minimum Sample Leaf')
    plt.ylabel('Accuracy')
    plt.title('Decision Tree Accuracy vs Min Leaf')

    plt.xticks(leaves)
    plt.legend()
    plt.grid()
    plt.savefig("results/decision_leaf_graph.png", dpi=200, bbox_inches="tight")
    plt.close()
