from sklearn.ensemble import RandomForestClassifier
import numpy as np
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def optimize_depth(X_train, X_test, y_train, y_test):
    train_accuracy = []
    test_accuracy = []
    depths = range(1,21)
    for depth in depths:
        print(depth)
        model = RandomForestClassifier(max_depth=depth,n_jobs=-1, random_state=42,class_weight="balanced")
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
    plt.title('Random Forest Accuracy vs Max Depth')

    plt.xticks(depths)
    plt.legend()
    plt.grid()
    plt.savefig("results/forest_depth_graph.png", dpi=200, bbox_inches="tight")
    plt.close()

def optimize_estimator(X_train, X_test, y_train, y_test):
    train_accuracy = []
    test_accuracy = []
    estimates = range(100,501,50)
    for estimate in estimates:
        print(estimate)
        model = RandomForestClassifier(n_estimators=estimate,n_jobs=-1,random_state=42,class_weight="balanced")
        model.fit(X_train,y_train)
        # Training accuracy
        train_pred = model.predict(X_train)
        train_accuracy.append(accuracy_score(y_train, train_pred))

        # Testing accuracy
        test_pred = model.predict(X_test)
        test_accuracy.append(accuracy_score(y_test, test_pred))
    # Plot
    plt.figure(figsize=(10, 6))

    plt.plot(estimates, train_accuracy, marker='o', label='Training Accuracy')
    plt.plot(estimates, test_accuracy, marker='o', label='Testing Accuracy')

    plt.xlabel('Number of Trees')
    plt.ylabel('Accuracy')
    plt.title('Random Forest Accuracy vs Number of Trees')

    plt.xticks(estimates)
    plt.legend()
    plt.grid()
    plt.savefig("results/forest_estimate_graph.png", dpi=200, bbox_inches="tight")
    plt.close()
def optimize_leaf(X_train, X_test, y_train, y_test):
    train_accuracy = []
    test_accuracy = []
    leaves = range(1,21)
    for leaf in leaves:
        print(leaf)
        model = RandomForestClassifier(min_samples_leaf=leaf,n_jobs=-1,random_state=42,class_weight="balanced")
        model.fit(X_train,y_train)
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
    plt.title('Random Forest Accuracy vs Min Leaf')

    plt.xticks(leaves)
    plt.legend()
    plt.grid()
    plt.savefig("results/forest_leaf_graph.png", dpi=200, bbox_inches="tight")
    plt.close()
