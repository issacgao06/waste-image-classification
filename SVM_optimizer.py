from sklearn.svm import SVC
import numpy as np
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time

C_values = [0.1,1,10,100]

def optimize(X_train, X_test, y_train, y_test):
    training_list = []
    validation_list = []

    for c in C_values:
        svc = SVC(C=c,class_weight="balanced")
        svc.fit(X_train, y_train)

        train_accuracy = accuracy_score(
            y_train, svc.predict(X_train)
        )

        val_accuracy = accuracy_score(
            y_test, svc.predict(X_test)
        )

        training_list.append(train_accuracy)
        validation_list.append(val_accuracy)

        print(f"C: {c}")
        print(f"Training Accuracy: {train_accuracy:.3f}")
        print(f"Testing Accuracy: {val_accuracy:.3f}")

    # Plot accuracy
    plt.figure(figsize=(9, 6))

    plt.plot(C_values, training_list, marker='o',
             label="Training Accuracy")

    plt.plot(C_values, validation_list, marker='o',
             label="Testing Accuracy")

    plt.xscale("log")
    plt.xlabel("C Value (log scale)")
    plt.ylabel("Accuracy")
    plt.title("SVM Accuracy vs C")
    plt.legend()
    plt.grid()
    plt.savefig("results/SVM_accuracy.png",
                dpi=200, bbox_inches="tight")
    plt.close()