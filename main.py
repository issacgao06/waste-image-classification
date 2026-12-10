import os
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # save figures to files (no pop-up windows)
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import decision_tree_optimizer
import SVM_optimizer
import random_forest_optimizer
DATASET_PATH = "dataset"
IMAGE_SIZE = (128, 128)
N_COMPONENTS = 800
os.makedirs("results", exist_ok=True)

# load images
X, y = [], []
class_names = sorted(f for f in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, f)))
for label, class_name in enumerate(class_names):
    folder = os.path.join(DATASET_PATH, class_name)
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)
        try:
            img = Image.open(path).convert("RGB").resize(IMAGE_SIZE)
            X.append(np.array(img))
            y.append(label)
        except Exception:
            print("Skipping:", path)

X = np.array(X)
y = np.array(y)
X = X.reshape(len(X), -1).astype("float32") / 255.0     # one row of pixel values per image
print("\n== Data ==")
for i, c in enumerate(class_names):
    print(f"{c:22s}{(y == i).sum():6d}")
print(f"Total images: {len(y)}, pixel features per image: {X.shape[1]}")

#split training and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training images: {len(y_train)}, test images: {len(y_test)}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

n_comp = min(N_COMPONENTS, X_train.shape[0] - 1, X_train.shape[1])
pca = PCA(n_components=n_comp)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

cum_var = np.cumsum(pca.explained_variance_ratio_)
print("\n== PCA ==")
print("Original features:", X_train.shape[1])
print("PCA features:", X_train_pca.shape[1])
print(f"Variance retained: {cum_var[-1]:.4f}")
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cum_var) + 1), cum_var)
plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance")
plt.title("Cumulative explained variance of PCA components")
plt.grid()
plt.savefig("results/pca_cumulative_variance.png", dpi=200, bbox_inches="tight")
plt.close()

#classifiers
'''
--decision tree optimization graphs
decision_tree_optimizer.optimize_depth(X_train_pca,X_test_pca,y_train,y_test)
decision_tree_optimizer.optimize_split(X_train_pca,X_test_pca,y_train,y_test)
decision_tree_optimizer.optimize_leaf(X_train_pca,X_test_pca,y_train,y_test)
--SVM optimization graphs
SVM_optimizer.optimize(X_train_pca,X_test_pca,y_train,y_test)
--Random Forest optimization graphs
random_forest_optimizer.optimize_depth(X_train_pca,X_test_pca,y_train,y_test)
random_forest_optimizer.optimize_estimator(X_train_pca,X_test_pca,y_train,y_test)
random_forest_optimizer.optimize_leaf(X_train_pca,X_test_pca,y_train,y_test)
'''


models = {
    "Decision tree": DecisionTreeClassifier(criterion="gini",max_depth=10,random_state=42,class_weight="balanced"),
    "SVM": SVC(C=10,class_weight="balanced"),
    "Random forest": RandomForestClassifier(500,max_depth=10,n_jobs=-1,random_state=42,class_weight="balanced"),
}



fitted, scores = {}, {}
print("\n== Classifier comparison (same PCA features, same split) ==")
print(f"{'model':26s}{'train acc':>10s}{'test acc':>10s}{'macro-F1':>10s}")
for name, clf in models.items():
    clf.fit(X_train_pca, y_train)
    tr = accuracy_score(y_train, clf.predict(X_train_pca))
    pred = clf.predict(X_test_pca)
    te = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="macro")
    fitted[name], scores[name] = pred, (tr, te, f1)
    print(f"{name:26s}{tr:10.4f}{te:10.4f}{f1:10.4f}")

# ---------------- 4. details: decision tree and best model ----------------
tree_name = "Decision tree"
print(f"\n== {tree_name}: per-class results on the test set ==")
print(classification_report(y_test, fitted[tree_name], target_names=class_names))
svm_name = "SVM"
print(f"\n== {svm_name}: per-class results on the test set ==")
print(classification_report(y_test, fitted[svm_name], target_names=class_names))
forest_name = "Random forest"
print(f"\n== {forest_name}: per-class results on the test set ==")
print(classification_report(y_test, fitted[forest_name], target_names=class_names))

best = max(scores, key=lambda k: scores[k][1])
print(f"== Best model by test accuracy: {best} ==")
print(classification_report(y_test, fitted[best], target_names=class_names))
cm = confusion_matrix(y_test, fitted[best])
print("Confusion matrix (rows = actual, columns = predicted):")
print("order:", ", ".join(class_names))
print(cm)
np.savetxt("results/confusion_matrix_best.csv", cm, fmt="%d", delimiter=",", header=",".join(class_names))

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
ax.set_yticks(range(len(class_names)), class_names)
for i in range(len(class_names)):
    for j in range(len(class_names)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class"); ax.set_title(f"Confusion matrix: {best}")
fig.colorbar(im)
fig.savefig("results/confusion_matrix_best.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print("\nSaved figures and confusion matrix to results/")
