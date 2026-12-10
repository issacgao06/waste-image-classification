from sklearn.decomposition import PCA
import os
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
DATASET_PATH = "dataset"
IMAGE_SIZE = (128, 128)

os.makedirs("results_pca", exist_ok=True)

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

N_COMPONENTS = [25,60,130,200,270,440,620,800]
tree_train = []
tree_test = []
tree_f1 = []
svm_train = []
svm_test = []
svm_f1 = []
forest_train = []
forest_test = []
forest_f1 = []
pca = PCA(n_components=800,random_state=42)
X_train_all = pca.fit_transform(X_train_scaled)
X_test_all = pca.transform(X_test_scaled)
for n in N_COMPONENTS:

    X_train_pca = X_train_all[:, :n]
    X_test_pca = X_test_all[:, :n]

    cum_var = np.cumsum(pca.explained_variance_ratio_)
    print("\n== PCA ==")
    print("Original features:", X_train.shape[1])
    print("PCA features:", X_train_pca.shape[1])
    print(f"Variance retained: {cum_var[-1]:.4f}")
    models = {
        "Decision tree": DecisionTreeClassifier(criterion="gini",random_state=42,class_weight="balanced"),
        "SVM": SVC(class_weight="balanced"),
        "Random forest": RandomForestClassifier(random_state=42, class_weight="balanced"),
    }
    print("\n== Classifier comparison (same PCA features, same split) ==")
    print(f"{'model':26s}{'train acc':>10s}{'test acc':>10s}{'macro-F1':>10s}")
    for name, clf in models.items():
        clf.fit(X_train_pca, y_train)
        tr = accuracy_score(y_train, clf.predict(X_train_pca))
        pred = clf.predict(X_test_pca)
        te = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average="macro")
        print(f"{name:26s}{tr:10.4f}{te:10.4f}{f1:10.4f}")
        if name=="Decision tree":
            tree_train.append(tr)
            tree_test.append(te)
            tree_f1.append(f1)
        if name=="SVM":
            svm_train.append(tr)
            svm_test.append(te)
            svm_f1.append(f1)
        if name=="Random forest":
            forest_train.append(tr)
            forest_test.append(te)
            forest_f1.append(f1)
# Plot
plt.figure(figsize=(10, 6))

plt.plot(N_COMPONENTS, tree_train, marker='o', label='Training Accuracy')
plt.plot(N_COMPONENTS, tree_test, marker='o', label='Testing Accuracy')
plt.plot(N_COMPONENTS, tree_f1, marker='o', label='Macro-F1 Accuracy')

plt.xlabel('PCA components')
plt.ylabel('Accuracy')
plt.title('Decision Tree Accuracy vs PCA components')

plt.xticks(N_COMPONENTS)
plt.legend()
plt.grid()
plt.savefig("results_pca/decision_pca_graph.png", dpi=200, bbox_inches="tight")
plt.close()

plt.figure(figsize=(10, 6))

plt.plot(N_COMPONENTS, svm_train, marker='o', label='Training Accuracy')
plt.plot(N_COMPONENTS, svm_test, marker='o', label='Testing Accuracy')
plt.plot(N_COMPONENTS, svm_f1, marker='o', label='Macro-F1 Accuracy')

plt.xlabel('PCA components')
plt.ylabel('Accuracy')
plt.title('SVM Accuracy vs PCA components')

plt.xticks(N_COMPONENTS)
plt.legend()
plt.grid()
plt.savefig("results_pca/svm_pca_graph.png", dpi=200, bbox_inches="tight")
plt.close()

plt.figure(figsize=(10, 6))

plt.plot(N_COMPONENTS, forest_train, marker='o', label='Training Accuracy')
plt.plot(N_COMPONENTS, forest_test, marker='o', label='Testing Accuracy')
plt.plot(N_COMPONENTS, forest_f1, marker='o', label='Macro-F1 Accuracy')

plt.xlabel('PCA components')
plt.ylabel('Accuracy')
plt.title('Random Forest Accuracy vs PCA components')

plt.xticks(N_COMPONENTS)
plt.legend()
plt.grid()
plt.savefig("results_pca/forest_pca_graph.png", dpi=200, bbox_inches="tight")
plt.close()