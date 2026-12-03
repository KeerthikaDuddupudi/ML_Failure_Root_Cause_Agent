
import joblib

model = joblib.load("models/random_forest_baseline.pkl")

print("Model information")

print("\nNumber of input features:")
print(model.n_features_in_)

print("\nNumber of trees:")
print(model.n_estimators)

print("\nTraining sample count:")
print(model.estimators_[0].tree_.n_node_samples[0])

print("\nClasses:")
print(model.classes_)
