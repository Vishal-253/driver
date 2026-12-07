import pandas as pd
import numpy as np

def Pclass(df, classs, target):
  pclass = len(df[df[target] == classs])
  return pclass/df.shape[0]

def pfeature(df, feature, classs, val, target):
  pfea = len(df[(df[feature] == val) & (df[target] == classs)])
  fealen = len(df[df[feature] == val])

  return pfea/fealen

def naivebayes(df, row):
  target = df.columns[-1]
  classes = set(df[target])

  prob = {}
  for i in classes:
    pclass = Pclass(df, i, target)
    pc = 1
    for val in row:
      col_name = df.columns[(df == val).any()].tolist()[0]
      pc *= pfeature(df, col_name, i, val, target)

    probc = (pc * pclass)
    prob[i] = probc

  for key, val in prob.items():
    prob[key] = val/sum(prob.values())

  return prob

def predict(df, row):
  prob = naivebayes(df, row)

  max_key = max(prob, key=prob.get)

  return max_key


df = pd.read_csv('/content/drive/MyDrive/id3_dataset.csv')

target_col = 'Answer'

train_df = df.groupby(target_col, group_keys=False).apply(
    lambda x: x.sample(frac=0.70, random_state=42)
)
test_df = df.drop(train_df.index)

y_test = test_df[["Answer"]]
X_test = test_df.drop("Answer", axis=1)


for i, row in X_test.iterrows():
  y_test.loc[i, "Prediction"] = predict(df, row)

y_test

# Performance Calculation

TP, FP, TN, FN = 0,0,0,0

for i, row in y_test.iterrows():
  if row['Answer'] == 'yes' and row['Prediction'] == 'yes':
    TP+=1
  elif row['Answer'] == 'no' and row['Prediction'] == 'no':
    TN+=1
  elif row['Answer'] == 'no' and row['Prediction'] == 'yes':
    FP+=1
  elif row['Answer'] == 'yes' and row['Prediction'] == 'no':
    FN+=1


print("Confusion Matrix: ")
print(f"{TP}  {FP}\n{FN}  {TN}")

accuracy = (TP + TN)/(TP + FP + TN + FN)
precision = TP/(TP + FP)
recall = TP/(TP + FN)
f1_score = (2*precision*recall)/(precision+recall)

print(f"Accuracy: {accuracy: .5f}")
print(f"Recall: {recall: .5f}")
print(f"Precision: {precision: .5f}")
print(f"F1-Score: {f1_score: .5f}")