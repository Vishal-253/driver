import pandas as pd
import math

# Entropy Calculation for individual feature(i.e., 'Outlook')

def entropy_indi(df, feature):
  d_class = set(df[feature])
  ent = 0
  for i in d_class:
    yes = len(df[(df[feature] == i) & (df['Answer'] == 'yes')])
    no = len(df[(df[feature] == i) & (df['Answer'] == 'no')])

    pyes = yes / (yes + no)
    pno = no / (yes + no)

    if (pyes == 0 or pno == 0):
      ent_class = 0
    else:
      ent_class = - (pyes * math.log2(pyes) + pno * math.log2(pno))
    ent  = ent + (((yes + no)/df.shape[0]) * ent_class)

  return ent


# Entropy calculation for the entire dataset

def entropy_all(df):
  yes = len(df[df['Answer'] == 'yes'])
  no = len(df[df['Answer'] == 'no'])
  pyes = yes / (yes + no)
  pno = no / (yes + no)

  res = - (pyes * math.log2(pyes) + pno * math.log2(pno))
  return res

# Info-Gain calculation

def info_gain(df, feature):
  ent_Data = entropy_all(df, )
  ent_feat = entropy_indi(df, feature)
  return (ent_Data - ent_feat)


# Function for getting the best feature(whose info-gain is maximum)

def gaining(df):
  gains = {}
  for cols in df.columns[:-1]:
    gains[cols] = info_gain(df, cols)
  max_gain = max(gains.values())
  best_fea ={}
  for k, v in gains.items():
    if v == max_gain:
      best_fea[k] = v
  return best_fea


# for Making the model(i.e., Decision Tree)

def id3(df):
    classes = set(df['Answer'])

    if len(classes) == 1:
        return list(classes)[0]
    if len(df.columns) == 1:
      return df['Answer'].mode()[0]

    best_feature = gaining(df)
    key = list(best_feature)[0]

    tree = {key: {"_default":df["Answer"].mode()[0]}}
    classes = set(df[key])

    for i in classes:
        cdf = df[df[key] == i]
        cdf = cdf.drop(key, axis=1)
        subtree = id3(cdf)
        tree[key][i] = subtree

    return tree


# for Testing

def predict(tree, row):
  current = tree

  while isinstance(current, dict):
    feature = list(current.keys())[0]
    val = row[feature]
    if val not in current[feature]:
      return current[feature]["_default"]
    current = current[feature][val]

  return current

# __main__ starts here

df = pd.read_csv('/content/drive/MyDrive/id3_dataset.csv')  # replace this with your dataset path

target_col = 'Answer'

# spliting dataset into train test split(70/30)
train_df = df.groupby(target_col, group_keys=False).apply(
    lambda x: x.sample(frac=0.70, random_state=42)
)
test_df = df.drop(train_df.index)

y_test = test_df[["Answer"]]
X_test = test_df.drop("Answer", axis=1)
tree = id3(train_df)

# prediction

for i, row in X_test.iterrows():
  y_test.loc[i, "Prediction"] = predict(tree, row)

y_test
# df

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