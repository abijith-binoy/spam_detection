import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('sms.csv', sep='\t', header=None, names=['label', 'message'], encoding='latin-1')
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
#print(df.head())


from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer()
x = vec.fit_transform(df['message'])
y=df['label']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.4, random_state=42)

from sklearn.svm import SVC
model = SVC()
model.fit(X_train,y_train)
pred = model.predict(X_test)

from sklearn.metrics import classification_report,confusion_matrix
print(classification_report(pred,y_test))
print('\n')
print(confusion_matrix(pred,y_test))


# testing with grid_search

from sklearn.model_selection import GridSearchCV
grid_para={'C':[1,10,1000,0.1,0.11],'kernel':['linear','rbf'],'gamma':[10,100,1000,0.111,0.10]}
grid= GridSearchCV(SVC(),grid_para)
grid.fit(X_train,y_train)
grid_pred = grid.predict(X_test)
print('new results: ')
print()
print(classification_report(grid_pred,y_test))
print('\n')
print(confusion_matrix(grid_pred,y_test))

import joblib
joblib.dump(grid, 'spam_model.pkl')
joblib.dump(vec, 'vectorizer.pkl')