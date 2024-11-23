import numpy as np # linear algebra
from numpy import newaxis
import pandas as pd # data processing, CSV file I/O
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import prjutils
from keras.layers import Dense, Activation, Dropout
from keras.layers import LSTM, GRU
from keras.models import Sequential
from keras import optimizers
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
plt.style.use('fivethirtyeight')

# Load the data
cwd = os.getcwd()
datafile = cwd + r"\abhishek_prj\data\sinewave.csv"
savefile1 = cwd + r"\abhishek_prj\sinewave.png"
savefile2 = cwd + r"\abhishek_prj\predictions.png"
dataset = pd.read_csv(datafile)
# Enter in how much steps we will enroll the network.
# RNN/LSTM/GRU can be taught patterns over times series 
# as big as the number of times you enrol them, and no bigger (fundamental limitation). 
# So by design these networks are deep/long to catch recurrent patterns.
enroll_window = 100
fig = plt.figure(facecolor='white', figsize=(24,8)) 
ax = fig.add_subplot(111) 
ax.plot(dataset, label='Sine Wave')
plt.legend()
plt.savefig(savefile1)

# Prepare the dataset
sc = MinMaxScaler(feature_range=(0,1))
data = dataset.loc[:,'sinewave']

sequence_length = enroll_window + 1
result = []
for index in range(len(data) - sequence_length):
    result.append(data[index: index + sequence_length].reset_index(drop=True))

#result = prjutils.normalize_windows(result)
result = np.array(result)

trainsize = 0.9
row = round(trainsize * result.shape[0])
train = result[:row, :]
np.random.shuffle(train)
X_train = train[:, :-1]
y_train = train[:, -1]
X_test = result[row:, :-1]
y_test = result[row:, -1]

x_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
x_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))  


# Build the model
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X_train.shape[1],1)))
model.add(Dropout(0.2))
model.add(LSTM(100, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(1, activation = "linear"))

model.compile(loss='mse', optimizer='adam')
print (model.summary())

# Train the model
model.fit(X_train, y_train, batch_size=512, epochs=10, validation_data = (X_test, y_test))

# Do predictions
# Shift the window by 1 new prediction each time, re-run predictions on new window
curr_frame = X_test[0]
predicted = []
for i in range(len(X_test)):
    predicted.append(model.predict(curr_frame[newaxis,:])[0,0])
    curr_frame = curr_frame[1:]
    curr_frame = np.insert(curr_frame, [enroll_window-1], predicted[-1], axis=0)
    
# Save the results
fig = plt.figure(facecolor='white', figsize=(20,12)) 
ax = fig.add_subplot(111) 
ax.plot(y_test, label='True Data') 
plt.plot(predicted, label='Prediction') 
plt.legend()
plt.savefig(savefile2) 