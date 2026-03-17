import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

data=pd.read_csv("Automobile_data.csv")
print(data.head())
data.replace('?',pd.NA,inplace=True)
data=data.dropna()

data["horsepower"]=data["horsepower"].astype(float)
data["engine-size"]=data["engine-size"].astype(float)
data["price"]=data["price"].astype(float)

x=data[["horsepower","engine-size"]]
y=data["price"]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)

model=LinearRegression()
model.fit(x_train,y_train)

predictions=model.predict(x_test)
print(predictions)

error=mean_absolute_error(y_test,predictions)
print("Error:",error)
