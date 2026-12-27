In this project I want to predict the miles per gallon(MPG) of a vehicle given its characteristics such as Horsepower, Displacement, Weight among others. I chose this as part of my Machine Learning journey and as a challenge I have to implement all the functions such as gradient descent from scratch.

#### Dataset
I am using the [Auto MPG dataset](https://uci-ics-mlr-prod.aws.uci.edu/dataset/9/auto%2Bmpg?utm_source=chatgpt.com) from the UCI Machine Learning Repository. It has 398 Instances and 7 Features.

#### Data Preprocessing
The first step was exploring the data and looking for missing values. Most of the features had all their values but Horsepower was missing a few values.
I dropped the missing values to ensure consistency across training.

#### Linear Regression
To begin, I chose a single feature (Weight) and I determined that weight was a good feature but not enough to get good predictions.

#### Multiple Linear Regression
I then introduced new features (cylinders, displacement, horsepower, and model_year). 
Increasing my iterations from 1000 to 10000 improved my predictions and lowered the MAE from ~5 to ~3 meaning the predicted MPG was, on average, closer to the actual MPG.

<img src="./images/actual_v_predicted_mpg_multi1.png" alt="Actual v Predicted MPG with regression line" width="300">


#### Learning Log
<!-- This is where I write everything I learnt during the course of the project -->
- pd.read_fwf reads fixed-width formatted files (where there is no consistent delimiter). You can use pd.read_csv and separate columns by whitespace using regex.
- set header=None and supply your own column names using names=columns. (columns = [])
- A dataset can have the expected number of rows and columns but still contain incorrect values.
- Vectorized operations are much quicker than loops. Numpy uses parallelism in the background for faster computation and this makes a big difference as the operations or amount of features increase.
- Mean Absolute Error (MAE) calculates the absolute prediction error in the original unit (MPG in my case). If the MAE is 5, my predictions are off by an average of 5 MPG. 