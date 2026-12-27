In this project I want to predict the miles per gallon(MPG) of a vehicle given its characteristics such as Horsepower, Displacement, Weight among others. I chose this as part of my Machine Learning journey and as a challenge I have to implement all the functions such as gradient descent from scratch.

#### Dataset
I am using the [Auto MPG dataset](https://uci-ics-mlr-prod.aws.uci.edu/dataset/9/auto%2Bmpg?utm_source=chatgpt.com) from the UCI Machine Learning Repository. It has 398 Instances and 7 Features.

#### Data Preprocessing
The first step was exploring the data and looking for missing values. Most of the features had all their values but Horsepower was missing a few values.
I dropped the missing values to ensure consistency across training.
To begin, I chose a single feature (Weight) and I determined that weight was a good feature but not enough to get good predictions.
I then introduced new features (cylinders, displacement, horsepower, and model_year). 


#### Learning Log
<!-- This is where I write everything I learnt during the course of the project -->
- pd.read_fwf reads fixed-width formatted files (where there is no consistent delimiter). You can use pd.read_csv and separate columns by whitespace using regex.
- set header=None and supply your own column names using names=columns. (columns = [])
- A dataset can have the expected number of rows and columns but still contain incorrect values.
- Vectorized operations are much quicker than loops. Numpy uses parallelism in the background for faster computation and this makes a big difference as the operations or amount of features increase.