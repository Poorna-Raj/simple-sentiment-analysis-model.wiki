# 2025-09-03 Initial Phase
## Project Context
Using the IMDb Movie Review dataset, I created a simple sentiment analysis model. This model currently uses **Naive Bayes** as the classifier algorithm. Currently, it has an accuracy percentage of **~85%**.
## Implementation Notes 
First, I had to change the table structure to add a column that has a numeric representation of whether the message is positive or negative. Previously, I was used to training the model manually,
```python
model = MultinomialNB()
model.fit(x_train_count, y_train)
```
But since I want to use this model using an API call, I had to use a pipeline since it makes the process much easier. Otherwise, the FastAPI server needs to convert the user input(message) into a vector using the **CountVectorizer()** for every request. Even though the process still happens for every request, it's getting handled by the model itself, not by the web server.
```python
pipeline = Pipeline([
    ("vectorizer",CountVectorizer()),
    ("classifier",MultinomialNB())
])

pipeline.fit(x_train,y_train)
```
## Observations
At this point, even though this is a sentiment analysis model, it is a bit biased towards movie reviews. For a general sentiment analysis model, this might not be a proper implementation since this uses an IDBM Movie Review dataset as both training and testing data.