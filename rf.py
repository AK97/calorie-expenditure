from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from random import sample
from utils import rmsle, import_data

def run():
    data = import_data()

    results = []

    # 750k total samples
    test_size = 150000
    k = 750000 // test_size

    # cross validation
    for i in range(0, k):

        print("Determining tt split")
        # determine training and test
        training_ix = set(sample(range(0,750000), test_size))
        test_ix = set(range(0,750000)).difference(training_ix)
        
        print("Splitting")
        # split into training and test
        training = [data[sample] for sample in list(training_ix)]
        test = [data[sample] for sample in list(test_ix)]

        # split into features and scores
        training_features = [sample[0:-1] for sample in training]
        training_scores = [sample[-1] for sample in training]
        test_features = [sample[0:-1] for sample in test]
        test_scores = [sample[-1] for sample in test]

        print(f"Creating regressor {i+1} of {k}")
        rf = HistGradientBoostingRegressor()
        print("training...")
        rf.fit(training_features, training_scores)

        print("Making predictions")
        predictions = rf.predict(test_features)

        print("Calculating rmsle")
        final_score = rmsle(test_scores, predictions)

        results.append(final_score)

    print(results)


run()