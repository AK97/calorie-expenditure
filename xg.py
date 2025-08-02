from xgboost import XGBRegressor
from random import sample
from utils import rmsle, import_data

def run():
    data = import_data()

    results = []
    scores = []

    # 750k total samples
    test_size = 150000
    
    # parameter tuning
    estimators = range(500, 5000, 250)
    depths = range(4, 20, 2)
    num_trials = len(estimators) + len(depths)
    trial = 1

    # cross validation
    for d in depths:
        for n in estimators:

            print("Determining tt split")
            # determine training and test
            training_ix = set(sample(range(0,750000), test_size))
            test_ix = set(range(0,750000)).difference(training_ix)
            
            print("Splitting data")
            # split into training and test
            training = [data[sample] for sample in list(training_ix)]
            test = [data[sample] for sample in list(test_ix)]

            # split into features and scores
            training_features = [sample[0:-1] for sample in training]
            training_scores = [sample[-1] for sample in training]
            test_features = [sample[0:-1] for sample in test]
            test_scores = [sample[-1] for sample in test]

            print(f"Creating regressor")
            model = XGBRegressor(n_estimators=n, max_depth=d, eta=0.1, subsample=1, colsample_bytree=1)
            print("Training regressor")
            model.fit(training_features, training_scores)

            print("Making predictions")
            predictions = model.predict(test_features)

            print("Calculating rmsle")
            final_score = rmsle(test_scores, predictions)

            scores.append(final_score)
            results.append(f"[{trial}/{num_trials}] {final_score} with {n} estimators and max depth {d}")
            trial += 1

    for r in results:
        print(r)
    
    print(f"Best trial was: {results[scores.index(min(scores))]}")

run()