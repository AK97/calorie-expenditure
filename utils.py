import numpy as np
import csv

TOTAL_SAMPLES = 750000

def rmsle(actual, predicted) -> float:
    # No negatives allowed
    predicted = np.clip(predicted, 0, None)
    
    log_diff_squared = (np.log1p(predicted) - np.log1p(actual))**2
    return np.sqrt(np.mean(log_diff_squared))

def quantize_sex(data) -> list:
    # convert sex column strings to numbers
    for sample_index, sample_value in enumerate(data):
        try:
            if data[sample_index][0] == "male":
                data[sample_index][0] = 0
            else:
                data[sample_index][0] = 1
        except:
            print(sample_index)
            print(sample_value)
    return data

def convert_to_float(data) -> list:
    # convert all elements to floats
    if isinstance(data, list):
        return [convert_to_float(item) for item in data]
    else:
        try:
            return float(data)
        except (ValueError, TypeError):
            return data

def import_data() -> list:
    print("loading data from file")
    data = []
    with open("data/train.csv") as training_data_file:
        reader = csv.reader(training_data_file)
        next(reader)
        for row in reader:
            data.append(row[1:])

    data = quantize_sex(data)
    data = convert_to_float(data)
    print("data loaded")
    return data