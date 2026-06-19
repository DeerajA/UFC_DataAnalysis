import numpy as np

# If the first number is less than 5 and second is more than 5 then its 1
X = np.array([
    [1,8,5],
    [5,3,7],
    [6,2,6],
    [1,7,3],
    [9,3,8],
    [4,8,2],
    [4,4,7],
    [4,6,7],
    [7,3,0],
    [2,7,5]
])

y = np.array([1,
              0,
              0,
              1,
              0,
              1,
              0,
              1,
              0,
              1])

#-- Finds the best column to split and the best threshold to split it at from a dataset
def find_split(features, target):
    best_thresholds = []
    for num_features in range(len(features[0])):
        left_index_node = []
        right_index_node = []
        threshold_gini = []
        
        #-- Each column in features(the input data) as a row
        col = features[:, num_features]
        
        #-- Sorted each column to find splits in-between for thresholds
        sorted_col = list(set(map(int,np.sort(col))))

        #-- The thresholds inbetween the sorted_col
        "thresholds -> [1.5, 3.0, 4.5, 5.5, 6.5, 8.0]"
        thresholds = [(sorted_col[i] + sorted_col[i+1]) / 2 for i in range(len(sorted_col) - 1)]

        for threshold in thresholds:
            #-- Split into left and right nodes based on the threshold to see how split the targets are
            for index in range(len(col)):
                if col[index]< threshold:
                    left_index_node.append(target[index])
                else:
                    right_index_node.append(target[index])

            #-- Calculate the gini index of the left node based on the theshold
            left_p1 = np.mean(np.array(left_index_node) == 1)
            left_gini = 1 - (left_p1**2 + (1-left_p1)**2)

            #-- Calculate the gini index of the right node based on the theshold
            right_p1 = np.mean(np.array(right_index_node) == 1)
            right_gini = 1 - (right_p1**2 + (1-right_p1)**2)

            #-- Add the left and the right together while accounting for the overall size of each node
            threshold_gini.append(float(((len(left_index_node)/len(col)) * left_gini) + ((len(right_index_node)/len(col)) * right_gini)))

        #-- Best thresholds from each column added to on array to find best overall split
        best_thresholds.append(thresholds[threshold_gini.index(min(threshold_gini))])
    
    #-- Which feature to split
    split_threshold_index = threshold_gini.index(min(threshold_gini))

    #-- The threshold at which to split the feature at
    split_threshold = best_thresholds[split_threshold_index]

    return split_threshold_index, split_threshold

print(find_split(X, y))