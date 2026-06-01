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

# len(X[0]) replace with 1
for num_features in range(len(X[0])):
    left_index_node = []
    right_index_node = []
    threshold_gini = []
    
    col = X[:, num_features]

    sorted_col = list(set(map(int,np.sort(col))))

    "thresholds -> [1.5, 3.0, 4.5, 5.5, 6.5, 8.0]"
    thresholds = [(sorted_col[i] + sorted_col[i+1]) / 2 for i in range(len(sorted_col) - 1)]


    for threshold in thresholds:
        for index in range(len(col)):
            if col[index]< threshold:
                left_index_node.append(y[index])
            else:
                right_index_node.append(y[index])

        left_p1 = np.mean(np.array(left_index_node) == 1)
        left_gini = 1 - (left_p1**2 + (1-left_p1)**2)

        right_p1 = np.mean(np.array(right_index_node) == 1)
        right_gini = 1 - (right_p1**2 + (1-right_p1)**2)

        threshold_gini.append(float(((len(left_index_node)/len(col)) * left_gini) + ((len(right_index_node)/len(col)) * right_gini)))
        best = thresholds[threshold_gini.index(min(threshold_gini))]
    print(best)


    

