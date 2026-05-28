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
for num_features in range(1):
    col = X[:, num_features]
    sorted_col = list(set(map(int,np.sort(col))))
    thresholds = [(sorted_col[i] + sorted_col[i+1]) / 2 for i in range(len(sorted_col) - 1)]
    
    left_node = []
    right_node = []

    for threshold_index in range(len(thresholds)):
        for value_index in range(len(col)):
            print(value_index)
'''
for value_index in range(len(col)):
            if (col[value_index] < thresholds[threshold_index]):
                left_node.append(value_index)
            else:
                right_node.append(value_index)
'''

    

