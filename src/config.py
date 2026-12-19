"""Project-wide settings shared by SQL and Python code.

Why: the train and test years (decision D-002) are used by SQL queries and
Python checks; one value here keeps them from drifting apart.
"""

# Last issue year in the training period; 2015 is the out-of-time test year (D-002).
TRAIN_LAST_YEAR = 2014
