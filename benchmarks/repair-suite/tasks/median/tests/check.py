from runpy import run_path

median = run_path("/workspace/app.py")["median"]
assert median([7, 3, 2, 9]) == 5
assert median([5, 2, 4]) == 4
assert median([]) is None
assert median([1, 2]) == 1.5
