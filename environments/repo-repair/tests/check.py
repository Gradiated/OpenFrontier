from runpy import run_path

units = run_path("/workspace/app.py")["units"]
assert units([1, -3, 2]) == 3
assert units([]) == 0
assert units([-3]) == 0
assert units([3, 5]) == 8
