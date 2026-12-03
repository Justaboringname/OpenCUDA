import os
import sys

# 让 `pytest tests` 和 `python3 -m pytest tests` 都能 import opencuda
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
