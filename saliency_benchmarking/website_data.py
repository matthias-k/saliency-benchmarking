"""What `evaluate.py website-data` writes to `html/data.json` and `render.py` reads.

Kept free of dependencies: `render.py` runs outside the container.
"""

# of the top-level shape {"schema_version", "generated", "leaderboards", "changelog"}
DATA_SCHEMA_VERSION = 1

# the datasets with a leaderboard page, in the order of the website
LEADERBOARD_DATASETS = ['MIT300', 'CAT2000', 'COCO-Freeview']
