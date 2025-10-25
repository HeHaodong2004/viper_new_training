TEST_N_AGENTS = 3

EXPLORATION = True  # True: unknown map, False: known map

GROUP_START = True  # True: start from the same location, False: start from different locations
INPUT_DIM = 8
EMBEDDING_DIM = 128
MAX_EPISODE_STEP = 128
UNBOUND_SPEED = False  # evader speed

USE_GPU = False
NUM_GPU = 0
NUM_META_AGENT = 10  # the number of processes
FOLDER_NAME = 'viper'
model_path = f'model/{FOLDER_NAME}'
gifs_path = f'results/gifs'

NUM_TEST = 100
SAVE_GIFS = True
SAVE_CSV = True

# === Robustness trick: freeze one robot once safe area hits threshold ===
INJECT_FAILURE = True          
FAIL_SAFE_RATE = 0.5           
FAIL_ROBOT_ID = None          
