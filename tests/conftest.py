import os
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).parent))

# never read or write the user's real training frames / trained model from tests
os.environ["OW_AIM_ENEMY_DATA"] = str(pathlib.Path(tempfile.mkdtemp(prefix="ow_aim_test_")) / "enemy_data")
