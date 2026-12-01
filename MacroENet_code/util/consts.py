from pathlib import Path

PATH_PROJECT_DIR = Path(__file__).resolve().parents[2]

PATH_PROJECT_DATA_TRAIN_ZERODCE = Path.joinpath(PATH_PROJECT_DIR, 'MacroENet_code', 'data', 'train_data')
PATH_PROJECT_DATA_TEST_ZERODCE = Path.joinpath(PATH_PROJECT_DIR, 'MacroENet_code', 'data', 'test_data')
PATH_PROJECT_DATA_RESULTS_ZERODCE = Path.joinpath(PATH_PROJECT_DIR, 'MacroENet_code', 'data', 'result')
PATH_PROJECT_MODELS_ZERODCE=Path.joinpath(PATH_PROJECT_DIR, 'MacroENet_code', 'snapshots')
PATH_PROJECT_MODELS_PRETRAIN=Path.joinpath(PATH_PROJECT_DIR, 'MacroENet_code', 'snapshots','Epoch99.pth')

