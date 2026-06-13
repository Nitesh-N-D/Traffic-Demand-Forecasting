from src.utils.config import Config
from src.data.load_data import DataLoader
from src.features.feature_engineering import FeatureEngineer

def test_feature_pipeline_shapes():
    cfg = Config("config.yaml").as_dict()
    loader = DataLoader(cfg)
    train, test, _ = loader.load_all()
    fe = FeatureEngineer(cfg)
    X_train, X_test, y = fe.fit_transform(train.head(200), test.head(100))
    assert len(X_train) == 200
    assert len(X_test) == 100
    assert len(y) == 200
