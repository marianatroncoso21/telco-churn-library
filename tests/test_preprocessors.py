import pandas as pd
import pytest

from telco_churn_library.preprocessing.preprocessors import (
    ColumnDropper,
    DummyEncoder,
    NumericConverter,
    Scaler,
    encode_target,
)


def test_column_dropper_removes_column():
    df = pd.DataFrame({"customerID": ["A1", "B2"], "tenure": [1, 5]})
    dropper = ColumnDropper(columns=["customerID"])
    dropper.fit(df)
    result = dropper.transform(df)
    assert list(result.columns) == ["tenure"]


def test_column_dropper_missing_column_raises_error():
    df = pd.DataFrame({"tenure": [1, 5]})
    dropper = ColumnDropper(columns=["customerID"])
    with pytest.raises(KeyError):
        dropper.transform(df)


def test_numeric_converter_converts_text_and_fills_blanks():
    df = pd.DataFrame({"tenure": [0, 2], "TotalCharges": [" ", "100.5"]})
    converter = NumericConverter(columns=["TotalCharges"])
    converter.fit(df)
    result = converter.transform(df)
    assert list(result["TotalCharges"]) == [0.0, 100.5]


def test_encode_target_converts_yes_no():
    df = pd.DataFrame({"Churn": ["Yes", "No"]})
    result = encode_target(df)
    assert list(result["Churn"]) == [1, 0]


def test_encode_target_invalid_value_raises_error():
    df = pd.DataFrame({"Churn": ["Yes", "Maybe"]})
    with pytest.raises(ValueError):
        encode_target(df)


def test_dummy_encoder_creates_columns_and_drops_original():
    df = pd.DataFrame({"Contract": ["Month-to-month", "One year"]})
    encoder = DummyEncoder(columns=["Contract"])
    encoder.fit(df)
    result = encoder.transform(df)
    assert list(result.columns) == ["Contract_Month-to-month", "Contract_One year"]
    assert list(result["Contract_Month-to-month"]) == [1, 0]
    assert list(result["Contract_One year"]) == [0, 1]


def test_dummy_encoder_same_columns_with_fewer_categories():
    train = pd.DataFrame({"Contract": ["Month-to-month", "One year", "Two year"]})
    test = pd.DataFrame({"Contract": ["Month-to-month", "Month-to-month"]})
    encoder = DummyEncoder(columns=["Contract"])
    encoder.fit(train)
    train_result = encoder.transform(train)
    test_result = encoder.transform(test)
    assert list(test_result.columns) == list(train_result.columns)
    assert list(test_result["Contract_Two year"]) == [0, 0]


def test_dummy_encoder_transform_before_fit_raises_error():
    df = pd.DataFrame({"Contract": ["One year"]})
    encoder = DummyEncoder(columns=["Contract"])
    with pytest.raises(ValueError):
        encoder.transform(df)


def test_dummy_encoder_fit_empty_raises_error():
    df = pd.DataFrame({"Contract": []})
    encoder = DummyEncoder(columns=["Contract"])
    with pytest.raises(ValueError):
        encoder.fit(df)


def test_scaler_scales_with_train_mean_and_std():
    df = pd.DataFrame({"tenure": [1, 2, 3]})
    scaler = Scaler(columns=["tenure"])
    scaler.fit(df)
    result = scaler.transform(df)
    assert scaler.means["tenure"] == 2
    assert list(result["tenure"]) == [-1.0, 0.0, 1.0]


def test_scaler_transform_before_fit_raises_error():
    df = pd.DataFrame({"tenure": [1, 3]})
    scaler = Scaler(columns=["tenure"])
    with pytest.raises(ValueError):
        scaler.transform(df)


def test_scaler_fit_empty_raises_error():
    df = pd.DataFrame({"tenure": []})
    scaler = Scaler(columns=["tenure"])
    with pytest.raises(ValueError):
        scaler.fit(df)


def test_scaler_zero_std_raises_error():
    df = pd.DataFrame({"tenure": [5, 5]})
    scaler = Scaler(columns=["tenure"])
    with pytest.raises(ValueError):
        scaler.fit(df)
